from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, Sequence, Any
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np

from cosmology import (
    CosmoParams,
    IntegrationSettings,
    ModelName,
)
from datasets import load_datasets, Dataset, BAOData, SNData, H0Prior, CMBCompressedData
from likelihoods import NuisanceParams, LikeBreakdown, loglike_total


# ----------------------------
# Public dataclasses (as required)
# ----------------------------

@dataclass(frozen=True)
class ParamSpec:
    """
    Parameter specification for fitting.

    Fields:
      - name: parameter name. Must match one of:
          Cosmology: "H0_km_s_Mpc","Omega_b_h2","Omega_c_h2","Omega_k","w0","wa"
          Nuisance:  "rd_Mpc","M_abs_mag"
      - target: "cosmo" or "nuisance"
      - prior: "fixed", "uniform", or "normal"
      - value: required for prior="fixed"
      - min, max: required for prior="uniform"
      - mean, sigma: required for prior="normal"
      - grid: required (non-empty) for method="grid" for all non-fixed parameters
      - start, step: required for method="mh" for all non-fixed parameters
    """
    name: str
    target: Literal["cosmo", "nuisance"]
    prior: Literal["fixed", "uniform", "normal"]
    value: float | None
    min: float | None
    max: float | None
    mean: float | None
    sigma: float | None
    grid: list[float] | None
    start: float | None
    step: float | None


@dataclass(frozen=True)
class FitConfig:
    """
    Fit configuration.

    Strict fields (no silent defaults).

    rd_mode:
      - "predicted": BAO uses rd = sound_horizon_rd_Mpc(params)
      - "free": BAO uses nuisance rd_Mpc (as before)
    """
    method: Literal["grid", "mh"]
    model: ModelName
    rd_mode: Literal["predicted", "free"]
    include_radiation: bool
    Tcmb_K: float
    Neff: float
    integration: IntegrationSettings
    dataset_paths: list[str]
    params: list[ParamSpec]
    grid_max_evals: int
    mh_n_steps: int
    mh_burn_in: int
    mh_thin: int
    mh_seed: int


@dataclass
class FitResult:
    """
    Fit result.
    """
    method: str
    free_param_names: list[str]
    best_params: dict[str, float]
    best_logpost: float
    best_like: LikeBreakdown
    n_evals: int
    acceptance_rate: float | None
    chain: np.ndarray | None
    chain_logpost: np.ndarray | None
    metadata: dict[str, Any]


# ----------------------------
# Config I/O
# ----------------------------

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_keys(obj: dict, keys: Sequence[str], ctx: str) -> None:
    for k in keys:
        if k not in obj:
            raise ValueError(f"Missing required key '{k}' in {ctx}.")


def _parse_integration(obj: dict) -> IntegrationSettings:
    _require_keys(obj, ["method", "rtol", "atol", "n0", "nmax"], "integration")
    return IntegrationSettings(
        method=str(obj["method"]),
        rtol=float(obj["rtol"]),
        atol=float(obj["atol"]),
        n0=int(obj["n0"]),
        nmax=int(obj["nmax"]),
    )


def _parse_param_spec(d: dict) -> ParamSpec:
    _require_keys(d, ["name", "target", "prior"], "ParamSpec")
    return ParamSpec(
        name=str(d["name"]),
        target=str(d["target"]),
        prior=str(d["prior"]),
        value=(None if "value" not in d else (None if d["value"] is None else float(d["value"]))),
        min=(None if "min" not in d else (None if d["min"] is None else float(d["min"]))),
        max=(None if "max" not in d else (None if d["max"] is None else float(d["max"]))),
        mean=(None if "mean" not in d else (None if d["mean"] is None else float(d["mean"]))),
        sigma=(None if "sigma" not in d else (None if d["sigma"] is None else float(d["sigma"]))),
        grid=(None if "grid" not in d else list(d["grid"]) if d["grid"] is not None else None),
        start=(None if "start" not in d else (None if d["start"] is None else float(d["start"]))),
        step=(None if "step" not in d else (None if d["step"] is None else float(d["step"]))),
    )


def load_config(path: str) -> FitConfig:
    """
    Load a FitConfig from JSON with strict validation (no silent defaults).
    """
    p = Path(path)
    if not p.exists():
        raise ValueError(f"Config file not found: {path!r}.")
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Config JSON must be a top-level object.")

    _require_keys(
        obj,
        [
            "method",
            "model",
            "rd_mode",
            "include_radiation",
            "Tcmb_K",
            "Neff",
            "integration",
            "datasets",
            "params",
            "grid_max_evals",
            "mh_n_steps",
            "mh_burn_in",
            "mh_thin",
            "mh_seed",
        ],
        "config",
    )

    method = str(obj["method"])
    if method not in ("grid", "mh"):
        raise ValueError("config.method must be 'grid' or 'mh'.")

    model = str(obj["model"])
    if model not in ("flat_lcdm", "lcdm", "wcdm", "cpl"):
        raise ValueError("config.model must be one of: flat_lcdm, lcdm, wcdm, cpl.")

    rd_mode = str(obj["rd_mode"]).strip().lower()
    if rd_mode not in ("predicted", "free"):
        raise ValueError("config.rd_mode must be 'predicted' or 'free'.")

    include_radiation = bool(obj["include_radiation"])
    Tcmb_K = float(obj["Tcmb_K"])
    Neff = float(obj["Neff"])
    if include_radiation:
        if not (np.isfinite(Tcmb_K) and Tcmb_K > 0):
            raise ValueError("Tcmb_K must be finite and >0 when include_radiation=true.")
        if not (np.isfinite(Neff) and Neff >= 0):
            raise ValueError("Neff must be finite and >=0 when include_radiation=true.")

    integration = _parse_integration(obj["integration"])

    dataset_paths = obj["datasets"]
    if not isinstance(dataset_paths, list) or not all(isinstance(x, str) for x in dataset_paths):
        raise ValueError("config.datasets must be a list of strings (file paths).")

    params_raw = obj["params"]
    if not isinstance(params_raw, list) or len(params_raw) == 0:
        raise ValueError("config.params must be a non-empty list.")
    params = [_parse_param_spec(d) for d in params_raw]

    grid_max_evals = int(obj["grid_max_evals"])
    mh_n_steps = int(obj["mh_n_steps"])
    mh_burn_in = int(obj["mh_burn_in"])
    mh_thin = int(obj["mh_thin"])
    mh_seed = int(obj["mh_seed"])

    if grid_max_evals <= 0:
        raise ValueError("grid_max_evals must be > 0.")
    if mh_n_steps <= 0:
        raise ValueError("mh_n_steps must be > 0.")
    if mh_burn_in < 0 or mh_burn_in >= mh_n_steps:
        raise ValueError("mh_burn_in must be >=0 and < mh_n_steps.")
    if mh_thin <= 0:
        raise ValueError("mh_thin must be > 0.")

    allowed_cosmo = {"H0_km_s_Mpc", "Omega_b_h2", "Omega_c_h2", "Omega_k", "w0", "wa"}
    allowed_nuis = {"rd_Mpc", "M_abs_mag"}
    seen = set()

    for ps in params:
        if ps.name in seen:
            raise ValueError(f"Duplicate ParamSpec.name: {ps.name!r}.")
        seen.add(ps.name)

        if ps.target not in ("cosmo", "nuisance"):
            raise ValueError(f"ParamSpec.target must be 'cosmo' or 'nuisance'; got {ps.target!r}.")
        if ps.target == "cosmo" and ps.name not in allowed_cosmo:
            raise ValueError(f"Unknown cosmology parameter name: {ps.name!r}.")
        if ps.target == "nuisance" and ps.name not in allowed_nuis:
            raise ValueError(f"Unknown nuisance parameter name: {ps.name!r}.")
        if ps.prior not in ("fixed", "uniform", "normal"):
            raise ValueError(f"ParamSpec.prior must be fixed/uniform/normal; got {ps.prior!r}.")

        if ps.prior == "fixed":
            if ps.value is None or not np.isfinite(ps.value):
                raise ValueError(f"ParamSpec {ps.name}: prior='fixed' requires finite 'value'.")
        elif ps.prior == "uniform":
            if ps.min is None or ps.max is None:
                raise ValueError(f"ParamSpec {ps.name}: prior='uniform' requires 'min' and 'max'.")
            if not (np.isfinite(ps.min) and np.isfinite(ps.max) and ps.max > ps.min):
                raise ValueError(f"ParamSpec {ps.name}: invalid uniform bounds min/max.")
        elif ps.prior == "normal":
            if ps.mean is None or ps.sigma is None:
                raise ValueError(f"ParamSpec {ps.name}: prior='normal' requires 'mean' and 'sigma'.")
            if not (np.isfinite(ps.mean) and np.isfinite(ps.sigma) and ps.sigma > 0):
                raise ValueError(f"ParamSpec {ps.name}: invalid normal mean/sigma.")

        if method == "grid" and ps.prior != "fixed":
            if ps.grid is None or len(ps.grid) == 0:
                raise ValueError(f"ParamSpec {ps.name}: method='grid' requires non-empty 'grid' for non-fixed params.")
        if method == "mh" and ps.prior != "fixed":
            if ps.start is None or ps.step is None:
                raise ValueError(f"ParamSpec {ps.name}: method='mh' requires 'start' and 'step' for non-fixed params.")
            if not (np.isfinite(ps.start) and np.isfinite(ps.step) and ps.step > 0):
                raise ValueError(f"ParamSpec {ps.name}: invalid start/step (step must be >0).")

    # rd_mode-dependent validation for rd_Mpc
    if rd_mode == "predicted":
        if "rd_Mpc" in seen:
            rd_ps = next(ps for ps in params if ps.name == "rd_Mpc")
            if rd_ps.prior != "fixed":
                raise ValueError(
                    "config.rd_mode='predicted' ignores rd_Mpc; if you include ParamSpec rd_Mpc it must be prior='fixed' "
                    "(or remove it)."
                )

    # Required cosmology parameters
    for need in ("H0_km_s_Mpc", "Omega_b_h2", "Omega_c_h2", "Omega_k", "w0", "wa"):
        if need not in seen:
            raise ValueError(f"Missing required cosmology parameter in config.params: {need!r}.")

    # Required nuisance parameters
    if "M_abs_mag" not in seen:
        raise ValueError("Missing required nuisance parameter in config.params: 'M_abs_mag'.")
    if rd_mode == "free" and "rd_Mpc" not in seen:
        raise ValueError("config.rd_mode='free' requires nuisance parameter 'rd_Mpc' in config.params.")

    return FitConfig(
        method=method,  # type: ignore[arg-type]
        model=model,    # type: ignore[arg-type]
        rd_mode=rd_mode,  # type: ignore[arg-type]
        include_radiation=include_radiation,
        Tcmb_K=Tcmb_K,
        Neff=Neff,
        integration=integration,
        dataset_paths=list(dataset_paths),
        params=params,
        grid_max_evals=grid_max_evals,
        mh_n_steps=mh_n_steps,
        mh_burn_in=mh_burn_in,
        mh_thin=mh_thin,
        mh_seed=mh_seed,
    )


# ----------------------------
# Log-posterior builder
# ----------------------------

def _total_n_data(datasets: Sequence[Dataset]) -> int:
    n = 0
    for d in datasets:
        if isinstance(d, SNData):
            n += int(d.z.size)
        elif isinstance(d, BAOData):
            n += int(len(d.entries))
        elif isinstance(d, H0Prior):
            n += 1
        elif isinstance(d, CMBCompressedData):
            n += int(d.y_obs.size)
    return int(n)


def build_logposterior(
    cfg: FitConfig,
    datasets: Sequence[Dataset],
) -> Callable[[np.ndarray], tuple[float, LikeBreakdown]]:
    """
    Build a callable log-posterior.

    Key behavior:
      - Forced parameters are removed from theta.
      - Invalid proposals return -inf instead of crashing MH.
      - rd_mode handling:
          * "predicted": BAO uses predicted r_d (rd_Mpc may be absent/ignored)
          * "free": BAO uses nuisance rd_Mpc (must remain >0 if BAO present)
    """
    settings = cfg.integration
    n_data_total = _total_n_data(datasets)
    has_bao = any(isinstance(d, BAOData) for d in datasets)

    forced: dict[str, float] = {}
    if cfg.model == "flat_lcdm":
        forced["Omega_k"] = 0.0
        forced["w0"] = -1.0
        forced["wa"] = 0.0
    elif cfg.model == "lcdm":
        forced["w0"] = -1.0
        forced["wa"] = 0.0
    elif cfg.model == "wcdm":
        forced["wa"] = 0.0

    forced_names = set(forced.keys())

    fixed_values: dict[str, float] = {ps.name: float(ps.value) for ps in cfg.params if ps.prior == "fixed"}

    free_specs: list[ParamSpec] = [
        ps for ps in cfg.params if (ps.prior != "fixed" and ps.name not in forced_names)
    ]
    free_names = [ps.name for ps in free_specs]

    def _bd_prior_failed(reason_code: float) -> LikeBreakdown:
        return LikeBreakdown(
            loglike_total=float("-inf"),
            chi2_total=float("inf"),
            n_data=int(n_data_total),
            per_dataset={"_prior": {"failed": 1.0, "reason_code": float(reason_code)}},
        )

    def _bd_invalid_proposal(reason_code: float) -> LikeBreakdown:
        return LikeBreakdown(
            loglike_total=float("-inf"),
            chi2_total=float("inf"),
            n_data=int(n_data_total),
            per_dataset={"_proposal": {"failed": 1.0, "reason_code": float(reason_code)}},
        )

    def _assemble_values(theta: np.ndarray) -> tuple[dict[str, float], float, dict[str, float]]:
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (len(free_specs),):
            raise ValueError(f"theta must have shape ({len(free_specs)},); got {theta.shape}.")

        values: dict[str, float] = dict(fixed_values)

        for x, ps in zip(theta, free_specs):
            values[ps.name] = float(x)

        override_flags: dict[str, float] = {"forced_Omega_k": 0.0, "forced_w0": 0.0, "forced_wa": 0.0}
        for name, v_forced in forced.items():
            if name in values and values[name] != v_forced:
                if name == "Omega_k":
                    override_flags["forced_Omega_k"] = 1.0
                elif name == "w0":
                    override_flags["forced_w0"] = 1.0
                elif name == "wa":
                    override_flags["forced_wa"] = 1.0
            values[name] = float(v_forced)

        logprior = 0.0
        for ps in free_specs:
            xv = float(values[ps.name])
            if ps.prior == "uniform":
                assert ps.min is not None and ps.max is not None
                if not (ps.min <= xv <= ps.max):
                    return values, float("-inf"), override_flags
            elif ps.prior == "normal":
                assert ps.mean is not None and ps.sigma is not None
                z = (xv - ps.mean) / ps.sigma
                logprior += -0.5 * (z * z)
            else:
                return values, float("-inf"), override_flags

        return values, float(logprior), override_flags

    def _make_params(values: dict[str, float]) -> tuple[CosmoParams | None, NuisanceParams | None]:
        # Required cosmology keys
        for k in ("H0_km_s_Mpc", "Omega_b_h2", "Omega_c_h2", "Omega_k", "w0", "wa", "M_abs_mag"):
            if k not in values:
                raise ValueError(f"Missing parameter {k!r} after assembly.")

        # rd_Mpc handling
        if cfg.rd_mode == "free":
            if "rd_Mpc" not in values:
                raise ValueError("rd_mode='free' requires 'rd_Mpc' in assembled values.")
            rd_val = float(values["rd_Mpc"])
        else:
            rd_val = float(values.get("rd_Mpc", float("nan")))  # ignored in predicted mode

        nuis = NuisanceParams(
            rd_mode=cfg.rd_mode,
            rd_Mpc=rd_val,
            M_abs_mag=float(values["M_abs_mag"]),
        )

        if has_bao:
            if cfg.rd_mode == "free":
                if not (np.isfinite(nuis.rd_Mpc) and nuis.rd_Mpc > 0.0):
                    return None, None
            else:
                # predicted mode requires meaningful early-universe inputs (Tcmb/Neff always present in cfg)
                if not (np.isfinite(cfg.Tcmb_K) and cfg.Tcmb_K > 0 and np.isfinite(cfg.Neff) and cfg.Neff >= 0):
                    return None, None
                # predicted mode also requires positive Omega_b_h2 and non-negative Omega_c_h2 for sound horizon
                obh2 = float(values["Omega_b_h2"])
                och2 = float(values["Omega_c_h2"])
                if not (np.isfinite(obh2) and obh2 > 0.0):
                    return None, None
                if not (np.isfinite(och2) and och2 >= 0.0):
                    return None, None

        cosmo = CosmoParams(
            model=cfg.model,
            H0_km_s_Mpc=float(values["H0_km_s_Mpc"]),
            Omega_b_h2=float(values["Omega_b_h2"]),
            Omega_c_h2=float(values["Omega_c_h2"]),
            Omega_k=float(values["Omega_k"]),
            w0=float(values["w0"]),
            wa=float(values["wa"]),
            include_radiation=bool(cfg.include_radiation),
            Tcmb_K=float(cfg.Tcmb_K),
            Neff=float(cfg.Neff),
        )
        return cosmo, nuis

    def logpost_fn(theta: np.ndarray) -> tuple[float, LikeBreakdown]:
        values, logprior, overrides = _assemble_values(theta)

        if logprior == float("-inf"):
            bd = _bd_prior_failed(reason_code=2.0)
            bd.per_dataset["_overrides"] = {k: float(v) for k, v in overrides.items()}
            return float("-inf"), bd

        cosmo, nuis = _make_params(values)
        if cosmo is None or nuis is None:
            bd = _bd_invalid_proposal(reason_code=3.0)
            bd.per_dataset["_overrides"] = {k: float(v) for k, v in overrides.items()}
            return float("-inf"), bd

        bd = loglike_total(cosmo, nuis, datasets, settings=settings)
        bd.per_dataset["_overrides"] = {k: float(v) for k, v in overrides.items()}

        if bd.loglike_total == float("-inf"):
            return float("-inf"), bd

        return float(logprior + bd.loglike_total), bd

    def _assemble_public(theta: np.ndarray) -> dict[str, float]:
        vals, _, _ = _assemble_values(theta)
        for k, v in forced.items():
            vals[k] = float(v)
        return {k: float(v) for k, v in vals.items()}

    logpost_fn.free_param_names = free_names  # type: ignore[attr-defined]
    logpost_fn.assemble = _assemble_public     # type: ignore[attr-defined]
    return logpost_fn


# ----------------------------
# Grid and MH runners
# ----------------------------

def run_grid(cfg: FitConfig, logpost_fn: Callable[[np.ndarray], tuple[float, LikeBreakdown]]) -> FitResult:
    free_names: list[str] = list(getattr(logpost_fn, "free_param_names", []))
    free_specs = [ps for ps in cfg.params if (ps.prior != "fixed" and ps.name in set(free_names))]

    grids: list[np.ndarray] = []
    for ps in free_specs:
        if ps.grid is None or len(ps.grid) == 0:
            raise ValueError(f"Param {ps.name} missing grid values for grid run.")
        g = np.asarray(ps.grid, dtype=float)
        if np.any(~np.isfinite(g)):
            raise ValueError(f"Param {ps.name} grid contains non-finite values.")
        grids.append(g)

    total = 1
    for g in grids:
        total *= int(g.size)
        if total > cfg.grid_max_evals:
            raise ValueError(f"Grid has {total} evaluations, exceeds grid_max_evals={cfg.grid_max_evals}.")

    n_evals = 0
    best_lp = float("-inf")
    best_theta: np.ndarray | None = None
    best_bd: LikeBreakdown | None = None

    for combo in itertools.product(*grids):
        theta = np.asarray(combo, dtype=float)
        lp, bd = logpost_fn(theta)
        lp = float(lp) if np.isfinite(lp) else float("-inf")
        n_evals += 1
        if lp > best_lp:
            best_lp = float(lp)
            best_theta = theta.copy()
            best_bd = bd

    assert best_theta is not None and best_bd is not None

    assemble = getattr(logpost_fn, "assemble", None)
    best_params = assemble(best_theta) if callable(assemble) else {n: float(v) for n, v in zip(free_names, best_theta)}

    # Compute model comparison metrics and tension diagnostics
    k = len(free_names)
    # Best chi2 and number of scalar data points
    chi2_min = float(best_bd.chi2_total)
    n_data_total = float(best_bd.n_data)
    # AIC and BIC definitions
    aic = chi2_min + 2.0 * k
    bic = chi2_min + k * (math.log(n_data_total) if n_data_total > 0 else 0.0)
    diagnostics: dict[str, dict[str, float]] = {}
    for dname, dmetrics in best_bd.per_dataset.items():
        chi2 = float(dmetrics.get("chi2", float("nan")))
        nd = float(dmetrics.get("n_data", 0.0))
        if nd > 0:
            chi2_per = chi2 / nd
            resid_rms = math.sqrt(max(chi2 / nd, 0.0))
        else:
            chi2_per = float("nan")
            resid_rms = float("nan")
        warn = 1.0 if resid_rms > 2.0 else 0.0
        diagnostics[dname] = {
            "chi2": chi2,
            "n_data": nd,
            "chi2_per_dof": chi2_per,
            "residual_rms": resid_rms,
            "warn": warn,
            "failed": float(dmetrics.get("failed", 0.0)),
        }
    metadata: dict[str, Any] = {
        "n_free_params": k,
        "AIC": aic,
        "BIC": bic,
        "diagnostics_per_dataset": diagnostics,
    }
    return FitResult(
        method="grid",
        free_param_names=list(free_names),
        best_params=dict(best_params),
        best_logpost=float(best_lp),
        best_like=best_bd,
        n_evals=int(n_evals),
        acceptance_rate=None,
        chain=None,
        chain_logpost=None,
        metadata=metadata,
    )


def run_mh(cfg: FitConfig, logpost_fn: Callable[[np.ndarray], tuple[float, LikeBreakdown]]) -> FitResult:
    free_names: list[str] = list(getattr(logpost_fn, "free_param_names", []))
    free_specs = [ps for ps in cfg.params if (ps.prior != "fixed" and ps.name in set(free_names))]
    d = len(free_specs)

    start = np.empty(d, dtype=float)
    step = np.empty(d, dtype=float)
    for i, ps in enumerate(free_specs):
        if ps.start is None or ps.step is None:
            raise ValueError(f"Param {ps.name} missing start/step for MH run.")
        start[i] = float(ps.start)
        step[i] = float(ps.step)
        if not (np.isfinite(start[i]) and np.isfinite(step[i]) and step[i] > 0):
            raise ValueError(f"Param {ps.name} invalid start/step (step must be >0).")

    rng = np.random.Generator(np.random.PCG64(int(cfg.mh_seed)))

    theta = start.copy()
    curr_lp, curr_bd = logpost_fn(theta)
    curr_lp = float(curr_lp) if np.isfinite(curr_lp) else float("-inf")

    best_lp = curr_lp
    best_theta = theta.copy()
    best_bd = curr_bd

    n_steps = int(cfg.mh_n_steps)
    burn = int(cfg.mh_burn_in)
    thin = int(cfg.mh_thin)

    n_keep = max(0, (n_steps - burn + thin - 1) // thin)
    chain = np.empty((n_keep, d), dtype=float)
    chain_lp = np.empty(n_keep, dtype=float)
    keep_idx = 0

    accepted = 0

    for t in range(1, n_steps + 1):
        prop = theta + rng.normal(loc=0.0, scale=step, size=d)

        prop_lp, prop_bd = logpost_fn(prop)
        prop_lp = float(prop_lp) if np.isfinite(prop_lp) else float("-inf")

        if prop_lp == float("-inf") and curr_lp == float("-inf"):
            accept = False
        else:
            u = float(rng.random())
            logu = -np.inf if u == 0.0 else math.log(u)
            accept = logu < (prop_lp - curr_lp)

        if accept:
            theta = prop
            curr_lp = prop_lp
            curr_bd = prop_bd
            accepted += 1

        if curr_lp > best_lp:
            best_lp = curr_lp
            best_theta = theta.copy()
            best_bd = curr_bd

        if t > burn and ((t - burn) % thin == 0):
            if keep_idx < n_keep:
                chain[keep_idx, :] = theta
                chain_lp[keep_idx] = curr_lp
                keep_idx += 1

    if keep_idx < n_keep:
        chain = chain[:keep_idx, :]
        chain_lp = chain_lp[:keep_idx]

    acc_rate = accepted / max(1, n_steps)

    assemble = getattr(logpost_fn, "assemble", None)
    best_params = assemble(best_theta) if callable(assemble) else {n: float(v) for n, v in zip(free_names, best_theta)}

    # Compute model comparison metrics and tension diagnostics
    k = len(free_names)
    chi2_min = float(best_bd.chi2_total)
    n_data_total = float(best_bd.n_data)
    aic = chi2_min + 2.0 * k
    bic = chi2_min + k * (math.log(n_data_total) if n_data_total > 0 else 0.0)
    diagnostics: dict[str, dict[str, float]] = {}
    for dname, dmetrics in best_bd.per_dataset.items():
        chi2 = float(dmetrics.get("chi2", float("nan")))
        nd = float(dmetrics.get("n_data", 0.0))
        if nd > 0:
            chi2_per = chi2 / nd
            resid_rms = math.sqrt(max(chi2 / nd, 0.0))
        else:
            chi2_per = float("nan")
            resid_rms = float("nan")
        warn = 1.0 if resid_rms > 2.0 else 0.0
        diagnostics[dname] = {
            "chi2": chi2,
            "n_data": nd,
            "chi2_per_dof": chi2_per,
            "residual_rms": resid_rms,
            "warn": warn,
            "failed": float(dmetrics.get("failed", 0.0)),
        }
    metadata: dict[str, Any] = {
        "n_free_params": k,
        "AIC": aic,
        "BIC": bic,
        "diagnostics_per_dataset": diagnostics,
    }
    
    # Add acceptance rate diagnostics and warnings
    if acc_rate < 0.1:
        metadata["acceptance_warning"] = (
            f"Low acceptance rate ({acc_rate:.1%}). Consider reducing step sizes. "
            "Ideal acceptance rate for MH is typically 20-50%."
        )
        metadata["acceptance_status"] = "poor"
    elif acc_rate < 0.2:
        metadata["acceptance_warning"] = (
            f"Acceptance rate ({acc_rate:.1%}) is below ideal range (20-50%). "
            "Consider slightly reducing step sizes."
        )
        metadata["acceptance_status"] = "marginal"
    elif acc_rate > 0.8:
        metadata["acceptance_warning"] = (
            f"High acceptance rate ({acc_rate:.1%}). Consider increasing step sizes "
            "for better exploration. Ideal acceptance rate is typically 20-50%."
        )
        metadata["acceptance_status"] = "high"
    else:
        metadata["acceptance_status"] = "good"
    
    # Store step sizes used for diagnostics
    metadata["mh_step_sizes"] = {ps.name: float(ps.step) for ps in free_specs}
    
    return FitResult(
        method="mh",
        free_param_names=list(free_names),
        best_params=dict(best_params),
        best_logpost=float(best_lp),
        best_like=best_bd,
        n_evals=int(n_steps),
        acceptance_rate=float(acc_rate),
        chain=chain,
        chain_logpost=chain_lp,
        metadata=metadata,
    )


# ----------------------------
# CLI / main
# ----------------------------

def _result_to_jsonable(res: FitResult) -> dict[str, Any]:
    out: dict[str, Any] = {
        "method": res.method,
        "free_param_names": list(res.free_param_names),
        "best_params": dict(res.best_params),
        "best_logpost": float(res.best_logpost),
        "best_like": {
            "loglike_total": float(res.best_like.loglike_total),
            "chi2_total": float(res.best_like.chi2_total),
            "n_data": int(res.best_like.n_data),
            "per_dataset": {
                k: {kk: float(vv) for kk, vv in v.items()}
                for k, v in res.best_like.per_dataset.items()
            },
        },
        "n_evals": int(res.n_evals),
        "acceptance_rate": (None if res.acceptance_rate is None else float(res.acceptance_rate)),
        "metadata": res.metadata,
    }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """
    CLI entrypoint.

    Usage:
      python -m fit --config config.json
    """
    ap = argparse.ArgumentParser(prog="fit")
    ap.add_argument("--config", required=True, help="Path to config.json")
    args = ap.parse_args(list(argv) if argv is not None else None)

    cfg_path = str(args.config)
    cfg = load_config(cfg_path)

    cfg_dir = str(Path(cfg_path).resolve().parent)
    ds_paths: list[str] = []
    for p in cfg.dataset_paths:
        ds_paths.append(p if os.path.isabs(p) else str((Path(cfg_dir) / p).resolve()))

    datasets = load_datasets(ds_paths)
    logpost = build_logposterior(cfg, datasets)

    if cfg.method == "grid":
        res = run_grid(cfg, logpost)
    else:
        res = run_mh(cfg, logpost)

    # Preserve existing metadata (e.g., model comparison diagnostics) and add SHA256 hashes
    cfg_abs = cfg_path if os.path.isabs(cfg_path) else str(Path(cfg_path).resolve())
    new_meta: dict[str, Any] = {}
    # Copy existing metadata from result if present
    if isinstance(res.metadata, dict):
        new_meta.update(res.metadata)
    # Attach SHA256 checksums for config and datasets
    new_meta["sha256"] = {
        "config": _sha256_file(cfg_abs),
        "datasets": {p: _sha256_file(p) for p in ds_paths},
    }
    res.metadata = new_meta

    out_dir = Path(cfg_abs).parent
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(_result_to_jsonable(res), indent=2, sort_keys=True), encoding="utf-8")

    if res.method == "mh":
        chain_path = out_dir / "chain.csv"
        with open(chain_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(list(res.free_param_names) + ["logpost"])
            assert res.chain is not None and res.chain_logpost is not None
            for row, lp in zip(res.chain, res.chain_logpost):
                w.writerow([f"{float(x):.16e}" for x in row] + [f"{float(lp):.16e}"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
