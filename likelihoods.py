from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Literal

import numpy as np

from cosmology import (
    CosmoParams,
    IntegrationSettings,
    CosmologyError,
    distance_modulus_mag,
    transverse_comoving_distance_Mpc,
    hubble_distance_Mpc,
    sound_horizon_rd_Mpc,
    acoustic_scale_lA,
    shift_parameter_R,
)
from datasets import SNData, BAOData, H0Prior, Dataset, CMBCompressedData


# ----------------------------
# Public dataclasses
# ----------------------------

@dataclass(frozen=True)
class NuisanceParams:
    """
    Nuisance parameters.

    Fields / units:
      - rd_mode:
          * "predicted": BAO uses rd = sound_horizon_rd_Mpc(params)
          * "free":      BAO uses nuisance rd_Mpc (as before)
      - rd_Mpc: sound horizon at drag epoch r_d in **Mpc** (used only when rd_mode="free")
      - M_abs_mag: absolute magnitude offset in **mag** for SN apparent-magnitude modeling
    """
    rd_mode: Literal["predicted", "free"]
    rd_Mpc: float
    M_abs_mag: float


@dataclass(frozen=True)
class LikeBreakdown:
    """
    Likelihood breakdown.

    Values:
      - loglike_total: total log-likelihood (constants omitted)
      - chi2_total: total chi^2
      - n_data: total number of scalar data points
      - per_dataset: mapping dataset_name -> dict of scalar floats
    """
    loglike_total: float
    chi2_total: float
    n_data: int
    per_dataset: dict[str, dict[str, float]]


# ----------------------------
# Linear algebra helpers
# ----------------------------

def _chi2_from_chol(resid: np.ndarray, L: np.ndarray) -> float:
    r = np.asarray(resid, dtype=float).reshape(-1)
    if np.any(~np.isfinite(r)):
        raise CosmologyError("Non-finite residuals encountered in chi^2 computation.")
    y = np.linalg.solve(L, r)
    chi2 = float(np.dot(y, y))
    if not np.isfinite(chi2):
        raise CosmologyError("Non-finite chi^2 encountered in covariance solve.")
    return chi2


def _chi2_from_cov(resid: np.ndarray, cov: np.ndarray) -> float:
    """
    Kept for backward compatibility; uses fresh Cholesky.
    Prefer the cached path in chi2_sn/chi2_bao below.
    """
    r = np.asarray(resid, dtype=float).reshape(-1)
    C = np.asarray(cov, dtype=float)
    if C.shape != (r.size, r.size):
        raise ValueError(f"Covariance shape {C.shape} incompatible with resid length {r.size}.")
    if np.any(~np.isfinite(r)):
        raise CosmologyError("Non-finite residuals encountered in chi^2 computation.")
    L = np.linalg.cholesky(C)
    return _chi2_from_chol(r, L)


def _ndata(d: Dataset) -> int:
    if isinstance(d, SNData):
        return int(d.z.size)
    if isinstance(d, BAOData):
        return int(len(d.entries))
    if isinstance(d, H0Prior):
        return 1
    if isinstance(d, CMBCompressedData):
        return int(d.y_obs.size)
    return 0


# ----------------------------
# Public chi2 functions
# ----------------------------

def chi2_sn(
    params: CosmoParams,
    nuisance: NuisanceParams,
    data: SNData,
    settings: IntegrationSettings,
) -> float:
    z = np.asarray(data.z, dtype=float)
    y_obs = np.asarray(data.y_mag, dtype=float)

    mu_th = distance_modulus_mag(z, params, settings=settings)
    if np.any(~np.isfinite(mu_th)):
        raise CosmologyError("Non-finite SN distance modulus prediction.")

    if data.y_type == "mu":
        y_th = mu_th
    elif data.y_type == "m":
        y_th = mu_th + float(nuisance.M_abs_mag)
    else:
        raise ValueError(f"Unknown SN y_type: {data.y_type!r}.")

    resid = y_obs - y_th

    cov = np.asarray(data.cov_mag2, dtype=float)
    L = getattr(data, "_cov_chol", None)
    if L is None:
        try:
            L = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as e:
            raise CosmologyError("SN covariance Cholesky failed (not SPD).") from e
        object.__setattr__(data, "_cov_chol", L)

    return _chi2_from_chol(resid, L)


def chi2_bao(
    params: CosmoParams,
    nuisance: NuisanceParams,
    data: BAOData,
    settings: IntegrationSettings,
) -> float:
    if nuisance.rd_mode == "predicted":
        rd = float(sound_horizon_rd_Mpc(params))
    elif nuisance.rd_mode == "free":
        rd = float(nuisance.rd_Mpc)
    else:
        raise ValueError(f"Unknown nuisance.rd_mode: {nuisance.rd_mode!r}.")

    if not (np.isfinite(rd) and rd > 0.0):
        raise CosmologyError("BAO requires a finite, positive r_d (predicted or free).")

    entries = data.entries
    n = len(entries)
    zs = np.asarray([e.z for e in entries], dtype=float)
    if np.any(~np.isfinite(zs)) or np.any(zs < 0):
        raise ValueError("BAO entry redshifts must be finite and >= 0.")

    obs_set = {e.observable for e in entries}
    need_dm = any(o in obs_set for o in ("DM_over_rd", "DA_over_rd", "DV_over_rd"))
    need_dh = any(o in obs_set for o in ("DH_over_rd", "DV_over_rd"))
    need_da = "DA_over_rd" in obs_set
    need_dv = "DV_over_rd" in obs_set

    z_unique, inv = np.unique(zs, return_inverse=True)

    Dm_u = None
    Dh_u = None

    if need_dm:
        Dm_u = transverse_comoving_distance_Mpc(z_unique, params, settings=settings)
        if np.any(~np.isfinite(Dm_u)):
            raise CosmologyError("Non-finite BAO D_M prediction.")

    if need_dh:
        Dh_u = hubble_distance_Mpc(z_unique, params)
        if np.any(~np.isfinite(Dh_u)):
            raise CosmologyError("Non-finite BAO D_H prediction.")

    Da_u = None
    Dv_u = None
    if need_da:
        assert Dm_u is not None
        Da_u = Dm_u / (1.0 + z_unique)
        if np.any(~np.isfinite(Da_u)):
            raise CosmologyError("Non-finite BAO D_A prediction.")

    if need_dv:
        assert Dm_u is not None and Dh_u is not None
        with np.errstate(invalid="ignore"):
            Dv_u = np.cbrt(Dm_u * Dm_u * (z_unique * Dh_u))
        if np.any(~np.isfinite(Dv_u)):
            raise CosmologyError("Non-finite BAO D_V prediction.")

    y_th = np.empty(n, dtype=float)
    y_obs = np.empty(n, dtype=float)

    for i, e in enumerate(entries):
        y_obs[i] = float(e.value)
        if e.observable == "DM_over_rd":
            assert Dm_u is not None
            y_th[i] = float(Dm_u[inv[i]] / rd)
        elif e.observable == "DA_over_rd":
            assert Da_u is not None
            y_th[i] = float(Da_u[inv[i]] / rd)
        elif e.observable == "DH_over_rd":
            assert Dh_u is not None
            y_th[i] = float(Dh_u[inv[i]] / rd)
        elif e.observable == "DV_over_rd":
            assert Dv_u is not None
            y_th[i] = float(Dv_u[inv[i]] / rd)
        else:
            raise ValueError(f"Unknown BAO observable: {e.observable!r}.")

    if np.any(~np.isfinite(y_th)):
        raise CosmologyError("Non-finite BAO observable prediction(s).")

    resid = y_obs - y_th

    cov = np.asarray(data.cov, dtype=float)
    L = getattr(data, "_cov_chol", None)
    if L is None:
        try:
            L = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as e:
            raise CosmologyError("BAO covariance Cholesky failed (not SPD).") from e
        object.__setattr__(data, "_cov_chol", L)

    return _chi2_from_chol(resid, L)


# CMB compressed constraints chi^2
def chi2_cmb_compressed(
    params: CosmoParams,
    data: CMBCompressedData,
    settings: IntegrationSettings,
) -> float:
    """
    Compute the chi^2 for a compressed CMB dataset. Each element of the observed vector
    is compared against a theoretical prediction derived from the supplied cosmology.

    Supported labels and their theoretical predictions are:

      - "Omega_b_h2": physical baryon density Ω_b h^2
      - "Omega_c_h2": physical cold dark matter density Ω_c h^2
      - "R": shift parameter R = sqrt(Ω_m) * (H0/c) * D_M(z_*)
      - "l_A": acoustic scale l_A = π (1+z_*) D_A(z_*) / r_s(z_*)

    z_* (decoupling redshift) is computed via the fitting formula in ``decoupling_redshift``.

    Raises:
        CosmologyError if any prediction is non-finite or invalid.
    """
    # Compute theoretical predictions vector
    y_obs = np.asarray(data.y_obs, dtype=float)
    labels = data.labels
    n = y_obs.size
    y_th = np.empty(n, dtype=float)
    for i, lab in enumerate(labels):
        if lab == "Omega_b_h2":
            y_th[i] = float(params.Omega_b_h2)
        elif lab == "Omega_c_h2":
            y_th[i] = float(params.Omega_c_h2)
        elif lab == "R":
            y_th[i] = float(shift_parameter_R(params, settings))
        elif lab == "l_A":
            y_th[i] = float(acoustic_scale_lA(params, settings))
        else:
            raise ValueError(f"Unsupported CMB label: {lab!r}.")
    if np.any(~np.isfinite(y_th)):
        raise CosmologyError("Non-finite CMB prediction encountered.")
    resid = y_obs - y_th
    cov = np.asarray(data.cov, dtype=float)
    L = getattr(data, "_cov_chol", None)
    if L is None:
        try:
            L = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError as e:
            raise CosmologyError("CMB covariance Cholesky failed (not SPD).") from e
        object.__setattr__(data, "_cov_chol", L)
    return _chi2_from_chol(resid, L)


def chi2_h0prior(params: CosmoParams, data: H0Prior) -> float:
    """
    Gaussian H0 prior chi^2.
    """
    mu = float(data.H0_mean_km_s_Mpc)
    sig = float(data.H0_sigma_km_s_Mpc)
    if not (np.isfinite(sig) and sig > 0):
        raise ValueError("H0Prior sigma must be finite and > 0.")
    r = (float(params.H0_km_s_Mpc) - mu) / sig
    c2 = float(r * r)
    if not np.isfinite(c2):
        raise CosmologyError("Non-finite H0Prior chi^2.")
    return c2


# ----------------------------
# Loglike wrappers (constants omitted)
# ----------------------------

def loglike_sn(
    params: CosmoParams,
    nuisance: NuisanceParams,
    data: SNData,
    settings: IntegrationSettings,
) -> float:
    return -0.5 * chi2_sn(params, nuisance, data, settings)


def loglike_bao(
    params: CosmoParams,
    nuisance: NuisanceParams,
    data: BAOData,
    settings: IntegrationSettings,
) -> float:
    return -0.5 * chi2_bao(params, nuisance, data, settings)


def loglike_h0prior(params: CosmoParams, data: H0Prior) -> float:
    return -0.5 * chi2_h0prior(params, data)


# ----------------------------
# Total likelihood
# ----------------------------

def loglike_total(
    params: CosmoParams,
    nuisance: NuisanceParams,
    datasets: Sequence[Dataset],
    settings: IntegrationSettings,
) -> LikeBreakdown:
    """
    Total log-likelihood across datasets.

    Requirements:
      - Catches CosmologyError:
          returns loglike_total=-inf, chi2_total=+inf, and per_dataset includes failure flags.
      - Enforces rd usage:
          if any BAO dataset present and nuisance.rd_mode=="free" then nuisance.rd_Mpc must be finite/positive.
          if nuisance.rd_mode=="predicted", r_d is computed from params and validated inside chi2_bao.
    """
    n_total_all = sum(_ndata(d) for d in datasets)

    per: dict[str, dict[str, float]] = {}
    chi2_total = 0.0
    n_total = 0

    has_bao = any(isinstance(d, BAOData) for d in datasets)
    if has_bao and nuisance.rd_mode == "free":
        rd = float(nuisance.rd_Mpc)
        if not (np.isfinite(rd) and rd > 0.0):
            raise ValueError("BAO datasets present but nuisance.rd_Mpc is not finite and > 0 (rd_mode='free').")

    try:
        for d in datasets:
            if isinstance(d, SNData):
                c2 = chi2_sn(params, nuisance, d, settings)
                ll = -0.5 * c2
                per[d.name] = {
                    "chi2": float(c2),
                    "loglike": float(ll),
                    "n_data": float(d.z.size),
                    "failed": 0.0,
                }
                chi2_total += float(c2)
                n_total += int(d.z.size)

            elif isinstance(d, BAOData):
                c2 = chi2_bao(params, nuisance, d, settings)
                ll = -0.5 * c2
                per[d.name] = {
                    "chi2": float(c2),
                    "loglike": float(ll),
                    "n_data": float(len(d.entries)),
                    "failed": 0.0,
                }
                chi2_total += float(c2)
                n_total += int(len(d.entries))

            elif isinstance(d, H0Prior):
                c2 = chi2_h0prior(params, d)
                ll = -0.5 * c2
                per[d.name] = {
                    "chi2": float(c2),
                    "loglike": float(ll),
                    "n_data": 1.0,
                    "failed": 0.0,
                }
                chi2_total += float(c2)
                n_total += 1
            elif isinstance(d, CMBCompressedData):
                # Compressed CMB likelihood
                c2 = chi2_cmb_compressed(params, d, settings)
                ll = -0.5 * c2
                per[d.name] = {
                    "chi2": float(c2),
                    "loglike": float(ll),
                    "n_data": float(d.y_obs.size),
                    "failed": 0.0,
                }
                chi2_total += float(c2)
                n_total += int(d.y_obs.size)

            else:
                raise ValueError(f"Unknown dataset type: {type(d).__name__}.")

        return LikeBreakdown(
            loglike_total=float(-0.5 * chi2_total),
            chi2_total=float(chi2_total),
            n_data=int(n_total),
            per_dataset=per,
        )

    except (CosmologyError, np.linalg.LinAlgError, FloatingPointError):
        for d in datasets:
            key = getattr(d, "name", type(d).__name__)
            if key in per:
                continue
            per[key] = {
                "chi2": float("inf"),
                "loglike": float("-inf"),
                "n_data": float(_ndata(d)),
                "failed": 1.0,
                "reason_code": 1.0,
            }

        return LikeBreakdown(
            loglike_total=float("-inf"),
            chi2_total=float("inf"),
            n_data=int(n_total_all),
            per_dataset=per,
        )


__all__ = [
    "NuisanceParams",
    "LikeBreakdown",
    "chi2_sn",
    "chi2_bao",
    "chi2_h0prior",
    "chi2_cmb_compressed",
    "loglike_sn",
    "loglike_bao",
    "loglike_h0prior",
    "loglike_total",
]
