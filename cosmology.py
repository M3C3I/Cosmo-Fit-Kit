"""
Cosmology background functions for BAO- and H0-related observables.

Hard conventions (explicit units):
- Distances returned in **Mpc**
- H0 and H(z) returned in **km/s/Mpc**
- Speed of light c in **km/s** via constant C_KM_S = 299792.458
- Dimensionless expansion function: E(z) = H(z)/H0

Core dependencies: numpy + Python stdlib only (NO SciPy).

Early-universe parameterization (for sound-horizon prediction):
- We use *physical* densities:
    Omega_b_h2 = Ω_b * h^2   (baryons)
    Omega_c_h2 = Ω_c * h^2   (cold dark matter)
  with h = H0/100.
- Total matter today is derived:
    Ω_m = (Omega_b_h2 + Omega_c_h2) / h^2

Sound horizon at drag epoch (r_d) prediction:
- z_drag via Eisenstein & Hu (1998) fitting formula (standard, fast, deterministic).
- r_d computed by deterministic composite Simpson integration of:
    r_d = ∫_{z_drag}^{∞} c_s(z)/H(z) dz
  implemented over y = ln(1+z) with a finite cutoff z_max and explicit tail control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import math

import numpy as np

# ----------------------------
# Public constants / types
# ----------------------------

C_KM_S: float = 299792.458

ModelName = Literal["flat_lcdm", "lcdm", "wcdm", "cpl"]


class CosmologyError(ValueError):
    """Raised for invalid cosmology parameters or integration failures."""


# ----------------------------
# Public settings / params
# ----------------------------

@dataclass(frozen=True)
class IntegrationSettings:
    """
    Deterministic Simpson integration settings.

    Attributes:
      - method: Integration mode.
          * "simpson_per_z": integrate separately for each requested z
          * "simpson_grid_interp": build a shared grid to zmax, integrate cumulatively, interpolate
      - rtol: relative tolerance for refinement criterion
      - atol: absolute tolerance for refinement criterion
      - n0: initial number of sub-intervals (MUST be even)
      - nmax: maximum number of sub-intervals (MUST be even); failure raises CosmologyError
    """
    method: Literal["simpson_grid_interp", "simpson_per_z"]
    rtol: float
    atol: float
    n0: int
    nmax: int


# Default settings (public) — EXACT as required
DEFAULT = IntegrationSettings(
    method="simpson_grid_interp",
    rtol=1e-10,
    atol=0.0,
    n0=2048,     # even
    nmax=262144  # even
)


@dataclass(frozen=True)
class SoundHorizonSettings:
    """
    Deterministic settings for the sound-horizon integral.

    Integral is performed over y = ln(1+z) on a uniform grid, with Simpson refinement.

    Fields:
      - rtol, atol: refinement tolerances on r_d
      - n0, nmax: even sub-interval counts for Simpson refinement
      - zmax: finite cutoff for the upper limit (tail beyond zmax is negligible if zmax is large)
    """
    rtol: float
    atol: float
    n0: int
    nmax: int
    zmax: float


# Public default for r_d prediction (kept separate from DEFAULT to avoid slowing late-time distances)
RD_DEFAULT = SoundHorizonSettings(
    rtol=1e-9,
    atol=0.0,
    n0=1024,      # even
    nmax=262144,  # even, increased from 32768 for better convergence with extreme parameters
    zmax=1e8
)


@dataclass(frozen=True)
class CosmoParams:
    """
    Cosmological parameters container.

    All densities are dimensionless (today) unless noted.

    Fields / units:
      - model: one of {"flat_lcdm","lcdm","wcdm","cpl"}
      - H0_km_s_Mpc: Hubble constant H0 [km/s/Mpc]
      - Omega_b_h2: physical baryon density Ω_b h^2 (dimensionless)
      - Omega_c_h2: physical CDM density Ω_c h^2 (dimensionless)
      - Omega_k: curvature density Ωk (dimensionless)
      - w0: dark-energy equation-of-state today (dimensionless)
      - wa: CPL evolution parameter (dimensionless)
      - include_radiation: if True, include Ωr in late-time background; else Ωr=0 for distances
      - Tcmb_K: CMB temperature [K] used for Ωr (and always for predicted r_d)
      - Neff: effective relativistic species used for Ωr (and always for predicted r_d)
    """
    model: ModelName
    H0_km_s_Mpc: float
    Omega_b_h2: float
    Omega_c_h2: float
    Omega_k: float
    w0: float
    wa: float
    include_radiation: bool
    Tcmb_K: float
    Neff: float


# ----------------------------
# Internal helpers
# ----------------------------

@dataclass(frozen=True)
class _Precomp:
    model: ModelName
    H0: float
    Om: float
    Ok: float
    Or: float
    Ode: float
    w0: float
    wa: float


def _as_array(z: float | np.ndarray) -> np.ndarray:
    return np.asarray(z, dtype=float)


def _validate_settings(settings: IntegrationSettings) -> None:
    if settings.method not in ("simpson_grid_interp", "simpson_per_z"):
        raise CosmologyError(f"Unknown integration method: {settings.method!r}.")
    if not (np.isfinite(settings.rtol) and settings.rtol >= 0):
        raise CosmologyError(f"settings.rtol must be finite and >= 0; got {settings.rtol!r}.")
    if not (np.isfinite(settings.atol) and settings.atol >= 0):
        raise CosmologyError(f"settings.atol must be finite and >= 0; got {settings.atol!r}.")
    if not isinstance(settings.n0, int) or settings.n0 < 2 or (settings.n0 % 2 != 0):
        raise CosmologyError(f"settings.n0 must be an even int >= 2; got {settings.n0!r}.")
    if not isinstance(settings.nmax, int) or settings.nmax < settings.n0 or (settings.nmax % 2 != 0):
        raise CosmologyError(
            f"settings.nmax must be an even int >= n0; got nmax={settings.nmax!r}, n0={settings.n0!r}."
        )


def _validate_rd_settings(settings: SoundHorizonSettings) -> None:
    if not (np.isfinite(settings.rtol) and settings.rtol >= 0):
        raise CosmologyError(f"RD settings.rtol must be finite and >= 0; got {settings.rtol!r}.")
    if not (np.isfinite(settings.atol) and settings.atol >= 0):
        raise CosmologyError(f"RD settings.atol must be finite and >= 0; got {settings.atol!r}.")
    if not isinstance(settings.n0, int) or settings.n0 < 2 or (settings.n0 % 2 != 0):
        raise CosmologyError(f"RD settings.n0 must be an even int >= 2; got {settings.n0!r}.")
    if not isinstance(settings.nmax, int) or settings.nmax < settings.n0 or (settings.nmax % 2 != 0):
        raise CosmologyError(
            f"RD settings.nmax must be an even int >= n0; got nmax={settings.nmax!r}, n0={settings.n0!r}."
        )
    if not (np.isfinite(settings.zmax) and settings.zmax > 1e4):
        raise CosmologyError(f"RD settings.zmax must be finite and > 1e4; got {settings.zmax!r}.")


def _model_ok(params: CosmoParams) -> float:
    # flat_lcdm forces Ωk=0 in the helper AND validation enforces Omega_k ~ 0.
    return 0.0 if params.model == "flat_lcdm" else float(params.Omega_k)


def _model_w(params: CosmoParams) -> tuple[float, float]:
    # lcdm / flat_lcdm: w=-1; wcdm: constant w0; cpl: (w0, wa).
    if params.model in ("flat_lcdm", "lcdm"):
        return -1.0, 0.0
    if params.model == "wcdm":
        return float(params.w0), 0.0
    # cpl
    return float(params.w0), float(params.wa)


def _h(params: CosmoParams) -> float:
    return float(params.H0_km_s_Mpc) / 100.0


def omega_m(params: CosmoParams) -> float:
    """Total matter density Ωm = (Ω_b h^2 + Ω_c h^2)/h^2."""
    h = _h(params)
    if not (np.isfinite(h) and h > 0):
        raise CosmologyError("H0_km_s_Mpc must be > 0 and finite to derive Ωm.")
    omh2 = float(params.Omega_b_h2) + float(params.Omega_c_h2)
    return float(omh2 / (h * h))


def omega_baryon(params: CosmoParams) -> float:
    """Baryon density Ωb = (Ω_b h^2)/h^2."""
    h = _h(params)
    if not (np.isfinite(h) and h > 0):
        raise CosmologyError("H0_km_s_Mpc must be > 0 and finite to derive Ωb.")
    return float(float(params.Omega_b_h2) / (h * h))


def omega_cdm(params: CosmoParams) -> float:
    """CDM density Ωc = (Ω_c h^2)/h^2."""
    h = _h(params)
    if not (np.isfinite(h) and h > 0):
        raise CosmologyError("H0_km_s_Mpc must be > 0 and finite to derive Ωc.")
    return float(float(params.Omega_c_h2) / (h * h))


def _omega_gamma_h2(Tcmb_K: float) -> float:
    # Ωγ h^2 = 2.469e-5 * (Tcmb/2.7255)^4
    T = float(Tcmb_K)
    if not (np.isfinite(T) and T > 0):
        raise CosmologyError(f"Tcmb_K must be > 0 and finite; got {T!r}.")
    return float(2.469e-5 * (T / 2.7255) ** 4)


def omega_gamma(params: CosmoParams) -> float:
    """Photon density Ωγ at z=0 (dimensionless)."""
    h = _h(params)
    if not (np.isfinite(h) and h > 0):
        raise CosmologyError("H0_km_s_Mpc must be > 0 and finite to compute Ωγ.")
    return float(_omega_gamma_h2(params.Tcmb_K) / (h * h))


def _omega_radiation_always(params: CosmoParams) -> float:
    """
    Radiation density Ωr at z=0, computed *unconditionally* from (Tcmb, Neff).

    This is used for early-universe quantities like r_d even if params.include_radiation=False,
    to avoid silently setting Ωr=0 in early-universe calculations.
    """
    h = _h(params)
    if not (np.isfinite(h) and h > 0):
        raise CosmologyError("H0_km_s_Mpc must be > 0 and finite to compute Ωr.")
    T = float(params.Tcmb_K)
    Neff = float(params.Neff)
    if not (np.isfinite(T) and T > 0):
        raise CosmologyError(f"Tcmb_K must be > 0 and finite to compute Ωr; got {T!r}.")
    if not (np.isfinite(Neff) and Neff >= 0):
        raise CosmologyError(f"Neff must be >= 0 and finite to compute Ωr; got {Neff!r}.")
    omega_gamma = _omega_gamma_h2(T) / (h * h)
    omega_r = omega_gamma * (1.0 + 0.22710731766 * Neff)
    return float(omega_r)


def _precompute(params: CosmoParams) -> _Precomp:
    validate_params(params)
    Ok = _model_ok(params)
    Or = omega_radiation(params)
    Om = omega_m(params)
    Ode = 1.0 - float(Om) - Ok - Or
    w0, wa = _model_w(params)
    return _Precomp(
        model=params.model,
        H0=float(params.H0_km_s_Mpc),
        Om=float(Om),
        Ok=float(Ok),
        Or=float(Or),
        Ode=float(Ode),
        w0=float(w0),
        wa=float(wa),
    )


def _precompute_for_rd(params: CosmoParams) -> _Precomp:
    # Early-universe precompute always uses Ωr(Tcmb,Neff) regardless of include_radiation flag.
    validate_params(params)
    Ok = _model_ok(params)
    Or = _omega_radiation_always(params)
    Om = omega_m(params)
    Ode = 1.0 - float(Om) - Ok - Or
    w0, wa = _model_w(params)
    return _Precomp(
        model=params.model,
        H0=float(params.H0_km_s_Mpc),
        Om=float(Om),
        Ok=float(Ok),
        Or=float(Or),
        Ode=float(Ode),
        w0=float(w0),
        wa=float(wa),
    )


def _de_factor(onepz: np.ndarray, z: np.ndarray, model: ModelName, w0: float, wa: float) -> np.ndarray:
    # rho_de(z)/rho_de(0)
    if model in ("flat_lcdm", "lcdm"):
        return np.ones_like(z)
    if model == "wcdm":
        return onepz ** (3.0 * (1.0 + w0))
    # CPL: (1+z)^{3(1+w0+wa)} * exp(-3 wa z/(1+z))
    return (onepz ** (3.0 * (1.0 + w0 + wa))) * np.exp(-3.0 * wa * (z / onepz))


def _Ez2(z: np.ndarray, pre: _Precomp) -> np.ndarray:
    onepz = 1.0 + z
    de = pre.Ode * _de_factor(onepz, z, pre.model, pre.w0, pre.wa)
    return (pre.Om * onepz**3) + (pre.Ok * onepz**2) + (pre.Or * onepz**4) + de


def _simpson_integral_from_samples(f: np.ndarray, a: float, b: float) -> float:
    # Composite Simpson rule over uniform grid; f has length n+1 with even n.
    n = f.size - 1
    h = (b - a) / n
    s_odd = np.sum(f[1:-1:2])
    s_even = np.sum(f[2:-2:2])
    return float((h / 3.0) * (f[0] + f[-1] + 4.0 * s_odd + 2.0 * s_even))


def _integral_0_z_simpson_refine(z: float, pre: _Precomp, settings: IntegrationSettings) -> float:
    """
    Returns chi(z) = ∫_0^z dz'/E(z') (dimensionless).

    Uses Simpson error estimate ~ |I_2n - I_n|/15 and a small atol floor.
    """
    z = float(z)
    if z < 0:
        raise CosmologyError(f"z must be >= 0; got {z}.")
    if z == 0.0:
        return 0.0

    eps = float(np.finfo(float).eps)
    atol_floor = 64.0 * eps * max(1.0, abs(z))

    n = int(settings.n0)

    def compute_I(nsub: int) -> float:
        x = np.linspace(0.0, z, nsub + 1, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            Ez2 = _Ez2(x, pre)
            Ez = np.sqrt(Ez2)
        if np.any(~np.isfinite(Ez)) or np.any(Ez <= 0.0):
            raise CosmologyError("E(z) became non-finite or non-positive during integration.")
        f = 1.0 / Ez
        return _simpson_integral_from_samples(f, 0.0, z)

    I_n = compute_I(n)
    last_err = None

    while True:
        n2 = n * 2
        if n2 > settings.nmax:
            err_str = f"{last_err:.6e}" if last_err is not None else "nan"
            raise CosmologyError(
                f"Simpson refinement failed to converge by nmax={settings.nmax} for z={z}. "
                f"Last n={n}, err_est={err_str}."
            )

        I_2n = compute_I(n2)
        err_est = abs(I_2n - I_n) / 15.0
        tol = max(float(settings.atol), atol_floor) + float(settings.rtol) * abs(I_2n)

        if err_est <= tol:
            return float(I_2n)

        last_err = err_est
        n = n2
        I_n = I_2n


def _chi_simpson_per_z(z: np.ndarray, pre: _Precomp, settings: IntegrationSettings) -> np.ndarray:
    z_flat = z.ravel()
    out = np.empty_like(z_flat, dtype=float)
    for i, zi in enumerate(z_flat):
        out[i] = _integral_0_z_simpson_refine(float(zi), pre, settings)
    return out.reshape(z.shape)


def _chi_simpson_grid_interp(z: np.ndarray, pre: _Precomp, settings: IntegrationSettings) -> np.ndarray:
    """
    Shared-grid chi(z) with cumulative integration + interpolation.
    """
    zmax = float(np.max(z))
    if zmax < 0:
        raise CosmologyError("All z must be >= 0.")
    if zmax == 0.0:
        return np.zeros_like(z, dtype=float)

    eps = float(np.finfo(float).eps)
    atol_floor = 64.0 * eps * max(1.0, abs(zmax))

    n = int(settings.n0)

    def total_integral(nsub: int) -> tuple[float, np.ndarray, np.ndarray]:
        x = np.linspace(0.0, zmax, nsub + 1, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            Ez2 = _Ez2(x, pre)
            Ez = np.sqrt(Ez2)
        if np.any(~np.isfinite(Ez)) or np.any(Ez <= 0.0):
            raise CosmologyError("E(z) became non-finite or non-positive on the shared grid.")
        f = 1.0 / Ez
        I = _simpson_integral_from_samples(f, 0.0, zmax)
        return I, x, f

    I_n, _, _ = total_integral(n)
    x_final = None
    f_final = None
    last_err = None

    while True:
        n2 = n * 2
        if n2 > settings.nmax:
            err_str = f"{last_err:.6e}" if last_err is not None else "nan"
            raise CosmologyError(
                f"Simpson grid refinement failed to converge by nmax={settings.nmax} for zmax={zmax}. "
                f"Last n={n}, err_est={err_str}."
            )

        I_2n, x2, f2 = total_integral(n2)
        err_est = abs(I_2n - I_n) / 15.0
        tol = max(float(settings.atol), atol_floor) + float(settings.rtol) * abs(I_2n)

        if err_est <= tol:
            x_final = x2
            f_final = f2
            break

        last_err = err_est
        n = n2
        I_n = I_2n

    assert x_final is not None and f_final is not None

    N = len(x_final) - 1
    h = zmax / N
    chi_grid = np.zeros(N + 1, dtype=float)

    for k in range(0, N - 1, 2):
        inc = (h / 3.0) * (f_final[k] + 4.0 * f_final[k + 1] + f_final[k + 2])
        chi_grid[k + 2] = chi_grid[k] + inc
        chi_grid[k + 1] = chi_grid[k] + 0.5 * h * (f_final[k] + f_final[k + 1])

    if chi_grid[-1] == 0.0 and N >= 2:
        chi_grid[-1] = _simpson_integral_from_samples(f_final, 0.0, zmax)

    z_flat = z.ravel()
    chi_flat = np.interp(z_flat, x_final, chi_grid)
    return chi_flat.reshape(z.shape)


def _chi_integral(z: np.ndarray, pre: _Precomp, settings: IntegrationSettings) -> np.ndarray:
    _validate_settings(settings)
    if np.any(z < 0):
        raise CosmologyError("All z must be >= 0.")
    if settings.method == "simpson_per_z":
        return _chi_simpson_per_z(z, pre, settings)
    return _chi_simpson_grid_interp(z, pre, settings)


def _transverse_from_chi(chi: np.ndarray, pre: _Precomp) -> np.ndarray:
    Dh0 = C_KM_S / pre.H0  # Mpc
    Dc = Dh0 * chi
    Ok = pre.Ok

    if Ok == 0.0:
        return Dc

    absOk = abs(Ok)
    t = absOk * chi * chi
    small = t < 1e-8

    out = np.empty_like(Dc, dtype=float)

    if np.any(small):
        chi_s = chi[small]
        chi2 = chi_s * chi_s
        out[small] = Dh0 * (chi_s + Ok * chi_s * chi2 / 6.0 + (Ok * Ok) * chi_s * chi2 * chi2 / 120.0)

    if np.any(~small):
        chi_l = chi[~small]
        x = np.sqrt(absOk) * chi_l
        if Ok > 0.0:
            out[~small] = (Dh0 / np.sqrt(Ok)) * np.sinh(x)
        else:
            out[~small] = (Dh0 / np.sqrt(absOk)) * np.sin(x)

    return out


# ----------------------------
# Public cosmology functions
# ----------------------------

def omega_radiation(params: CosmoParams) -> float:
    """
    Radiation density Ωr at z=0 (dimensionless), for the *late-time background*.

    If params.include_radiation is True, uses:
      Ωγ h^2 = 2.469e-5 * (Tcmb/2.7255)^4
      Ωr = Ωγ * (1 + 0.22710731766 * Neff)

    If include_radiation is False: returns 0.0 exactly.
    """
    if not params.include_radiation:
        return 0.0
    return _omega_radiation_always(params)


def omega_de(params: CosmoParams) -> float:
    """
    Dark energy density Ωde at z=0 from closure (dimensionless).

    Definition (model-enforced curvature):
      Ok_eff = 0.0 if model=="flat_lcdm" else Omega_k
      Ωde = 1 - Ωm - Ok_eff - Ωr
    """
    Ok_eff = 0.0 if params.model == "flat_lcdm" else params.Omega_k
    return float(1.0 - omega_m(params) - Ok_eff - omega_radiation(params))


def validate_params(params: CosmoParams) -> None:
    """
    Validate cosmology parameters.

    Raises:
      - CosmologyError for invalid or unphysical values.

    Units:
      - H0_km_s_Mpc in km/s/Mpc (must be > 0)
      - Omega_b_h2, Omega_c_h2 are physical densities (must be finite; baryons >0; CDM >=0)
      - Tcmb_K in K (must be > 0 if include_radiation=True)
      - Ω values dimensionless
    """
    if params.model not in ("flat_lcdm", "lcdm", "wcdm", "cpl"):
        raise CosmologyError(f"Unsupported model: {params.model!r}.")

    H0 = float(params.H0_km_s_Mpc)
    if not (np.isfinite(H0) and H0 > 0):
        raise CosmologyError(f"H0_km_s_Mpc must be > 0 and finite; got {H0!r}.")

    obh2 = float(params.Omega_b_h2)
    och2 = float(params.Omega_c_h2)
    if not (np.isfinite(obh2) and obh2 > 0.0):
        raise CosmologyError(f"Omega_b_h2 must be finite and > 0; got {obh2!r}.")
    if not (np.isfinite(och2) and och2 >= 0.0):
        raise CosmologyError(f"Omega_c_h2 must be finite and >= 0; got {och2!r}.")

    # Derived Ωm should be sane
    Om = omega_m(params)
    if not (np.isfinite(Om) and 0.0 <= Om <= 2.0):
        raise CosmologyError(f"Derived Omega_m must be finite and in [0, 2]; got {Om!r}.")

    Ok = float(params.Omega_k)
    if not (np.isfinite(Ok) and -2.0 <= Ok <= 2.0):
        raise CosmologyError(f"Omega_k must be finite and in [-2, 2]; got {Ok!r}.")

    if params.model == "flat_lcdm":
        if abs(Ok) > 1e-12:
            raise CosmologyError(f"Model 'flat_lcdm' requires Omega_k=0; got Omega_k={Ok}.")

    w0 = float(params.w0)
    wa = float(params.wa)
    if not np.isfinite(w0):
        raise CosmologyError(f"w0 must be finite; got {w0!r}.")
    if not np.isfinite(wa):
        raise CosmologyError(f"wa must be finite; got {wa!r}.")

    if params.include_radiation:
        T = float(params.Tcmb_K)
        Neff = float(params.Neff)
        if not (np.isfinite(T) and T > 0):
            raise CosmologyError(f"Tcmb_K must be > 0 and finite when include_radiation=True; got {T!r}.")
        if not (np.isfinite(Neff) and Neff >= 0):
            raise CosmologyError(f"Neff must be >= 0 and finite when include_radiation=True; got {Neff!r}.")

    # Closure check for the *late-time* background (uses include_radiation flag)
    Or = omega_radiation(params)
    Ok_eff = _model_ok(params)
    Ode_eff = 1.0 - Om - Ok_eff - Or
    if not np.isfinite(Ode_eff):
        raise CosmologyError("Derived Omega_de is non-finite.")
    if Ode_eff < -1e-10:
        raise CosmologyError(
            f"Derived Omega_de is negative: Ωde = 1-Ωm-Ωk-Ωr = {Ode_eff:.6e}."
        )


def E_z(z: float | np.ndarray, params: CosmoParams) -> np.ndarray:
    """
    Dimensionless expansion function E(z) = H(z)/H0.
    """
    pre = _precompute(params)
    zarr = _as_array(z)
    if np.any(zarr < 0):
        raise CosmologyError("All z must be >= 0.")
    Ez2 = _Ez2(zarr, pre)
    if np.any(~np.isfinite(Ez2)) or np.any(Ez2 <= 0):
        raise CosmologyError("E(z)^2 became non-finite or non-positive.")
    return np.sqrt(Ez2)


def H_z_km_s_Mpc(z: float | np.ndarray, params: CosmoParams) -> np.ndarray:
    """
    Hubble rate H(z) in km/s/Mpc.
    """
    pre = _precompute(params)
    zarr = _as_array(z)
    if np.any(zarr < 0):
        raise CosmologyError("All z must be >= 0.")
    Ez2 = _Ez2(zarr, pre)
    if np.any(~np.isfinite(Ez2)) or np.any(Ez2 <= 0):
        raise CosmologyError("E(z)^2 became non-finite or non-positive.")
    return pre.H0 * np.sqrt(Ez2)


def comoving_radial_distance_Mpc(
    z: float | np.ndarray,
    params: CosmoParams,
    settings: IntegrationSettings = DEFAULT,
) -> np.ndarray:
    """
    Line-of-sight comoving radial distance D_c(z) in Mpc.
    """
    pre = _precompute(params)
    zarr = _as_array(z)
    if np.any(zarr < 0):
        raise CosmologyError("All z must be >= 0.")
    chi = _chi_integral(zarr, pre, settings)
    Dh0 = C_KM_S / pre.H0  # Mpc
    return Dh0 * chi


def transverse_comoving_distance_Mpc(
    z: float | np.ndarray,
    params: CosmoParams,
    settings: IntegrationSettings = DEFAULT,
) -> np.ndarray:
    """
    Transverse comoving distance D_m(z) in Mpc, curvature-aware.
    """
    pre = _precompute(params)
    zarr = _as_array(z)
    if np.any(zarr < 0):
        raise CosmologyError("All z must be >= 0.")
    chi = _chi_integral(zarr, pre, settings)
    return _transverse_from_chi(chi, pre)


def angular_diameter_distance_Mpc(
    z: float | np.ndarray,
    params: CosmoParams,
    settings: IntegrationSettings = DEFAULT,
) -> np.ndarray:
    """
    Angular diameter distance D_a(z) in Mpc.
    """
    zarr = _as_array(z)
    Dm = transverse_comoving_distance_Mpc(zarr, params, settings=settings)
    return Dm / (1.0 + zarr)


def luminosity_distance_Mpc(
    z: float | np.ndarray,
    params: CosmoParams,
    settings: IntegrationSettings = DEFAULT,
) -> np.ndarray:
    """
    Luminosity distance D_l(z) in Mpc.
    """
    zarr = _as_array(z)
    Dm = transverse_comoving_distance_Mpc(zarr, params, settings=settings)
    return Dm * (1.0 + zarr)


def hubble_distance_Mpc(z: float | np.ndarray, params: CosmoParams) -> np.ndarray:
    """
    Hubble distance D_h(z) = c / H(z) in Mpc.
    """
    Hz = H_z_km_s_Mpc(z, params)  # km/s/Mpc
    return C_KM_S / Hz            # Mpc


def volume_distance_Mpc(
    z: float | np.ndarray,
    params: CosmoParams,
    settings: IntegrationSettings = DEFAULT,
) -> np.ndarray:
    """
    Volume-averaged BAO distance D_v(z) in Mpc.
    """
    zarr = _as_array(z)
    if np.any(zarr < 0):
        raise CosmologyError("All z must be >= 0.")
    Dm = transverse_comoving_distance_Mpc(zarr, params, settings=settings)
    Hz = H_z_km_s_Mpc(zarr, params)
    cz_over_H = (C_KM_S * zarr) / Hz  # Mpc
    with np.errstate(invalid="ignore"):
        return np.cbrt(Dm * Dm * cz_over_H)


def distance_modulus_mag(
    z: float | np.ndarray,
    params: CosmoParams,
    settings: IntegrationSettings = DEFAULT,
) -> np.ndarray:
    """
    Distance modulus μ(z) in magnitudes.
    """
    Dl = luminosity_distance_Mpc(z, params, settings=settings)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 5.0 * np.log10(Dl) + 25.0


# ----------------------------
# Early-universe: z_drag and r_d
# ----------------------------

def z_drag(params: CosmoParams) -> float:
    """
    Drag-epoch redshift z_d via Eisenstein & Hu (1998) fitting formula.

    Uses:
      ωm = Ωm h^2 = Omega_b_h2 + Omega_c_h2
      ωb = Ωb h^2 = Omega_b_h2
    """
    validate_params(params)
    wm = float(params.Omega_b_h2) + float(params.Omega_c_h2)
    wb = float(params.Omega_b_h2)
    if not (np.isfinite(wm) and wm > 0):
        raise CosmologyError("Omega_b_h2 + Omega_c_h2 must be finite and > 0 for z_drag.")
    if not (np.isfinite(wb) and wb > 0):
        raise CosmologyError("Omega_b_h2 must be finite and > 0 for z_drag.")

    # Eisenstein & Hu 1998 (standard)
    b1 = 0.313 * (wm ** (-0.419)) * (1.0 + 0.607 * (wm ** 0.674))
    b2 = 0.238 * (wm ** 0.223)
    zd = 1291.0 * (wm ** 0.251) / (1.0 + 0.659 * (wm ** 0.828)) * (1.0 + b1 * (wb ** b2))

    if not (np.isfinite(zd) and zd > 0):
        raise CosmologyError(f"Computed z_drag is invalid: {zd!r}.")
    return float(zd)


def _sound_speed_km_s(z: np.ndarray, params: CosmoParams) -> np.ndarray:
    """
    Photon-baryon sound speed:
      c_s = c / sqrt(3(1+R))
      R(z) = 3 ρ_b / (4 ρ_γ) = (3 Ωb) / (4 Ωγ) * 1/(1+z)
    """
    zb = _as_array(z)
    if np.any(zb < 0):
        raise CosmologyError("z must be >= 0 in sound speed.")
    Ob = omega_baryon(params)
    Og = omega_gamma(params)
    if not (np.isfinite(Ob) and Ob > 0):
        raise CosmologyError("Ωb must be > 0 and finite for sound speed.")
    if not (np.isfinite(Og) and Og > 0):
        raise CosmologyError("Ωγ must be > 0 and finite for sound speed.")
    onepz = 1.0 + zb
    R = (3.0 * Ob) / (4.0 * Og) / onepz
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        cs = C_KM_S / np.sqrt(3.0 * (1.0 + R))
    if np.any(~np.isfinite(cs)) or np.any(cs <= 0):
        raise CosmologyError("Computed c_s became non-finite or non-positive.")
    return cs


def sound_horizon_rd_Mpc(params: CosmoParams, settings: SoundHorizonSettings = RD_DEFAULT) -> float:
    """
    Predict the sound horizon at the drag epoch r_d in Mpc.

    Computation:
      - z_d from z_drag(params)
      - r_d = ∫_{z_d}^{∞} c_s(z)/H(z) dz
      - Integral performed over y = ln(1+z) on [ln(1+z_d), ln(1+z_max)] with Simpson refinement.

    Notes:
      - Uses Ωr computed from (Tcmb_K, Neff) even if params.include_radiation=False.
      - Caches the result on the frozen CosmoParams instance for this settings object.
    """
    _validate_rd_settings(settings)

    # Cache on params (frozen dataclass; safe to bypass for performance)
    cache = getattr(params, "_rd_cache", None)
    if isinstance(cache, tuple) and len(cache) == 3:
        s0, rd0, zd0 = cache
        if s0 == settings and np.isfinite(rd0) and rd0 > 0 and np.isfinite(zd0) and zd0 > 0:
            return float(rd0)

    validate_params(params)

    # Early-universe needs Tcmb/Neff to be meaningful (even if include_radiation=False)
    _ = _omega_radiation_always(params)

    zd = z_drag(params)

    zmax = float(settings.zmax)
    if zmax <= zd:
        raise CosmologyError(f"RD settings.zmax={zmax} must exceed z_drag={zd}.")

    # Precompute for rd (Ωr always included)
    pre = _precompute_for_rd(params)

    y0 = math.log1p(zd)
    y1 = math.log1p(zmax)

    eps = float(np.finfo(float).eps)
    atol_floor = 64.0 * eps * max(1.0, abs(y1 - y0))

    n = int(settings.n0)

    def compute_I(nsub: int) -> float:
        y = np.linspace(y0, y1, nsub + 1, dtype=float)
        onepz = np.exp(y)  # = 1+z
        z = onepz - 1.0
        cs = _sound_speed_km_s(z, params)  # km/s
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            Ez2 = _Ez2(z, pre)
            Hz = pre.H0 * np.sqrt(Ez2)  # km/s/Mpc
        if np.any(~np.isfinite(Hz)) or np.any(Hz <= 0.0):
            raise CosmologyError("H(z) became non-finite or non-positive during r_d integration.")
        # dz = (1+z) dy = onepz dy
        f = (cs / Hz) * onepz  # Mpc
        if np.any(~np.isfinite(f)) or np.any(f <= 0.0):
            raise CosmologyError("Integrand for r_d became non-finite or non-positive.")
        return _simpson_integral_from_samples(f, y0, y1)

    I_n = compute_I(n)
    last_err = None

    while True:
        n2 = n * 2
        if n2 > settings.nmax:
            err_str = f"{last_err:.6e}" if last_err is not None else "nan"
            raise CosmologyError(
                f"r_d Simpson refinement failed to converge by nmax={settings.nmax}. "
                f"Last n={n}, err_est={err_str}."
            )

        I_2n = compute_I(n2)
        err_est = abs(I_2n - I_n) / 15.0
        tol = max(float(settings.atol), atol_floor) + float(settings.rtol) * abs(I_2n)

        if err_est <= tol:
            rd = float(I_2n)
            if not (np.isfinite(rd) and rd > 0.0):
                raise CosmologyError(f"Computed r_d is invalid: {rd!r}.")
            object.__setattr__(params, "_rd_cache", (settings, rd, float(zd)))
            return rd

        last_err = err_est
        n = n2
        I_n = I_2n


# New early-universe helper functions for compressed CMB quantities

def decoupling_redshift(params: CosmoParams) -> float:
    """
    Approximate photon decoupling (last-scattering) redshift z_* using the Hu & Sugiyama 1996 fitting formula.

    The formula is:
        z_* = 1048 * [1 + 0.00124 * (Ω_b h^2)^{-0.738}] * [1 + g1 * (Ω_m h^2)^{g2}]
    where
        g1 = 0.0783 * (Ω_b h^2)^{-0.238} / (1 + 39.5 * (Ω_b h^2)^{0.763}),
        g2 = 0.560 / (1 + 21.1 * (Ω_b h^2)^{1.81}),
        h = H0/100.

    Returns:
        z_* (float): decoupling redshift.
    """
    validate_params(params)
    wb = float(params.Omega_b_h2)
    wc = float(params.Omega_c_h2)
    if not (np.isfinite(wb) and wb > 0.0 and np.isfinite(wc) and wc >= 0.0):
        raise CosmologyError("Omega_b_h2 and Omega_c_h2 must be finite and >=0 for decoupling redshift.")
    wm = wb + wc
    # Compute g1 and g2 per Hu & Sugiyama 1996
    g1 = 0.0783 * (wb ** (-0.238)) / (1.0 + 39.5 * (wb ** 0.763))
    g2 = 0.560 / (1.0 + 21.1 * (wb ** 1.81))
    z_star = 1048.0 * (1.0 + 0.00124 * (wb ** (-0.738))) * (1.0 + g1 * (wm ** g2))
    if not (np.isfinite(z_star) and z_star > 0.0):
        raise CosmologyError(f"Computed decoupling redshift is invalid: {z_star!r}.")
    return float(z_star)


def sound_horizon_rs_Mpc(
    params: CosmoParams,
    z_start: float,
    settings: SoundHorizonSettings = RD_DEFAULT,
) -> float:
    """
    Compute the sound horizon at an arbitrary starting redshift z_start.

    Integrates the photon-baryon sound speed over H(z) from z_start to the upper limit
    settings.zmax using composite Simpson integration with refinement (analogous to
    ``sound_horizon_rd_Mpc``). This routine always includes radiation density from
    ``Tcmb_K`` and ``Neff``, regardless of ``include_radiation``.

    Args:
        params: cosmological parameters.
        z_start: integration lower limit (must be > 0).
        settings: integration control settings (rtol, atol, n0, nmax, zmax).

    Returns:
        r_s(z_start) in Mpc.
    """
    _validate_rd_settings(settings)
    z0 = float(z_start)
    if not (np.isfinite(z0) and z0 > 0.0):
        raise CosmologyError(f"z_start must be finite and > 0; got {z_start!r}.")
    # Use a per-settings cache keyed by (settings, z_start) on the params object
    cache = getattr(params, "_rs_cache", None)
    if isinstance(cache, dict):
        key = (settings, z0)
        if key in cache:
            val = cache[key]
            if np.isfinite(val) and val > 0.0:
                return float(val)
    else:
        cache = {}
    validate_params(params)
    # Force early-universe radiation density
    _ = _omega_radiation_always(params)
    zmax = float(settings.zmax)
    if zmax <= z0:
        raise CosmologyError(f"Sound horizon settings.zmax={zmax} must exceed z_start={z0}.")
    pre = _precompute_for_rd(params)
    y0 = math.log1p(z0)
    y1 = math.log1p(zmax)
    eps = float(np.finfo(float).eps)
    atol_floor = 64.0 * eps * max(1.0, abs(y1 - y0))
    n = int(settings.n0)
    def compute_I(nsub: int) -> float:
        y = np.linspace(y0, y1, nsub + 1, dtype=float)
        onepz = np.exp(y)
        z = onepz - 1.0
        cs = _sound_speed_km_s(z, params)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            Ez2 = _Ez2(z, pre)
            Hz = pre.H0 * np.sqrt(Ez2)
        if np.any(~np.isfinite(Hz)) or np.any(Hz <= 0.0):
            raise CosmologyError("H(z) became non-finite or non-positive during r_s integration.")
        f = (cs / Hz) * onepz
        if np.any(~np.isfinite(f)) or np.any(f <= 0.0):
            raise CosmologyError("Integrand for r_s became non-finite or non-positive.")
        return _simpson_integral_from_samples(f, y0, y1)
    I_n = compute_I(n)
    last_err = None
    while True:
        n2 = n * 2
        if n2 > settings.nmax:
            err_str = f"{last_err:.6e}" if last_err is not None else "nan"
            raise CosmologyError(
                f"r_s Simpson refinement failed to converge by nmax={settings.nmax}. "
                f"Last n={n}, err_est={err_str}."
            )
        I_2n = compute_I(n2)
        err_est = abs(I_2n - I_n) / 15.0
        tol = max(float(settings.atol), atol_floor) + float(settings.rtol) * abs(I_2n)
        if err_est <= tol:
            rs_val = float(I_2n)
            if not (np.isfinite(rs_val) and rs_val > 0.0):
                raise CosmologyError(f"Computed r_s is invalid: {rs_val!r}.")
            cache[(settings, z0)] = rs_val
            object.__setattr__(params, "_rs_cache", cache)
            return rs_val
        last_err = err_est
        n = n2
        I_n = I_2n


def acoustic_scale_lA(params: CosmoParams, settings: IntegrationSettings = DEFAULT) -> float:
    """
    Compute the acoustic scale l_A defined as π (1+z_*) D_A(z_*) / r_s(z_*).

    Here z_* = ``decoupling_redshift(params)``. D_A is the angular diameter distance in Mpc
    to z_*, computed using the late-time integration settings; r_s(z_*) is computed with
    ``sound_horizon_rs_Mpc`` and the default ``RD_DEFAULT`` settings.

    Returns:
        l_A (dimensionless).
    """
    z_star = decoupling_redshift(params)
    Da = angular_diameter_distance_Mpc(z_star, params, settings=settings)
    rs = sound_horizon_rs_Mpc(params, z_star, settings=RD_DEFAULT)
    return float(math.pi * (1.0 + z_star) * Da / rs)


def shift_parameter_R(params: CosmoParams, settings: IntegrationSettings = DEFAULT) -> float:
    """
    Compute the CMB shift parameter R.

    R = √(Ω_m) * (H0/c) * D_M(z_*), where z_* is the decoupling redshift. D_M is
    the transverse comoving distance in Mpc and Ω_m is derived from ``Omega_b_h2``
    and ``Omega_c_h2``. H0 is in km/s/Mpc and c in km/s, ensuring R is dimensionless.

    Returns:
        R (dimensionless).
    """
    z_star = decoupling_redshift(params)
    Dm = transverse_comoving_distance_Mpc(z_star, params, settings=settings)
    Om = omega_m(params)
    H0 = float(params.H0_km_s_Mpc)
    return float(math.sqrt(Om) * (H0 / C_KM_S) * Dm)


def sanity_checks(
    params: CosmoParams,
    z_grid: np.ndarray | None = None,
    settings: IntegrationSettings = DEFAULT,
) -> dict[str, float | bool]:
    """
    Run non-IO sanity checks and return metrics / flags.

    Requirements:
      - Raises CosmologyError ONLY for invalid parameters (i.e., validate_params failures).
      - Must NOT crash on tolerance failures; return flags/metrics instead.

    Returned dict includes metrics for:
      * closure values (Ωr, Ωde)
      * E(0) check
      * identity checks: Dl vs (1+z)^2 Da, Dm vs (1+z)Da
      * flat check: if Ωk=0 then Dm≈Dc
      * monotonicity check for Dc on a grid
      * small-z checks for Dc and Dl ~ (c/H0)z
      * early-universe diagnostics (if computable):
          - z_drag
          - rd_predicted_Mpc
    """
    validate_params(params)
    pre = _precompute(params)

    metrics: dict[str, float | bool] = {}

    Or0 = omega_radiation(params)
    Ode0_eff = 1.0 - pre.Om - pre.Ok - pre.Or
    metrics["Omega_m0"] = float(pre.Om)
    metrics["Omega_r0"] = float(Or0)
    metrics["Omega_de0"] = float(Ode0_eff)

    E0 = float(E_z(0.0, params))
    metrics["E0"] = float(E0)
    metrics["E0_abs_err"] = float(abs(E0 - 1.0))

    # Early-universe diagnostics (best-effort, do not raise)
    def _safe_scalar(fn, default: float = float("nan")) -> float:
        try:
            v = float(fn())
            return v if np.isfinite(v) else default
        except Exception:
            return default

    metrics["z_drag"] = _safe_scalar(lambda: z_drag(params))
    metrics["rd_predicted_Mpc"] = _safe_scalar(lambda: sound_horizon_rd_Mpc(params, settings=RD_DEFAULT))

    if z_grid is None:
        z_grid = np.unique(np.concatenate([
            np.array([0.0, 1e-4, 1e-3, 1e-2], dtype=float),
            np.linspace(0.0, 2.0, 201, dtype=float)
        ]))
    else:
        z_grid = np.asarray(z_grid, dtype=float)

    if np.any(z_grid < 0):
        metrics["z_grid_has_negative"] = True
        z_use = z_grid[z_grid >= 0]
        if z_use.size == 0:
            metrics["numerics_ok"] = False
            return metrics
    else:
        metrics["z_grid_has_negative"] = False
        z_use = z_grid

    numerics_ok = True

    def _safe_call(fn, default: np.ndarray) -> np.ndarray:
        nonlocal numerics_ok
        try:
            return fn()
        except Exception:
            numerics_ok = False
            return default

    zeros = np.zeros_like(z_use, dtype=float)

    Dc = _safe_call(lambda: comoving_radial_distance_Mpc(z_use, params, settings=settings), zeros)
    Dm = _safe_call(lambda: transverse_comoving_distance_Mpc(z_use, params, settings=settings), zeros)
    Da = _safe_call(lambda: angular_diameter_distance_Mpc(z_use, params, settings=settings), zeros)
    Dl = _safe_call(lambda: luminosity_distance_Mpc(z_use, params, settings=settings), zeros)
    Hz = _safe_call(lambda: H_z_km_s_Mpc(z_use, params), np.full_like(z_use, np.nan))

    metrics["numerics_ok"] = bool(numerics_ok)

    with np.errstate(divide="ignore", invalid="ignore"):
        id1 = np.abs(Dl - (1.0 + z_use) ** 2 * Da)
        denom1 = np.maximum(np.abs(Dl), 1e-30)
        rel1 = id1 / denom1
        metrics["identity_Dl_vs_(1+z)^2_Da_max_rel_err"] = float(np.nanmax(rel1))

        id2 = np.abs(Dm - (1.0 + z_use) * Da)
        denom2 = np.maximum(np.abs(Dm), 1e-30)
        rel2 = id2 / denom2
        metrics["identity_Dm_vs_(1+z)_Da_max_rel_err"] = float(np.nanmax(rel2))

    if abs(pre.Ok) == 0.0:
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.abs(Dm - Dc) / np.maximum(np.abs(Dc), 1e-30)
            metrics["flat_Dm_vs_Dc_max_rel_err"] = float(np.nanmax(rel))
    else:
        metrics["flat_Dm_vs_Dc_max_rel_err"] = float("nan")

    dDc = np.diff(Dc)
    min_diff = float(np.nanmin(dDc)) if dDc.size > 0 else float("nan")
    metrics["Dc_monotonic_min_diff_Mpc"] = min_diff
    metrics["Dc_monotonic_non_decreasing"] = bool(np.all(dDc >= -1e-12)) if dDc.size > 0 else True

    Dh0 = C_KM_S / pre.H0
    zpos = z_use[z_use > 0]
    if zpos.size > 0:
        z_small = float(zpos.min())
        Dc_small = float(_safe_call(lambda: comoving_radial_distance_Mpc(z_small, params, settings=settings), np.array(0.0)))
        Dl_small = float(_safe_call(lambda: luminosity_distance_Mpc(z_small, params, settings=settings), np.array(0.0)))
        approx = Dh0 * z_small
        metrics["smallz_z"] = float(z_small)
        metrics["smallz_Dc_rel_err"] = float(abs(Dc_small - approx) / max(abs(approx), 1e-30))
        metrics["smallz_Dl_rel_err"] = float(abs(Dl_small - approx) / max(abs(approx), 1e-30))
    else:
        metrics["smallz_z"] = float("nan")
        metrics["smallz_Dc_rel_err"] = float("nan")
        metrics["smallz_Dl_rel_err"] = float("nan")

    return metrics


__all__ = [
    "C_KM_S",
    "ModelName",
    "CosmologyError",
    "IntegrationSettings",
    "SoundHorizonSettings",
    "DEFAULT",
    "RD_DEFAULT",
    "CosmoParams",
    "omega_m",
    "omega_baryon",
    "omega_cdm",
    "omega_gamma",
    "omega_radiation",
    "omega_de",
    "validate_params",
    "E_z",
    "H_z_km_s_Mpc",
    "comoving_radial_distance_Mpc",
    "transverse_comoving_distance_Mpc",
    "angular_diameter_distance_Mpc",
    "luminosity_distance_Mpc",
    "hubble_distance_Mpc",
    "volume_distance_Mpc",
    "distance_modulus_mag",
    "z_drag",
    "sound_horizon_rd_Mpc",
    # New early-universe helpers for CMB compressed datasets
    "decoupling_redshift",
    "sound_horizon_rs_Mpc",
    "acoustic_scale_lA",
    "shift_parameter_R",
    "sanity_checks",
]
