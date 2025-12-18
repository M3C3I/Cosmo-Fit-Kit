# datasets.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence, Union, Tuple
import csv
import json
import os
from pathlib import Path

import numpy as np

# Allowed labels for the compressed CMB dataset. These correspond to quantities
# that can be predicted without a Boltzmann solver using the existing cosmology
# functions in cosmology.py. If a label not in this set is requested, the loader
# will fail fast.
CMB_ALLOWED_LABELS = {"R", "l_A", "Omega_b_h2", "Omega_c_h2"}


# ----------------------------
# Public dataclasses / types
# ----------------------------

@dataclass(frozen=True)
class SNData:
    name: str
    y_type: Literal["mu", "m"]
    z: np.ndarray           # shape (N,)
    y_mag: np.ndarray       # shape (N,)
    cov_mag2: np.ndarray    # shape (N,N)


@dataclass(frozen=True)
class BAOEntry:
    z: float
    observable: Literal["DM_over_rd", "DH_over_rd", "DV_over_rd", "DA_over_rd"]
    value: float
    sigma: float


@dataclass(frozen=True)
class BAOData:
    name: str
    entries: Tuple[BAOEntry, ...]
    cov: np.ndarray  # shape (N,N)


@dataclass(frozen=True)
class H0Prior:
    name: str
    H0_mean_km_s_Mpc: float
    H0_sigma_km_s_Mpc: float


# Compressed CMB constraint data. Each element of y_obs corresponds to a named
# quantity in ``labels`` and cov is the covariance matrix for those quantities.
@dataclass(frozen=True)
class CMBCompressedData:
    name: str
    y_obs: np.ndarray       # shape (N,)
    cov: np.ndarray         # shape (N,N)
    labels: Tuple[str, ...]  # length N


Dataset = Union[SNData, BAOData, H0Prior, CMBCompressedData]


# ----------------------------
# Validation helpers
# ----------------------------

def _require_finite_array(x: np.ndarray, name: str) -> None:
    if not isinstance(x, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray.")
    if np.any(~np.isfinite(x)):
        raise ValueError(f"{name} must be finite everywhere.")


def _check_cov_pd(cov: np.ndarray, name: str) -> None:
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"{name} must be square; got shape {cov.shape}.")
    if np.any(~np.isfinite(cov)):
        raise ValueError(f"{name} must be finite everywhere.")
    if not np.allclose(cov, cov.T, rtol=0.0, atol=1e-12):
        raise ValueError(f"{name} must be symmetric.")
    try:
        np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"{name} must be positive definite (Cholesky failed).") from e


def validate_dataset(ds: Dataset) -> None:
    """
    Validate a dataset.

    Checks:
      - shapes consistent
      - finiteness
      - z >= 0
      - sigma > 0
      - covariance (if present) symmetric + positive definite (Cholesky)

    Notes:
      - For SNData and BAOData covariance is required and validated.
      - BAOEntry.sigma is validated even if a full covariance is provided.
    """
    if isinstance(ds, SNData):
        if ds.y_type not in ("mu", "m"):
            raise ValueError(f"SNData.y_type must be 'mu' or 'm'; got {ds.y_type!r}.")
        z = np.asarray(ds.z, dtype=float)
        y = np.asarray(ds.y_mag, dtype=float)
        cov = np.asarray(ds.cov_mag2, dtype=float)
        if z.ndim != 1 or y.ndim != 1:
            raise ValueError("SNData.z and SNData.y_mag must be 1D arrays.")
        if z.shape[0] != y.shape[0]:
            raise ValueError("SNData.z and SNData.y_mag must have the same length.")
        if cov.shape != (z.size, z.size):
            raise ValueError(f"SNData.cov_mag2 must have shape (N,N) with N={z.size}; got {cov.shape}.")
        _require_finite_array(z, "SNData.z")
        _require_finite_array(y, "SNData.y_mag")
        if np.any(z < 0):
            raise ValueError("SNData.z must be >= 0.")
        _check_cov_pd(cov, "SNData.cov_mag2")
        return

    if isinstance(ds, BAOData):
        if not isinstance(ds.entries, tuple) or len(ds.entries) == 0:
            raise ValueError("BAOData.entries must be a non-empty tuple of BAOEntry.")
        n = len(ds.entries)
        cov = np.asarray(ds.cov, dtype=float)
        if cov.shape != (n, n):
            raise ValueError(f"BAOData.cov must have shape ({n},{n}); got {cov.shape}.")
        _check_cov_pd(cov, "BAOData.cov")
        # Enforce consistency between entry sigma and sqrt(diag(cov)) so users don't get misled.
        diag_sig = np.sqrt(np.diag(cov))
        sig_entry = np.asarray([float(e.sigma) for e in ds.entries], dtype=float)
        if not np.allclose(sig_entry, diag_sig, rtol=1e-6, atol=1e-12):
            raise ValueError(
                "BAOEntry.sigma values are inconsistent with sqrt(diag(cov)). "
                "Either (a) omit full cov and rely on sigma, or (b) set sigma to sqrt(diag(cov))."
            )

        for e in ds.entries:
            if e.observable not in ("DM_over_rd", "DH_over_rd", "DV_over_rd", "DA_over_rd"):
                raise ValueError(f"Invalid BAOEntry.observable: {e.observable!r}.")
            if not (np.isfinite(e.z) and e.z >= 0):
                raise ValueError(f"BAOEntry.z must be finite and >=0; got {e.z!r}.")
            if not np.isfinite(e.value):
                raise ValueError(f"BAOEntry.value must be finite; got {e.value!r}.")
            if not (np.isfinite(e.sigma) and e.sigma > 0):
                raise ValueError(f"BAOEntry.sigma must be finite and >0; got {e.sigma!r}.")
        return

    if isinstance(ds, H0Prior):
        if not np.isfinite(ds.H0_mean_km_s_Mpc):
            raise ValueError("H0Prior.H0_mean_km_s_Mpc must be finite.")
        if not (np.isfinite(ds.H0_sigma_km_s_Mpc) and ds.H0_sigma_km_s_Mpc > 0):
            raise ValueError("H0Prior.H0_sigma_km_s_Mpc must be finite and > 0.")
        return

    # Compressed CMB data validation
    if isinstance(ds, CMBCompressedData):
        # y_obs must be 1D array
        y = np.asarray(ds.y_obs, dtype=float)
        cov = np.asarray(ds.cov, dtype=float)
        labels = tuple(ds.labels)
        if y.ndim != 1:
            raise ValueError("CMBCompressedData.y_obs must be a 1D array.")
        n = y.size
        if cov.shape != (n, n):
            raise ValueError(f"CMBCompressedData.cov must have shape (N,N) with N={n}; got {cov.shape}.")
        _require_finite_array(y, "CMBCompressedData.y_obs")
        _check_cov_pd(cov, "CMBCompressedData.cov")
        if len(labels) != n:
            raise ValueError(
                f"CMBCompressedData.labels must have length {n}; got {len(labels)}."
            )
        for lab in labels:
            if lab not in CMB_ALLOWED_LABELS:
                raise ValueError(
                    f"Unsupported CMB label '{lab}'. Allowed labels: {sorted(CMB_ALLOWED_LABELS)}."
                )
        # Check for duplicate labels (warning - wasteful but not incorrect)
        import warnings
        unique_labels = set(labels)
        if len(unique_labels) < len(labels):
            dup_labels = [lab for lab in unique_labels if labels.count(lab) > 1]
            warnings.warn(
                f"CMBCompressedData has duplicate labels: {dup_labels}. "
                "This is wasteful as duplicate quantities will be computed multiple times.",
                UserWarning
            )
        return

    raise ValueError(f"Unknown dataset type: {type(ds).__name__}.")


# ----------------------------
# File parsing
# ----------------------------

def _read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _load_matrix_file(path: str) -> np.ndarray:
    ext = Path(path).suffix.lower()
    if ext == ".json":
        obj = json.loads(_read_text(path))
        mat = np.asarray(obj, dtype=float)
        if mat.ndim != 2:
            raise ValueError(f"Matrix JSON must be 2D; got ndim={mat.ndim}.")
        return mat
    if ext == ".csv":
        rows: list[list[float]] = []
        with open(path, "r", encoding="utf-8", newline="") as f:
            rdr = csv.reader(f)
            for row in rdr:
                if not row:
                    continue
                rows.append([float(x) for x in row])
        mat = np.asarray(rows, dtype=float)
        if mat.ndim != 2:
            raise ValueError(f"Matrix CSV must be 2D; got ndim={mat.ndim}.")
        return mat
    raise ValueError(f"Unsupported matrix file extension for {path!r} (use .json or .csv).")


def _parse_csv_with_metadata(path: str) -> tuple[dict[str, str], list[dict[str, str]]]:
    meta: dict[str, str] = {}
    data_rows: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        # Read metadata lines
        pos = f.tell()
        line = f.readline()
        while line.startswith("#"):
            line_str = line[1:].strip()
            if line_str:
                if ":" in line_str:
                    k, v = line_str.split(":", 1)
                    meta[k.strip()] = v.strip()
            pos = f.tell()
            line = f.readline()
        # Rewind to start of header line (first non-metadata)
        f.seek(pos)
        rdr = csv.DictReader(f)
        for row in rdr:
            if row is None:
                continue
            # Skip blank lines
            if all((v is None or str(v).strip() == "") for v in row.values()):
                continue
            data_rows.append({k: ("" if v is None else str(v).strip()) for k, v in row.items()})
    return meta, data_rows


def load_dataset(path: str) -> Dataset:
    """
    Load a dataset from a file.

    Supported formats:
      - JSON with top-level key "dataset_type"
      - CSV with comment metadata lines "# dataset_type: ..."

    CSV notes:
      - SN CSV supports diagonal uncertainties via a "sigma_mag" column (promoted to full covariance).
      - BAO CSV expects columns: z, observable, value, sigma (covariance defaults to diagonal unless cov_path provided).
      - cov_path (optional) metadata key can point to a .json or .csv matrix file for full covariance.
    """
    p = Path(path)
    if not p.exists():
        raise ValueError(f"Dataset file not found: {path!r}.")

    ext = p.suffix.lower()
    if ext == ".json":
        obj = json.loads(_read_text(path))
        if not isinstance(obj, dict):
            raise ValueError("Top-level JSON must be an object.")
        dtype = obj.get("dataset_type", None)
        if dtype is None:
            raise ValueError("JSON dataset must include top-level 'dataset_type'.")
        dtype_s = str(dtype).strip().lower()

        if dtype_s in ("sn", "sndata", "supernova"):
            name = str(obj.get("name", p.stem))
            y_type = obj.get("y_type", None)
            if y_type not in ("mu", "m"):
                raise ValueError("SN JSON requires 'y_type' in {'mu','m'}.")
            z = np.asarray(obj.get("z", None), dtype=float)
            y = np.asarray(obj.get("y_mag", None), dtype=float)
            if z.ndim != 1 or y.ndim != 1 or z.size != y.size:
                raise ValueError("SN JSON requires 1D 'z' and 'y_mag' arrays of the same length.")
            if "cov_mag2" in obj:
                cov = np.asarray(obj["cov_mag2"], dtype=float)
            elif "sigma_mag" in obj:
                sig = np.asarray(obj["sigma_mag"], dtype=float)
                if sig.shape != (z.size,):
                    raise ValueError("SN JSON 'sigma_mag' must have shape (N,).")
                if np.any(sig <= 0) or np.any(~np.isfinite(sig)):
                    raise ValueError("SN JSON 'sigma_mag' must be finite and > 0.")
                cov = np.diag(sig * sig)
            else:
                raise ValueError("SN JSON must provide 'cov_mag2' or 'sigma_mag'.")
            ds = SNData(name=name, y_type=y_type, z=z, y_mag=y, cov_mag2=cov)
            validate_dataset(ds)
            return ds

        if dtype_s in ("bao", "baodata"):
            name = str(obj.get("name", p.stem))
            entries_obj = obj.get("entries", None)
            if not isinstance(entries_obj, list) or len(entries_obj) == 0:
                raise ValueError("BAO JSON requires non-empty list 'entries'.")

            # Build entries first
            entries: list[BAOEntry] = []
            for e in entries_obj:
                if not isinstance(e, dict):
                    raise ValueError("Each BAO entry must be an object.")
                entries.append(
                    BAOEntry(
                        z=float(e["z"]),
                        observable=str(e["observable"]),
                        value=float(e["value"]),
                        sigma=float(e["sigma"]),
                    )
                )

            n = len(entries)

            if "cov" in obj:
                cov = np.asarray(obj["cov"], dtype=float)
                if cov.shape != (n, n):
                    raise ValueError(f"BAO JSON cov must have shape ({n},{n}); got {cov.shape}.")
                # Override sigma to match covariance diagonal (prevents silent inconsistencies)
                diag_sig = np.sqrt(np.diag(cov))
                entries = [
                    BAOEntry(z=en.z, observable=en.observable, value=en.value, sigma=float(diag_sig[i]))
                    for i, en in enumerate(entries)
                ]
            else:
                sig = np.asarray([e.sigma for e in entries], dtype=float)
                cov = np.diag(sig * sig)

            ds = BAOData(name=name, entries=tuple(entries), cov=cov)
            validate_dataset(ds)
            return ds


        if dtype_s in ("h0", "h0prior", "hubble", "hubbleprior"):
            name = str(obj.get("name", p.stem))
            mu = obj.get("H0_mean_km_s_Mpc", None)
            sig = obj.get("H0_sigma_km_s_Mpc", None)
            if mu is None or sig is None:
                raise ValueError("H0Prior JSON requires 'H0_mean_km_s_Mpc' and 'H0_sigma_km_s_Mpc'.")
            ds = H0Prior(name=name, H0_mean_km_s_Mpc=float(mu), H0_sigma_km_s_Mpc=float(sig))
            validate_dataset(ds)
            return ds

        # Compressed CMB constraints
        if dtype_s in ("cmb", "cmbcompressed", "cmbcompresseddata"):
            name = str(obj.get("name", p.stem))
            # labels must be provided and convertible to list of strings
            labels_raw = obj.get("labels", None)
            if labels_raw is None:
                raise ValueError("CMB JSON requires 'labels' list for each element of y_obs.")
            if not isinstance(labels_raw, (list, tuple)):
                raise ValueError("CMB JSON 'labels' must be a list of strings.")
            labels: list[str] = [str(lab).strip() for lab in labels_raw]
            y = np.asarray(obj.get("y_obs", None), dtype=float)
            if y.ndim != 1:
                raise ValueError("CMB JSON 'y_obs' must be a 1D array.")
            n = y.size
            if len(labels) != n:
                raise ValueError(f"CMB JSON: 'labels' length {len(labels)} must match length of 'y_obs'={n}.")
            # Covariance may be provided as 'cov', else via 'sigma'
            if "cov" in obj:
                cov = np.asarray(obj["cov"], dtype=float)
                if cov.shape != (n, n):
                    raise ValueError(f"CMB JSON 'cov' must have shape ({n},{n}); got {cov.shape}.")
            elif "sigma" in obj:
                sigma = np.asarray(obj["sigma"], dtype=float)
                if sigma.shape != (n,):
                    raise ValueError(f"CMB JSON 'sigma' must have shape ({n},);")
                if np.any(sigma <= 0) or np.any(~np.isfinite(sigma)):
                    raise ValueError("CMB JSON 'sigma' must be finite and >0.")
                cov = np.diag(sigma * sigma)
            else:
                raise ValueError("CMB JSON must provide 'cov' or 'sigma'.")
            ds = CMBCompressedData(name=name, y_obs=y, cov=cov, labels=tuple(labels))
            validate_dataset(ds)
            return ds

        raise ValueError(f"Unknown JSON dataset_type={dtype!r}.")

    if ext == ".csv":
        meta, rows = _parse_csv_with_metadata(path)
        if "dataset_type" not in meta:
            raise ValueError("CSV dataset must include metadata line '# dataset_type: ...'.")
        dtype_s = meta["dataset_type"].strip().lower()
        name = meta.get("name", p.stem)

        # CSV is not supported for CMB compressed datasets
        if dtype_s in ("cmb", "cmbcompressed", "cmbcompresseddata"):
            raise ValueError("Compressed CMB datasets must be provided in JSON format, not CSV.")

        cov_path = meta.get("cov_path", "").strip()
        cov = None
        if cov_path:
            cov_path_full = cov_path
            # interpret relative to dataset file directory
            if not os.path.isabs(cov_path_full):
                cov_path_full = str((p.parent / cov_path_full).resolve())
            cov = _load_matrix_file(cov_path_full)

        if dtype_s in ("bao", "baodata"):
            if len(rows) == 0:
                raise ValueError("BAO CSV must have at least one data row.")
            entries: list[BAOEntry] = []
            for r in rows:
                for col in ("z", "observable", "value", "sigma"):
                    if col not in r:
                        raise ValueError(f"BAO CSV requires '{col}' column.")
                entries.append(
                    BAOEntry(
                        z=float(r["z"]),
                        observable=str(r["observable"]).strip(),
                        value=float(r["value"]),
                        sigma=float(r["sigma"]),
                    )
                )

            n = len(entries)

            if cov is None:
                sig = np.asarray([e.sigma for e in entries], dtype=float)
                if np.any(~np.isfinite(sig)) or np.any(sig <= 0):
                    raise ValueError("BAO CSV 'sigma' must be finite and > 0 for all rows.")
                cov = np.diag(sig * sig)
            else:
                cov = np.asarray(cov, dtype=float)
                if cov.shape != (n, n):
                    raise ValueError(f"BAO covariance must be shape ({n},{n}); got {cov.shape}.")
                diag_sig = np.sqrt(np.diag(cov))
                entries = [
                    BAOEntry(z=en.z, observable=en.observable, value=en.value, sigma=float(diag_sig[i]))
                    for i, en in enumerate(entries)
                ]

            ds = BAOData(name=name, entries=tuple(entries), cov=np.asarray(cov, dtype=float))
            validate_dataset(ds)
            return ds

        if dtype_s in ("h0", "h0prior", "hubble", "hubbleprior"):
            if len(rows) == 0:
                raise ValueError("H0Prior CSV must have at least one data row.")
            r0 = rows[0]
            if "H0_mean_km_s_Mpc" in r0 and "H0_sigma_km_s_Mpc" in r0:
                mu = float(r0["H0_mean_km_s_Mpc"])
                sig = float(r0["H0_sigma_km_s_Mpc"])
            elif "mean" in r0 and "sigma" in r0:
                mu = float(r0["mean"])
                sig = float(r0["sigma"])
            else:
                raise ValueError(
                    "H0Prior CSV requires columns ('H0_mean_km_s_Mpc','H0_sigma_km_s_Mpc') or ('mean','sigma')."
                )
            ds = H0Prior(name=name, H0_mean_km_s_Mpc=mu, H0_sigma_km_s_Mpc=sig)
            validate_dataset(ds)
            return ds

        raise ValueError(f"Unknown CSV dataset_type={meta['dataset_type']!r}.")

    raise ValueError(f"Unsupported dataset extension for {path!r} (use .json or .csv).")


def load_datasets(paths: Sequence[str]) -> list[Dataset]:
    """Load multiple datasets from paths.
    
    Raises:
        ValueError: If no dataset paths provided or duplicate dataset names detected.
    """
    if len(paths) == 0:
        raise ValueError(
            "No dataset paths provided. At least one dataset is required for fitting."
        )
    out: list[Dataset] = []
    seen_names: dict[str, str] = {}  # name -> path that first used it
    for p in paths:
        ds = load_dataset(str(p))
        name = getattr(ds, "name", None)
        if name is not None:
            if name in seen_names:
                raise ValueError(
                    f"Duplicate dataset name '{name}' detected. "
                    f"First occurrence: {seen_names[name]}, duplicate: {p}. "
                    "Please use unique names for each dataset."
                )
            seen_names[name] = p
        out.append(ds)
    return out


# ----------------------------
# Toy dataset generators
# ----------------------------

def make_toy_sn(name: str = "toy_sn", n: int = 20, zmax: float = 0.5, y_type: Literal["mu", "m"] = "mu") -> SNData:
    """
    Generate a tiny deterministic toy SN dataset for sanity runs.

    Produces a simple smooth 'mu-like' curve with diagonal covariance.

    Units:
      - z: dimensionless
      - y_mag: mag
      - cov_mag2: mag^2
    """
    if n < 2:
        raise ValueError("n must be >= 2.")
    z = np.linspace(0.01, float(zmax), int(n), dtype=float)
    # A deterministic smooth curve (not physical, just a toy):
    mu = 42.0 + 5.0 * np.log10(1.0 + 10.0 * z)
    if y_type == "mu":
        y = mu
    else:
        # arbitrary offset for apparent magnitude toy
        y = mu - 19.3
    sigma = 0.12 * np.ones_like(z)
    cov = np.diag(sigma * sigma)
    ds = SNData(name=name, y_type=y_type, z=z, y_mag=y, cov_mag2=cov)
    validate_dataset(ds)
    return ds


def make_toy_bao(name: str = "toy_bao") -> BAOData:
    """
    Generate a tiny deterministic toy BAO dataset for sanity runs.

    Units:
      - values: dimensionless ratios (distance / rd)
      - cov: dimensionless^2
    """
    entries = (
        BAOEntry(z=0.35, observable="DV_over_rd", value=8.9, sigma=0.25),
        BAOEntry(z=0.57, observable="DM_over_rd", value=14.0, sigma=0.35),
        BAOEntry(z=0.57, observable="DH_over_rd", value=20.0, sigma=0.50),
    )
    sig = np.asarray([e.sigma for e in entries], dtype=float)
    cov = np.diag(sig * sig)
    ds = BAOData(name=name, entries=entries, cov=cov)
    validate_dataset(ds)
    return ds


def make_toy_h0prior(name: str = "toy_h0", mean: float = 70.0, sigma: float = 1.5) -> H0Prior:
    """
    Generate a tiny deterministic toy H0 prior.

    Units:
      - mean, sigma: km/s/Mpc
    """
    ds = H0Prior(name=name, H0_mean_km_s_Mpc=float(mean), H0_sigma_km_s_Mpc=float(sigma))
    validate_dataset(ds)
    return ds


__all__ = [
    "SNData",
    "BAOEntry",
    "BAOData",
    "H0Prior",
    "CMBCompressedData",
    "Dataset",
    "load_dataset",
    "load_datasets",
    "validate_dataset",
    "make_toy_sn",
    "make_toy_bao",
    "make_toy_h0prior",
]
