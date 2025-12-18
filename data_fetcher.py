"""
Data Fetcher Module for Cosmological Datasets

This module provides functionality to:
1. Fetch public cosmological datasets from scientific repositories
2. Parse raw data into the JSON format expected by the fitting toolkit
3. Interactively guide users through dataset configuration when auto-parsing isn't possible
4. Provide built-in knowledge of well-known cosmological measurements

Supported data sources:
- Pantheon+ Type Ia Supernovae (GitHub: PantheonPlusSH0ES/DataRelease)
- DES Y5 Type Ia Supernovae
- SDSS/BOSS/eBOSS BAO measurements
- DESI DR1 BAO measurements
- Various H0 measurements (SH0ES, TRGB, etc.)
- Planck 2018 compressed CMB constraints
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
import urllib.error
from pathlib import Path
from typing import Any, Literal
from dataclasses import dataclass

import numpy as np

# Cache directory for downloaded files
CACHE_DIR = Path.home() / ".cosmo_fit_kit_cache"


# ============================================================================
# Built-in Dataset Catalog
# ============================================================================

@dataclass
class DatasetInfo:
    """Information about a known dataset."""
    name: str
    description: str
    dataset_type: Literal["sn", "bao", "h0prior", "cmb"]
    source_url: str | None
    reference: str
    data: dict[str, Any] | None  # Pre-defined data for simple datasets


# Well-known H0 measurements
H0_MEASUREMENTS: dict[str, DatasetInfo] = {
    "shoes_2022": DatasetInfo(
        name="shoes_2022",
        description="SH0ES 2022 Cepheid distance ladder measurement",
        dataset_type="h0prior",
        source_url=None,
        reference="Riess et al. 2022, ApJ, 934, L7 (arXiv:2112.04510)",
        data={
            "dataset_type": "h0prior",
            "name": "shoes_2022",
            "H0_mean_km_s_Mpc": 73.04,
            "H0_sigma_km_s_Mpc": 1.04
        }
    ),
    "shoes_2019": DatasetInfo(
        name="shoes_2019",
        description="SH0ES 2019 Cepheid distance ladder measurement",
        dataset_type="h0prior",
        source_url=None,
        reference="Riess et al. 2019, ApJ, 876, 85",
        data={
            "dataset_type": "h0prior",
            "name": "shoes_2019",
            "H0_mean_km_s_Mpc": 74.03,
            "H0_sigma_km_s_Mpc": 1.42
        }
    ),
    "freedman_2020_trgb": DatasetInfo(
        name="freedman_2020_trgb",
        description="Carnegie-Chicago Hubble Program TRGB measurement",
        dataset_type="h0prior",
        source_url=None,
        reference="Freedman et al. 2020, ApJ, 891, 57",
        data={
            "dataset_type": "h0prior",
            "name": "freedman_2020_trgb",
            "H0_mean_km_s_Mpc": 69.8,
            "H0_sigma_km_s_Mpc": 1.9
        }
    ),
    "freedman_2024_trgb": DatasetInfo(
        name="freedman_2024_trgb",
        description="Freedman 2024 TRGB+JAGB measurement",
        dataset_type="h0prior",
        source_url=None,
        reference="Freedman et al. 2024, arXiv:2408.06153",
        data={
            "dataset_type": "h0prior",
            "name": "freedman_2024_trgb",
            "H0_mean_km_s_Mpc": 69.85,
            "H0_sigma_km_s_Mpc": 1.75
        }
    ),
    "planck_2018": DatasetInfo(
        name="planck_2018_h0",
        description="Planck 2018 CMB-inferred H0 (assuming flat ΛCDM)",
        dataset_type="h0prior",
        source_url=None,
        reference="Planck Collaboration 2020, A&A, 641, A6",
        data={
            "dataset_type": "h0prior",
            "name": "planck_2018_h0",
            "H0_mean_km_s_Mpc": 67.4,
            "H0_sigma_km_s_Mpc": 0.5
        }
    ),
    "h0licow_2020": DatasetInfo(
        name="h0licow_2020",
        description="H0LiCOW strong lensing time delay measurement",
        dataset_type="h0prior",
        source_url=None,
        reference="Wong et al. 2020, MNRAS, 498, 1420",
        data={
            "dataset_type": "h0prior",
            "name": "h0licow_2020",
            "H0_mean_km_s_Mpc": 73.3,
            "H0_sigma_km_s_Mpc": 1.8
        }
    ),
    "megamaser_2020": DatasetInfo(
        name="megamaser_2020",
        description="Megamaser Cosmology Project measurement",
        dataset_type="h0prior",
        source_url=None,
        reference="Pesce et al. 2020, ApJ, 891, L1",
        data={
            "dataset_type": "h0prior",
            "name": "megamaser_2020",
            "H0_mean_km_s_Mpc": 73.9,
            "H0_sigma_km_s_Mpc": 3.0
        }
    ),
    "tdcosmo_2020": DatasetInfo(
        name="tdcosmo_2020",
        description="TDCOSMO strong lensing measurement",
        dataset_type="h0prior",
        source_url=None,
        reference="Birrer et al. 2020, A&A, 643, A165",
        data={
            "dataset_type": "h0prior",
            "name": "tdcosmo_2020",
            "H0_mean_km_s_Mpc": 74.5,
            "H0_sigma_km_s_Mpc": 5.6
        }
    ),
}


# Compressed CMB constraints (shift parameter R, acoustic scale l_A, physical densities)
CMB_COMPRESSED: dict[str, DatasetInfo] = {
    "planck_2018_compressed": DatasetInfo(
        name="planck_2018_compressed",
        description="Planck 2018 compressed CMB constraints (R, l_A, Omega_b_h2)",
        dataset_type="cmb",
        source_url=None,
        reference="Planck Collaboration 2020, A&A, 641, A6; Chen et al. 2019",
        data={
            "dataset_type": "cmb",
            "name": "planck_2018_compressed",
            "labels": ["R", "l_A", "Omega_b_h2"],
            "y_obs": [1.7502, 301.471, 0.02237],
            # Covariance from Planck 2018
            "cov": [
                [2.116e-05, -1.242e-03, -6.21e-08],
                [-1.242e-03, 8.1e-02, 3.645e-06],
                [-6.21e-08, 3.645e-06, 2.25e-08]
            ]
        }
    ),
    "planck_2018_R_lA": DatasetInfo(
        name="planck_2018_R_lA",
        description="Planck 2018 compressed CMB (R and l_A only)",
        dataset_type="cmb",
        source_url=None,
        reference="Planck Collaboration 2020, A&A, 641, A6",
        data={
            "dataset_type": "cmb",
            "name": "planck_2018_R_lA",
            "labels": ["R", "l_A"],
            "y_obs": [1.7502, 301.471],
            "sigma": [0.0046, 0.09]
        }
    ),
}


# BAO measurements from various surveys
BAO_MEASUREMENTS: dict[str, DatasetInfo] = {
    # Low-z surveys
    "6dfgs_2011": DatasetInfo(
        name="6dfgs_2011",
        description="6dF Galaxy Survey BAO at z=0.106",
        dataset_type="bao",
        source_url=None,
        reference="Beutler et al. 2011, MNRAS, 416, 3017",
        data={
            "dataset_type": "bao",
            "name": "6dfgs_2011",
            "entries": [
                {"z": 0.106, "observable": "DV_over_rd", "value": 2.976, "sigma": 0.133}
            ]
        }
    ),
    "sdss_dr7_mgs": DatasetInfo(
        name="sdss_dr7_mgs",
        description="SDSS DR7 Main Galaxy Sample BAO at z=0.15",
        dataset_type="bao",
        source_url=None,
        reference="Ross et al. 2015, MNRAS, 449, 835",
        data={
            "dataset_type": "bao",
            "name": "sdss_dr7_mgs",
            "entries": [
                {"z": 0.15, "observable": "DV_over_rd", "value": 4.466, "sigma": 0.168}
            ]
        }
    ),
    
    # BOSS DR12
    "boss_dr12_lowz": DatasetInfo(
        name="boss_dr12_lowz",
        description="BOSS DR12 LOWZ galaxy sample BAO at z=0.32",
        dataset_type="bao",
        source_url=None,
        reference="Alam et al. 2017, MNRAS, 470, 2617",
        data={
            "dataset_type": "bao",
            "name": "boss_dr12_lowz",
            "entries": [
                {"z": 0.32, "observable": "DM_over_rd", "value": 6.5986, "sigma": 0.1337},
                {"z": 0.32, "observable": "DH_over_rd", "value": 24.9768, "sigma": 1.1882}
            ],
            "cov": [
                [0.01788, -0.09288],
                [-0.09288, 1.4118]
            ]
        }
    ),
    "boss_dr12_cmass": DatasetInfo(
        name="boss_dr12_cmass",
        description="BOSS DR12 CMASS galaxy sample BAO at z=0.57",
        dataset_type="bao",
        source_url=None,
        reference="Alam et al. 2017, MNRAS, 470, 2617",
        data={
            "dataset_type": "bao",
            "name": "boss_dr12_cmass",
            "entries": [
                {"z": 0.57, "observable": "DM_over_rd", "value": 14.9448, "sigma": 0.2106},
                {"z": 0.57, "observable": "DH_over_rd", "value": 20.7667, "sigma": 0.4933}
            ],
            "cov": [
                [0.04435, -0.05765],
                [-0.05765, 0.2433]
            ]
        }
    ),
    
    # eBOSS DR16
    "eboss_dr16_lrg": DatasetInfo(
        name="eboss_dr16_lrg",
        description="eBOSS DR16 LRG BAO at z=0.698",
        dataset_type="bao",
        source_url=None,
        reference="Bautista et al. 2021, MNRAS, 500, 736",
        data={
            "dataset_type": "bao",
            "name": "eboss_dr16_lrg",
            "entries": [
                {"z": 0.698, "observable": "DM_over_rd", "value": 17.65, "sigma": 0.30},
                {"z": 0.698, "observable": "DH_over_rd", "value": 19.77, "sigma": 0.47}
            ],
            "cov": [
                [0.09, -0.0396],
                [-0.0396, 0.2209]
            ]
        }
    ),
    "eboss_dr16_elg": DatasetInfo(
        name="eboss_dr16_elg",
        description="eBOSS DR16 ELG BAO at z=0.845",
        dataset_type="bao",
        source_url=None,
        reference="de Mattia et al. 2021, MNRAS, 501, 5616",
        data={
            "dataset_type": "bao",
            "name": "eboss_dr16_elg",
            "entries": [
                {"z": 0.845, "observable": "DV_over_rd", "value": 18.33, "sigma": 0.62}
            ]
        }
    ),
    "eboss_dr16_qso": DatasetInfo(
        name="eboss_dr16_qso",
        description="eBOSS DR16 QSO BAO at z=1.48",
        dataset_type="bao",
        source_url=None,
        reference="Neveux et al. 2020, MNRAS, 499, 210",
        data={
            "dataset_type": "bao",
            "name": "eboss_dr16_qso",
            "entries": [
                {"z": 1.48, "observable": "DM_over_rd", "value": 30.21, "sigma": 0.79},
                {"z": 1.48, "observable": "DH_over_rd", "value": 13.23, "sigma": 0.47}
            ],
            "cov": [
                [0.6241, 0.1302],
                [0.1302, 0.2209]
            ]
        }
    ),
    "eboss_dr16_lya": DatasetInfo(
        name="eboss_dr16_lya",
        description="eBOSS DR16 Lyman-alpha BAO at z=2.33",
        dataset_type="bao",
        source_url=None,
        reference="du Mas des Bourboux et al. 2020, ApJ, 901, 153",
        data={
            "dataset_type": "bao",
            "name": "eboss_dr16_lya",
            "entries": [
                {"z": 2.33, "observable": "DM_over_rd", "value": 37.6, "sigma": 1.9},
                {"z": 2.33, "observable": "DH_over_rd", "value": 8.93, "sigma": 0.28}
            ],
            "cov": [
                [3.61, -0.228],
                [-0.228, 0.0784]
            ]
        }
    ),
    
    # DESI DR1 (2024) - Complete set
    "desi_dr1_bgs": DatasetInfo(
        name="desi_dr1_bgs",
        description="DESI DR1 BGS BAO at z=0.295",
        dataset_type="bao",
        source_url=None,
        reference="DESI Collaboration 2024, arXiv:2404.03002",
        data={
            "dataset_type": "bao",
            "name": "desi_dr1_bgs",
            "entries": [
                {"z": 0.295, "observable": "DV_over_rd", "value": 7.93, "sigma": 0.15}
            ]
        }
    ),
    "desi_dr1_lrg1": DatasetInfo(
        name="desi_dr1_lrg1",
        description="DESI DR1 LRG bin 1 BAO at z=0.510",
        dataset_type="bao",
        source_url=None,
        reference="DESI Collaboration 2024, arXiv:2404.03002",
        data={
            "dataset_type": "bao",
            "name": "desi_dr1_lrg1",
            "entries": [
                {"z": 0.510, "observable": "DM_over_rd", "value": 13.62, "sigma": 0.25},
                {"z": 0.510, "observable": "DH_over_rd", "value": 20.98, "sigma": 0.61}
            ],
            "cov": [
                [0.0625, -0.0549],
                [-0.0549, 0.3721]
            ]
        }
    ),
    "desi_dr1_lrg2": DatasetInfo(
        name="desi_dr1_lrg2",
        description="DESI DR1 LRG bin 2 BAO at z=0.706",
        dataset_type="bao",
        source_url=None,
        reference="DESI Collaboration 2024, arXiv:2404.03002",
        data={
            "dataset_type": "bao",
            "name": "desi_dr1_lrg2",
            "entries": [
                {"z": 0.706, "observable": "DM_over_rd", "value": 16.85, "sigma": 0.32},
                {"z": 0.706, "observable": "DH_over_rd", "value": 20.08, "sigma": 0.60}
            ],
            "cov": [
                [0.1024, -0.0768],
                [-0.0768, 0.3600]
            ]
        }
    ),
    "desi_dr1_lrg_elg": DatasetInfo(
        name="desi_dr1_lrg_elg",
        description="DESI DR1 LRG+ELG combined BAO at z=0.930",
        dataset_type="bao",
        source_url=None,
        reference="DESI Collaboration 2024, arXiv:2404.03002",
        data={
            "dataset_type": "bao",
            "name": "desi_dr1_lrg_elg",
            "entries": [
                {"z": 0.930, "observable": "DM_over_rd", "value": 21.71, "sigma": 0.28},
                {"z": 0.930, "observable": "DH_over_rd", "value": 17.88, "sigma": 0.35}
            ],
            "cov": [
                [0.0784, -0.0245],
                [-0.0245, 0.1225]
            ]
        }
    ),
    "desi_dr1_elg": DatasetInfo(
        name="desi_dr1_elg",
        description="DESI DR1 ELG BAO at z=1.317",
        dataset_type="bao",
        source_url=None,
        reference="DESI Collaboration 2024, arXiv:2404.03002",
        data={
            "dataset_type": "bao",
            "name": "desi_dr1_elg",
            "entries": [
                {"z": 1.317, "observable": "DM_over_rd", "value": 27.79, "sigma": 0.69},
                {"z": 1.317, "observable": "DH_over_rd", "value": 13.82, "sigma": 0.42}
            ],
            "cov": [
                [0.4761, -0.0783],
                [-0.0783, 0.1764]
            ]
        }
    ),
    "desi_dr1_qso": DatasetInfo(
        name="desi_dr1_qso",
        description="DESI DR1 QSO BAO at z=1.491",
        dataset_type="bao",
        source_url=None,
        reference="DESI Collaboration 2024, arXiv:2404.03002",
        data={
            "dataset_type": "bao",
            "name": "desi_dr1_qso",
            "entries": [
                {"z": 1.491, "observable": "DM_over_rd", "value": 30.69, "sigma": 0.80},
                {"z": 1.491, "observable": "DH_over_rd", "value": 13.26, "sigma": 0.55}
            ],
            "cov": [
                [0.64, 0.132],
                [0.132, 0.3025]
            ]
        }
    ),
    "desi_dr1_lya": DatasetInfo(
        name="desi_dr1_lya",
        description="DESI DR1 Lyman-alpha BAO at z=2.33",
        dataset_type="bao",
        source_url=None,
        reference="DESI Collaboration 2024, arXiv:2404.03002",
        data={
            "dataset_type": "bao",
            "name": "desi_dr1_lya",
            "entries": [
                {"z": 2.33, "observable": "DM_over_rd", "value": 39.71, "sigma": 0.94},
                {"z": 2.33, "observable": "DH_over_rd", "value": 8.52, "sigma": 0.17}
            ],
            "cov": [
                [0.8836, -0.0639],
                [-0.0639, 0.0289]
            ]
        }
    ),
    
    # WiggleZ
    "wigglez_2014": DatasetInfo(
        name="wigglez_2014",
        description="WiggleZ BAO measurements at z=0.44, 0.60, 0.73",
        dataset_type="bao",
        source_url=None,
        reference="Kazin et al. 2014, MNRAS, 441, 3524",
        data={
            "dataset_type": "bao",
            "name": "wigglez_2014",
            "entries": [
                {"z": 0.44, "observable": "DV_over_rd", "value": 11.55, "sigma": 0.57},
                {"z": 0.60, "observable": "DV_over_rd", "value": 14.94, "sigma": 0.52},
                {"z": 0.73, "observable": "DV_over_rd", "value": 17.42, "sigma": 0.59}
            ],
            # Correlation matrix from paper
            "cov": [
                [0.3249, 0.1296, 0.0759],
                [0.1296, 0.2704, 0.1378],
                [0.0759, 0.1378, 0.3481]
            ]
        }
    ),
}


# Supernova dataset sources
SN_SOURCES: dict[str, DatasetInfo] = {
    "pantheon_plus": DatasetInfo(
        name="pantheon_plus",
        description="Pantheon+ Type Ia Supernovae (1701 SNe)",
        dataset_type="sn",
        source_url="https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat",
        reference="Scolnic et al. 2022, ApJ, 938, 113; Brout et al. 2022",
        data=None  # Needs to be fetched
    ),
    "pantheon_plus_cov": DatasetInfo(
        name="pantheon_plus_cov",
        description="Pantheon+ covariance matrix (stat+sys)",
        dataset_type="sn",
        source_url="https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES_STAT%2BSYS.cov",
        reference="Brout et al. 2022, ApJ, 938, 110",
        data=None
    ),
}


# ============================================================================
# Download and Cache Functions
# ============================================================================

def ensure_cache_dir() -> Path:
    """Ensure the cache directory exists."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR


def download_file(url: str, filename: str | None = None, force: bool = False) -> Path:
    """
    Download a file from a URL and cache it locally.
    
    Args:
        url: URL to download from
        filename: Optional filename override
        force: Force re-download even if cached
        
    Returns:
        Path to the cached file
    """
    cache_dir = ensure_cache_dir()
    
    if filename is None:
        # Extract filename from URL
        filename = url.split("/")[-1].replace("%2B", "+").replace("%20", " ")
    
    cached_path = cache_dir / filename
    
    if cached_path.exists() and not force:
        print(f"Using cached file: {cached_path}")
        return cached_path
    
    print(f"Downloading: {url}")
    try:
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'CosmoFitKit/1.0'}
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()
        
        cached_path.write_bytes(data)
        print(f"Saved to: {cached_path}")
        return cached_path
        
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to download {url}: {e}")


def clear_cache() -> None:
    """Clear all cached files."""
    if CACHE_DIR.exists():
        import shutil
        shutil.rmtree(CACHE_DIR)
        print(f"Cleared cache: {CACHE_DIR}")


# ============================================================================
# Parsing Functions
# ============================================================================

def parse_pantheon_plus_dat(dat_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse Pantheon+SH0ES.dat file.
    
    Returns:
        Tuple of (z_hd, m_b_corr, m_b_corr_err_diag)
    """
    z_list = []
    mb_list = []
    mberr_list = []
    
    with open(dat_path, 'r') as f:
        header = None
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split()
            
            if header is None:
                # First non-comment line is the header
                header = {name: i for i, name in enumerate(parts)}
                continue
            
            # Data line
            try:
                z_hd = float(parts[header['zHD']])
                m_b_corr = float(parts[header['m_b_corr']])
                m_b_corr_err = float(parts[header['m_b_corr_err_DIAG']])
                
                z_list.append(z_hd)
                mb_list.append(m_b_corr)
                mberr_list.append(m_b_corr_err)
            except (KeyError, ValueError, IndexError):
                continue
    
    return np.array(z_list), np.array(mb_list), np.array(mberr_list)


def parse_pantheon_plus_cov(cov_path: Path, n_sne: int) -> np.ndarray:
    """
    Parse Pantheon+ covariance matrix file.
    
    The format is: first line is N (dimension), then N*N values.
    """
    with open(cov_path, 'r') as f:
        lines = f.readlines()
    
    # First line should be the dimension
    n = int(lines[0].strip())
    if n != n_sne:
        raise ValueError(f"Covariance dimension {n} doesn't match data size {n_sne}")
    
    # Read all values
    values = []
    for line in lines[1:]:
        for val in line.strip().split():
            values.append(float(val))
    
    if len(values) != n * n:
        raise ValueError(f"Expected {n*n} covariance values, got {len(values)}")
    
    cov = np.array(values).reshape(n, n)
    return cov


# ============================================================================
# Dataset Building Functions
# ============================================================================

def build_sn_dataset_json(
    name: str,
    z: np.ndarray,
    y_mag: np.ndarray,
    cov_mag2: np.ndarray | None = None,
    sigma_mag: np.ndarray | None = None,
    y_type: Literal["mu", "m"] = "m",
) -> dict[str, Any]:
    """Build a supernova dataset JSON structure."""
    result: dict[str, Any] = {
        "dataset_type": "sn",
        "name": name,
        "y_type": y_type,
        "z": z.tolist(),
        "y_mag": y_mag.tolist(),
    }
    
    if cov_mag2 is not None:
        result["cov_mag2"] = cov_mag2.tolist()
    elif sigma_mag is not None:
        result["sigma_mag"] = sigma_mag.tolist()
    else:
        raise ValueError("Either cov_mag2 or sigma_mag must be provided")
    
    return result


def build_bao_dataset_json(
    name: str,
    entries: list[dict[str, Any]],
    cov: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build a BAO dataset JSON structure."""
    result: dict[str, Any] = {
        "dataset_type": "bao",
        "name": name,
        "entries": entries,
    }
    
    if cov is not None:
        result["cov"] = cov.tolist()
    
    return result


# ============================================================================
# High-Level Fetching Functions
# ============================================================================

def fetch_pantheon_plus(
    output_path: str | Path | None = None,
    include_covariance: bool = True,
    max_sne: int | None = None,
    z_min: float = 0.0,
    z_max: float = 10.0,
    force_download: bool = False,
) -> dict[str, Any]:
    """
    Fetch and parse the Pantheon+ supernova dataset.
    
    Args:
        output_path: If provided, save JSON to this path
        include_covariance: If True, download and include full covariance matrix
        max_sne: Limit to first N supernovae (for testing)
        z_min: Minimum redshift cut
        z_max: Maximum redshift cut
        force_download: Force re-download even if cached
        
    Returns:
        Dataset JSON structure
    """
    # Download data file
    dat_url = SN_SOURCES["pantheon_plus"].source_url
    assert dat_url is not None
    dat_path = download_file(dat_url, "Pantheon+SH0ES.dat", force=force_download)
    
    # Parse data - get all data first to maintain index alignment with covariance
    z_all, mb_all, mberr_all = parse_pantheon_plus_dat(dat_path)
    n_total = len(z_all)
    
    # Create mask for redshift cuts on the FULL original data
    mask = (z_all >= z_min) & (z_all <= z_max)
    
    # Apply max_sne limit to the mask (not to already-filtered data)
    if max_sne is not None:
        # Find indices where mask is True, then keep only first max_sne
        true_indices = np.where(mask)[0]
        if len(true_indices) > max_sne:
            # Set mask to False for indices beyond max_sne
            mask[true_indices[max_sne:]] = False
    
    # Now apply the mask
    z = z_all[mask]
    mb = mb_all[mask]
    mberr = mberr_all[mask]
    
    n_sne = len(z)
    print(f"Loaded {n_sne} supernovae")
    
    cov = None
    if include_covariance:
        cov_url = SN_SOURCES["pantheon_plus_cov"].source_url
        assert cov_url is not None
        try:
            cov_path = download_file(cov_url, "Pantheon+SH0ES_STAT+SYS.cov", force=force_download)
            full_cov = parse_pantheon_plus_cov(cov_path, n_total)  # Full Pantheon+ has 1701
            
            # Extract submatrix for our selection using the mask on original data
            mask_indices = np.where(mask)[0]
            cov = full_cov[np.ix_(mask_indices, mask_indices)]
            print(f"Loaded {cov.shape[0]}x{cov.shape[1]} covariance matrix")
        except Exception as e:
            print(f"Warning: Could not load covariance matrix: {e}")
            print("Using diagonal uncertainties only")
            cov = None
    
    # Build JSON
    if cov is not None:
        dataset = build_sn_dataset_json("pantheon_plus", z, mb, cov_mag2=cov, y_type="m")
    else:
        dataset = build_sn_dataset_json("pantheon_plus", z, mb, sigma_mag=mberr, y_type="m")
    
    # Add metadata
    dataset["_metadata"] = {
        "reference": SN_SOURCES["pantheon_plus"].reference,
        "n_sne": n_sne,
        "z_range": [float(z.min()), float(z.max())],
        "has_full_covariance": cov is not None,
    }
    
    if output_path is not None:
        output_path = Path(output_path)
        output_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
        print(f"Saved to: {output_path}")
    
    return dataset


def get_builtin_dataset(dataset_id: str) -> dict[str, Any]:
    """
    Get a built-in dataset by its ID.
    
    Args:
        dataset_id: Dataset identifier (e.g., "shoes_2022", "boss_dr12_cmass")
        
    Returns:
        Dataset JSON structure
    """
    # Check all catalogs
    all_datasets: dict[str, DatasetInfo] = {}
    all_datasets.update(H0_MEASUREMENTS)
    all_datasets.update(CMB_COMPRESSED)
    all_datasets.update(BAO_MEASUREMENTS)
    
    if dataset_id not in all_datasets:
        available = sorted(all_datasets.keys())
        raise ValueError(
            f"Unknown dataset: {dataset_id!r}. "
            f"Available built-in datasets: {available}"
        )
    
    info = all_datasets[dataset_id]
    if info.data is None:
        raise ValueError(f"Dataset {dataset_id!r} requires fetching; use a specific fetch function.")
    
    # Deep copy to avoid modifying the original
    data = json.loads(json.dumps(info.data))
    data["_metadata"] = {
        "reference": info.reference,
        "description": info.description,
    }
    
    return data


def get_dataset_info(dataset_id: str) -> DatasetInfo | None:
    """Get DatasetInfo for a given dataset ID."""
    all_datasets: dict[str, DatasetInfo] = {}
    all_datasets.update(H0_MEASUREMENTS)
    all_datasets.update(CMB_COMPRESSED)
    all_datasets.update(BAO_MEASUREMENTS)
    all_datasets.update(SN_SOURCES)
    return all_datasets.get(dataset_id)


def list_available_datasets() -> dict[str, list[str]]:
    """List all available built-in datasets by category."""
    return {
        "h0_priors": sorted(H0_MEASUREMENTS.keys()),
        "cmb_compressed": sorted(CMB_COMPRESSED.keys()),
        "bao": sorted(BAO_MEASUREMENTS.keys()),
        "sn_fetchable": sorted(SN_SOURCES.keys()),
    }


def get_datasets_by_category() -> dict[str, dict[str, DatasetInfo]]:
    """Get all datasets organized by category with full info."""
    return {
        "H0 Priors": H0_MEASUREMENTS,
        "CMB Compressed": CMB_COMPRESSED,
        "BAO Measurements": BAO_MEASUREMENTS,
        "Supernovae (Fetchable)": SN_SOURCES,
    }


def save_dataset(dataset: dict[str, Any], output_path: str | Path) -> None:
    """Save a dataset to a JSON file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"Saved dataset to: {output_path}")


# ============================================================================
# GUI-compatible fetch function (no print statements, returns status)
# ============================================================================

def fetch_dataset_for_gui(
    dataset_id: str,
    output_path: Path,
    force_download: bool = False,
    **kwargs: Any
) -> tuple[bool, str, dict[str, Any] | None]:
    """
    Fetch a dataset in a GUI-friendly way.
    
    Args:
        dataset_id: Dataset identifier
        output_path: Where to save the JSON
        force_download: Force re-download for fetchable datasets
        **kwargs: Additional arguments for fetch functions (e.g., max_sne, z_min, z_max)
        
    Returns:
        Tuple of (success, message, dataset_dict)
    """
    try:
        if dataset_id == "pantheon_plus":
            # Suppress print statements for GUI
            import io
            import contextlib
            
            f = io.StringIO()
            with contextlib.redirect_stdout(f):
                dataset = fetch_pantheon_plus(
                    output_path=None,  # We'll save manually
                    include_covariance=kwargs.get("include_covariance", False),
                    max_sne=kwargs.get("max_sne"),
                    z_min=kwargs.get("z_min", 0.01),
                    z_max=kwargs.get("z_max", 2.5),
                    force_download=force_download,
                )
            
            # Save
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
            
            n_sne = dataset.get("_metadata", {}).get("n_sne", len(dataset.get("z", [])))
            return True, f"Fetched Pantheon+ ({n_sne} SNe) → {output_path.name}", dataset
            
        else:
            # Built-in dataset
            dataset = get_builtin_dataset(dataset_id)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
            
            info = get_dataset_info(dataset_id)
            desc = info.description if info else dataset_id
            return True, f"Saved {desc} → {output_path.name}", dataset
            
    except Exception as e:
        return False, f"Error: {e}", None


# ============================================================================
# Interactive Dataset Builder
# ============================================================================

def _input_float(prompt: str, default: float | None = None) -> float:
    """Get a float input from the user."""
    if default is not None:
        prompt = f"{prompt} [{default}]: "
    else:
        prompt = f"{prompt}: "
    
    while True:
        val = input(prompt).strip()
        if not val and default is not None:
            return default
        try:
            return float(val)
        except ValueError:
            print("Invalid number. Please try again.")


def _input_int(prompt: str, default: int | None = None) -> int:
    """Get an integer input from the user."""
    if default is not None:
        prompt = f"{prompt} [{default}]: "
    else:
        prompt = f"{prompt}: "
    
    while True:
        val = input(prompt).strip()
        if not val and default is not None:
            return default
        try:
            return int(val)
        except ValueError:
            print("Invalid integer. Please try again.")


def _input_choice(prompt: str, choices: list[str], default: str | None = None) -> str:
    """Get a choice from a list."""
    choices_str = "/".join(choices)
    if default is not None:
        prompt = f"{prompt} ({choices_str}) [{default}]: "
    else:
        prompt = f"{prompt} ({choices_str}): "
    
    while True:
        val = input(prompt).strip().lower()
        if not val and default is not None:
            return default
        if val in [c.lower() for c in choices]:
            return val
        print(f"Invalid choice. Please choose from: {choices_str}")


def interactive_build_h0_prior() -> dict[str, Any]:
    """Interactively build an H0 prior dataset."""
    print("\n=== Building H0 Prior Dataset ===\n")
    
    name = input("Dataset name: ").strip() or "custom_h0"
    mean = _input_float("H0 mean (km/s/Mpc)")
    sigma = _input_float("H0 sigma (km/s/Mpc)")
    
    dataset = {
        "dataset_type": "h0prior",
        "name": name,
        "H0_mean_km_s_Mpc": mean,
        "H0_sigma_km_s_Mpc": sigma,
    }
    
    ref = input("Reference (optional): ").strip()
    if ref:
        dataset["_metadata"] = {"reference": ref}
    
    return dataset


def interactive_build_bao() -> dict[str, Any]:
    """Interactively build a BAO dataset."""
    print("\n=== Building BAO Dataset ===\n")
    print("Supported observables: DM_over_rd, DH_over_rd, DV_over_rd, DA_over_rd")
    print()
    
    name = input("Dataset name: ").strip() or "custom_bao"
    
    entries = []
    while True:
        print(f"\nEntry {len(entries) + 1}:")
        z = _input_float("  Effective redshift z")
        observable = _input_choice(
            "  Observable",
            ["DM_over_rd", "DH_over_rd", "DV_over_rd", "DA_over_rd"],
            "DV_over_rd"
        )
        value = _input_float("  Measured value")
        sigma = _input_float("  Uncertainty (sigma)")
        
        entries.append({
            "z": z,
            "observable": observable,
            "value": value,
            "sigma": sigma
        })
        
        more = _input_choice("Add another entry?", ["y", "n"], "n")
        if more == "n":
            break
    
    dataset: dict[str, Any] = {
        "dataset_type": "bao",
        "name": name,
        "entries": entries,
    }
    
    if len(entries) > 1:
        has_cov = _input_choice("Do you have a covariance matrix?", ["y", "n"], "n")
        if has_cov == "y":
            print("\nEnter covariance matrix (space-separated values, row by row):")
            n = len(entries)
            cov = []
            for i in range(n):
                row_str = input(f"  Row {i + 1}: ").strip()
                row = [float(x) for x in row_str.split()]
                if len(row) != n:
                    print(f"Warning: Expected {n} values, got {len(row)}. Using diagonal.")
                    break
                cov.append(row)
            else:
                dataset["cov"] = cov
    
    ref = input("Reference (optional): ").strip()
    if ref:
        dataset["_metadata"] = {"reference": ref}
    
    return dataset


def interactive_build_sn() -> dict[str, Any]:
    """Interactively build a supernova dataset."""
    print("\n=== Building SN Dataset ===\n")
    print("For large datasets, consider using fetch_pantheon_plus() instead.")
    print()
    
    name = input("Dataset name: ").strip() or "custom_sn"
    y_type = _input_choice("Data type", ["mu", "m"], "mu")
    
    print("\nHow would you like to enter the data?")
    print("  1. Manually (for small datasets)")
    print("  2. From a CSV/text file")
    method = _input_choice("Method", ["1", "2"], "1")
    
    if method == "1":
        z_list = []
        y_list = []
        sigma_list = []
        
        print("\nEnter data (z, y, sigma). Press Enter with no input to finish.")
        while True:
            line = input(f"  SN {len(z_list) + 1} (z y sigma): ").strip()
            if not line:
                break
            try:
                parts = line.split()
                z_list.append(float(parts[0]))
                y_list.append(float(parts[1]))
                sigma_list.append(float(parts[2]))
            except (ValueError, IndexError):
                print("Invalid format. Use: z y sigma")
        
        z = np.array(z_list)
        y = np.array(y_list)
        sigma = np.array(sigma_list)
    else:
        filepath = input("Path to data file: ").strip()
        print("Expected format: CSV or space-separated with columns: z, y_mag, sigma_mag")
        
        # Simple CSV/whitespace parser
        z_list = []
        y_list = []
        sigma_list = []
        
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # Try comma first, then whitespace
                if ',' in line:
                    parts = line.split(',')
                else:
                    parts = line.split()
                
                try:
                    z_list.append(float(parts[0]))
                    y_list.append(float(parts[1]))
                    sigma_list.append(float(parts[2]))
                except (ValueError, IndexError):
                    continue
        
        z = np.array(z_list)
        y = np.array(y_list)
        sigma = np.array(sigma_list)
        
        print(f"Loaded {len(z)} data points")
    
    dataset = build_sn_dataset_json(name, z, y, sigma_mag=sigma, y_type=y_type)
    
    ref = input("Reference (optional): ").strip()
    if ref:
        dataset["_metadata"] = {"reference": ref}
    
    return dataset


def interactive_builder() -> dict[str, Any] | None:
    """
    Main interactive dataset builder interface.
    
    Returns:
        The built dataset, or None if cancelled
    """
    print("\n" + "=" * 60)
    print("  COSMO FIT KIT - Interactive Dataset Builder")
    print("=" * 60)
    print()
    print("What would you like to do?")
    print()
    print("  1. List available built-in datasets")
    print("  2. Load a built-in dataset")
    print("  3. Fetch Pantheon+ supernova data")
    print("  4. Build a custom H0 prior")
    print("  5. Build a custom BAO dataset")
    print("  6. Build a custom SN dataset")
    print("  7. Exit")
    print()
    
    choice = _input_choice("Choice", ["1", "2", "3", "4", "5", "6", "7"], "1")
    
    if choice == "1":
        datasets = list_available_datasets()
        print("\n=== Available Built-in Datasets ===\n")
        
        print("H0 Priors:")
        for d in datasets["h0_priors"]:
            info = H0_MEASUREMENTS[d]
            print(f"  - {d}: {info.description}")
        
        print("\nCMB Compressed:")
        for d in datasets["cmb_compressed"]:
            info = CMB_COMPRESSED[d]
            print(f"  - {d}: {info.description}")
        
        print("\nBAO Measurements:")
        for d in datasets["bao"]:
            info = BAO_MEASUREMENTS[d]
            print(f"  - {d}: {info.description}")
        
        print("\nFetchable SN Datasets:")
        for d in datasets["sn_fetchable"]:
            info = SN_SOURCES[d]
            print(f"  - {d}: {info.description}")
        
        print()
        return interactive_builder()  # Return to main menu
    
    elif choice == "2":
        print("\nEnter dataset ID (e.g., 'shoes_2022', 'boss_dr12_cmass'):")
        dataset_id = input("Dataset ID: ").strip()
        try:
            dataset = get_builtin_dataset(dataset_id)
            print(f"\nLoaded dataset: {dataset.get('name', dataset_id)}")
            
            # Ask about saving
            save = _input_choice("Save to file?", ["y", "n"], "y")
            if save == "y":
                default_name = f"{dataset_id}.json"
                filepath = input(f"Output path [{default_name}]: ").strip() or default_name
                save_dataset(dataset, filepath)
            
            return dataset
        except ValueError as e:
            print(f"Error: {e}")
            return interactive_builder()
    
    elif choice == "3":
        print("\n=== Fetching Pantheon+ Data ===")
        
        include_cov = _input_choice(
            "Include full covariance matrix (large file)?",
            ["y", "n"], "n"
        ) == "y"
        
        z_min = _input_float("Minimum redshift", 0.01)
        z_max = _input_float("Maximum redshift", 2.5)
        
        max_sne_str = input("Maximum number of SNe (Enter for all): ").strip()
        max_sne = int(max_sne_str) if max_sne_str else None
        
        default_name = "pantheon_plus.json"
        filepath = input(f"Output path [{default_name}]: ").strip() or default_name
        
        try:
            dataset = fetch_pantheon_plus(
                output_path=filepath,
                include_covariance=include_cov,
                max_sne=max_sne,
                z_min=z_min,
                z_max=z_max,
            )
            return dataset
        except Exception as e:
            print(f"Error fetching data: {e}")
            return None
    
    elif choice == "4":
        dataset = interactive_build_h0_prior()
        save = _input_choice("Save to file?", ["y", "n"], "y")
        if save == "y":
            default_name = f"{dataset.get('name', 'h0_prior')}.json"
            filepath = input(f"Output path [{default_name}]: ").strip() or default_name
            save_dataset(dataset, filepath)
        return dataset
    
    elif choice == "5":
        dataset = interactive_build_bao()
        save = _input_choice("Save to file?", ["y", "n"], "y")
        if save == "y":
            default_name = f"{dataset.get('name', 'bao')}.json"
            filepath = input(f"Output path [{default_name}]: ").strip() or default_name
            save_dataset(dataset, filepath)
        return dataset
    
    elif choice == "6":
        dataset = interactive_build_sn()
        save = _input_choice("Save to file?", ["y", "n"], "y")
        if save == "y":
            default_name = f"{dataset.get('name', 'sn')}.json"
            filepath = input(f"Output path [{default_name}]: ").strip() or default_name
            save_dataset(dataset, filepath)
        return dataset
    
    else:  # choice == "7"
        print("Goodbye!")
        return None


# ============================================================================
# CLI Interface
# ============================================================================

def main() -> int:
    """Main CLI entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Fetch and build cosmological datasets for the fitting toolkit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python data_fetcher.py
  
  # List available datasets
  python data_fetcher.py --list
  
  # Get a built-in dataset
  python data_fetcher.py --get shoes_2022 --output h0_prior.json
  
  # Fetch Pantheon+ data
  python data_fetcher.py --fetch-pantheon --output pantheon.json
  
  # Fetch Pantheon+ with covariance (large)
  python data_fetcher.py --fetch-pantheon --with-cov --output pantheon_full.json
  
  # Combine multiple BAO datasets
  python data_fetcher.py --get boss_dr12_cmass --output bao1.json
  python data_fetcher.py --get eboss_dr16_lrg --output bao2.json
  
  # Clear download cache
  python data_fetcher.py --clear-cache
"""
    )
    
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List all available built-in datasets"
    )
    
    parser.add_argument(
        "--get", "-g",
        type=str,
        metavar="DATASET_ID",
        help="Get a built-in dataset by ID"
    )
    
    parser.add_argument(
        "--fetch-pantheon",
        action="store_true",
        help="Fetch Pantheon+ supernova data"
    )
    
    parser.add_argument(
        "--with-cov",
        action="store_true",
        help="Include full covariance matrix (use with --fetch-pantheon)"
    )
    
    parser.add_argument(
        "--z-min",
        type=float,
        default=0.01,
        help="Minimum redshift for SN data (default: 0.01)"
    )
    
    parser.add_argument(
        "--z-max",
        type=float,
        default=2.5,
        help="Maximum redshift for SN data (default: 2.5)"
    )
    
    parser.add_argument(
        "--max-sne",
        type=int,
        default=None,
        help="Maximum number of SNe to include"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        metavar="PATH",
        help="Output path for the dataset JSON"
    )
    
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode"
    )
    
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear the download cache"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if cached"
    )
    
    args = parser.parse_args()
    
    if args.clear_cache:
        clear_cache()
        return 0
    
    # If no arguments, run interactive mode
    if len(sys.argv) == 1 or args.interactive:
        interactive_builder()
        return 0
    
    if args.list:
        datasets = list_available_datasets()
        print("\n=== Available Built-in Datasets ===\n")
        
        print("H0 Priors:")
        for d in datasets["h0_priors"]:
            info = H0_MEASUREMENTS[d]
            print(f"  {d}: {info.description}")
            print(f"      Reference: {info.reference}")
        
        print("\nCMB Compressed:")
        for d in datasets["cmb_compressed"]:
            info = CMB_COMPRESSED[d]
            print(f"  {d}: {info.description}")
            print(f"      Reference: {info.reference}")
        
        print("\nBAO Measurements:")
        for d in datasets["bao"]:
            info = BAO_MEASUREMENTS[d]
            print(f"  {d}: {info.description}")
            print(f"      Reference: {info.reference}")
        
        print("\nFetchable SN Datasets:")
        for d in datasets["sn_fetchable"]:
            info = SN_SOURCES[d]
            print(f"  {d}: {info.description}")
            print(f"      Reference: {info.reference}")
        
        return 0
    
    if args.get:
        try:
            dataset = get_builtin_dataset(args.get)
            
            if args.output:
                save_dataset(dataset, args.output)
            else:
                print(json.dumps(dataset, indent=2))
            
            return 0
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
    
    if args.fetch_pantheon:
        try:
            dataset = fetch_pantheon_plus(
                output_path=args.output,
                include_covariance=args.with_cov,
                max_sne=args.max_sne,
                z_min=args.z_min,
                z_max=args.z_max,
                force_download=args.force,
            )
            
            if not args.output:
                # Don't print the whole thing if it's large
                n_sne = len(dataset.get("z", []))
                print(f"\nLoaded {n_sne} supernovae")
                print("Use --output to save to a file")
            
            return 0
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1
    
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
