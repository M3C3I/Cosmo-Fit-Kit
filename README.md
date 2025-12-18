# Cosmo Fit Kit

A Python toolkit for cosmological parameter estimation using Type Ia Supernovae (SN), Baryon Acoustic Oscillations (BAO), direct Hubble constant (H0) measurements, and compressed CMB constraints.

## Features

- **Multiple Cosmological Models**: Flat ΛCDM, ΛCDM, wCDM, and CPL (w0-wa) dark energy parameterizations
- **Flexible Dataset Support**: SN Ia, BAO, H0 priors, and compressed CMB constraints
- **Two Fitting Methods**: Grid search and Metropolis-Hastings MCMC sampling
- **Sound Horizon Modes**: Use predicted r_d from early-universe physics or treat as a free nuisance parameter
- **GUI Interface**: Tkinter-based graphical interface for easy configuration and execution
- **Reproducibility**: SHA256 checksums for config and data files stored in results

## Installation

### Requirements

- Python 3.9+
- NumPy
- Tkinter (usually included with Python)

```bash
# Clone the repository
git clone https://github.com/yourusername/cosmo-fit-kit.git
cd cosmo-fit-kit

# No additional dependencies required beyond NumPy
pip install numpy
```

## Quick Start

### Command Line Interface

```bash
python fit.py --config path/to/config.json
```

### Graphical Interface

```bash
python gui.py
```

### Fetch Real Cosmological Data

```bash
# Interactive mode - guided dataset building
python data_fetcher.py

# List all available built-in datasets
python data_fetcher.py --list

# Get a built-in dataset (e.g., SH0ES H0 prior)
python data_fetcher.py --get shoes_2022 --output h0_shoes.json

# Fetch Pantheon+ supernova data
python data_fetcher.py --fetch-pantheon --output pantheon.json

# Fetch with full covariance matrix (large file)
python data_fetcher.py --fetch-pantheon --with-cov --output pantheon_full.json
```

## Configuration

The toolkit is driven by a JSON configuration file. Below is the complete specification.

### Config File Structure

```json
{
  "method": "grid",
  "model": "flat_lcdm",
  "rd_mode": "predicted",
  "include_radiation": true,
  "Tcmb_K": 2.7255,
  "Neff": 3.046,
  "integration": {
    "method": "simpson_grid_interp",
    "rtol": 1e-10,
    "atol": 0.0,
    "n0": 2048,
    "nmax": 262144
  },
  "datasets": [
    "data/pantheon_sn.json",
    "data/sdss_bao.json"
  ],
  "params": [
    {
      "name": "H0_km_s_Mpc",
      "target": "cosmo",
      "prior": "uniform",
      "min": 60.0,
      "max": 80.0,
      "grid": [67.0, 68.0, 69.0, 70.0, 71.0, 72.0, 73.0],
      "start": 70.0,
      "step": 1.0
    }
  ],
  "grid_max_evals": 100000,
  "mh_n_steps": 50000,
  "mh_burn_in": 10000,
  "mh_thin": 10,
  "mh_seed": 42
}
```

### Configuration Fields

| Field | Type | Description |
|-------|------|-------------|
| `method` | `"grid"` or `"mh"` | Fitting method: grid search or Metropolis-Hastings |
| `model` | string | Cosmological model (see below) |
| `rd_mode` | `"predicted"` or `"free"` | Sound horizon handling mode |
| `include_radiation` | boolean | Include radiation density in late-time background |
| `Tcmb_K` | float | CMB temperature in Kelvin (default: 2.7255) |
| `Neff` | float | Effective number of relativistic species (default: 3.046) |
| `integration` | object | Numerical integration settings |
| `datasets` | array | Paths to dataset files (relative to config file) |
| `params` | array | Parameter specifications |
| `grid_max_evals` | int | Maximum grid evaluations allowed |
| `mh_n_steps` | int | Total MCMC steps |
| `mh_burn_in` | int | Burn-in steps to discard |
| `mh_thin` | int | Thinning interval for chain |
| `mh_seed` | int | Random seed for reproducibility |

### Cosmological Models

| Model | Description | Fixed Parameters |
|-------|-------------|------------------|
| `flat_lcdm` | Flat ΛCDM | Ωk=0, w0=-1, wa=0 |
| `lcdm` | ΛCDM with curvature | w0=-1, wa=0 |
| `wcdm` | Constant w dark energy | wa=0 |
| `cpl` | CPL parameterization | None |

### Sound Horizon Modes

- **`predicted`**: Computes r_d from Omega_b_h2, Omega_c_h2, Tcmb_K, and Neff using the Eisenstein & Hu fitting formula
- **`free`**: Treats r_d as a free nuisance parameter (requires `rd_Mpc` in params)

### Parameter Specification

Each parameter requires:

```json
{
  "name": "H0_km_s_Mpc",
  "target": "cosmo",
  "prior": "uniform",
  "min": 60.0,
  "max": 80.0,
  "grid": [67.0, 68.0, 69.0, 70.0, 71.0, 72.0, 73.0],
  "start": 70.0,
  "step": 1.0
}
```

| Field | Required | Description |
|-------|----------|-------------|
| `name` | Yes | Parameter name |
| `target` | Yes | `"cosmo"` or `"nuisance"` |
| `prior` | Yes | `"fixed"`, `"uniform"`, or `"normal"` |
| `value` | If fixed | Fixed value |
| `min`, `max` | If uniform | Prior bounds |
| `mean`, `sigma` | If normal | Prior mean and standard deviation |
| `grid` | If grid method | Array of grid values |
| `start`, `step` | If MH method | Initial value and proposal step size |

#### Available Parameters

**Cosmology (`target: "cosmo"`)**:
- `H0_km_s_Mpc` - Hubble constant [km/s/Mpc]
- `Omega_b_h2` - Physical baryon density
- `Omega_c_h2` - Physical cold dark matter density
- `Omega_k` - Curvature density
- `w0` - Dark energy equation of state (today)
- `wa` - Dark energy equation of state evolution

**Nuisance (`target: "nuisance"`)**:
- `rd_Mpc` - Sound horizon at drag epoch [Mpc] (only for `rd_mode: "free"`)
- `M_abs_mag` - SN absolute magnitude offset [mag]

## Dataset Formats

### Supernova Data (JSON)

```json
{
  "dataset_type": "sn",
  "name": "my_sn_sample",
  "y_type": "mu",
  "z": [0.01, 0.02, 0.03],
  "y_mag": [33.1, 34.2, 35.0],
  "sigma_mag": [0.1, 0.1, 0.1]
}
```

Or with full covariance:

```json
{
  "dataset_type": "sn",
  "name": "my_sn_sample",
  "y_type": "mu",
  "z": [0.01, 0.02, 0.03],
  "y_mag": [33.1, 34.2, 35.0],
  "cov_mag2": [
    [0.01, 0.001, 0.0],
    [0.001, 0.01, 0.001],
    [0.0, 0.001, 0.01]
  ]
}
```

| Field | Description |
|-------|-------------|
| `y_type` | `"mu"` for distance modulus, `"m"` for apparent magnitude |
| `z` | Redshift array |
| `y_mag` | Observed values [mag] |
| `sigma_mag` | Diagonal uncertainties (creates diagonal covariance) |
| `cov_mag2` | Full covariance matrix [mag²] |

### BAO Data (JSON)

```json
{
  "dataset_type": "bao",
  "name": "sdss_dr12",
  "entries": [
    {"z": 0.38, "observable": "DM_over_rd", "value": 10.27, "sigma": 0.15},
    {"z": 0.38, "observable": "DH_over_rd", "value": 25.00, "sigma": 0.76},
    {"z": 0.51, "observable": "DM_over_rd", "value": 13.38, "sigma": 0.18}
  ],
  "cov": [
    [0.0225, 0.0, 0.0],
    [0.0, 0.5776, 0.0],
    [0.0, 0.0, 0.0324]
  ]
}
```

**Supported observables**:
- `DM_over_rd` - Transverse comoving distance / r_d
- `DH_over_rd` - Hubble distance / r_d  
- `DV_over_rd` - Volume-averaged distance / r_d
- `DA_over_rd` - Angular diameter distance / r_d

### H0 Prior (JSON)

```json
{
  "dataset_type": "h0prior",
  "name": "shoes_2022",
  "H0_mean_km_s_Mpc": 73.04,
  "H0_sigma_km_s_Mpc": 1.04
}
```

### Compressed CMB Data (JSON)

```json
{
  "dataset_type": "cmb",
  "name": "planck_2018_compressed",
  "labels": ["R", "l_A", "Omega_b_h2"],
  "y_obs": [1.7502, 301.471, 0.02237],
  "sigma": [0.0046, 0.09, 0.00015]
}
```

**Supported labels**:
- `R` - Shift parameter
- `l_A` - Acoustic scale
- `Omega_b_h2` - Physical baryon density
- `Omega_c_h2` - Physical CDM density

### CSV Format

Datasets can also be provided in CSV format with metadata comments:

```csv
# dataset_type: bao
# name: my_bao_data
# cov_path: covariance.json
z,observable,value,sigma
0.38,DM_over_rd,10.27,0.15
0.51,DM_over_rd,13.38,0.18
```

## Output Files

### results.json

Contains the fit results:

```json
{
  "method": "mh",
  "free_param_names": ["H0_km_s_Mpc", "Omega_b_h2"],
  "best_params": {
    "H0_km_s_Mpc": 69.5,
    "Omega_b_h2": 0.0224
  },
  "best_logpost": -15.234,
  "best_like": {
    "loglike_total": -15.234,
    "chi2_total": 30.468,
    "n_data": 35,
    "per_dataset": {
      "pantheon": {"chi2": 28.5, "loglike": -14.25, "n_data": 32}
    }
  },
  "n_evals": 50000,
  "acceptance_rate": 0.234,
  "metadata": {
    "n_free_params": 2,
    "AIC": 34.468,
    "BIC": 37.123,
    "acceptance_status": "good",
    "sha256": {
      "config": "abc123...",
      "datasets": {"data/sn.json": "def456..."}
    }
  }
}
```

### chain.csv (MH method only)

MCMC chain samples:

```csv
H0_km_s_Mpc,Omega_b_h2,logpost
69.5,0.0224,-15.234
69.7,0.0223,-15.456
...
```

## Example Configurations

### Flat ΛCDM with SN + BAO (Grid)

```json
{
  "method": "grid",
  "model": "flat_lcdm",
  "rd_mode": "predicted",
  "include_radiation": true,
  "Tcmb_K": 2.7255,
  "Neff": 3.046,
  "integration": {
    "method": "simpson_grid_interp",
    "rtol": 1e-10,
    "atol": 0.0,
    "n0": 2048,
    "nmax": 262144
  },
  "datasets": ["sn_data.json", "bao_data.json"],
  "params": [
    {"name": "H0_km_s_Mpc", "target": "cosmo", "prior": "uniform", "min": 60, "max": 80, "grid": [66, 67, 68, 69, 70, 71, 72, 73, 74]},
    {"name": "Omega_b_h2", "target": "cosmo", "prior": "fixed", "value": 0.02237},
    {"name": "Omega_c_h2", "target": "cosmo", "prior": "uniform", "min": 0.10, "max": 0.14, "grid": [0.110, 0.115, 0.120, 0.125, 0.130]},
    {"name": "Omega_k", "target": "cosmo", "prior": "fixed", "value": 0.0},
    {"name": "w0", "target": "cosmo", "prior": "fixed", "value": -1.0},
    {"name": "wa", "target": "cosmo", "prior": "fixed", "value": 0.0},
    {"name": "M_abs_mag", "target": "nuisance", "prior": "fixed", "value": -19.3}
  ],
  "grid_max_evals": 100000,
  "mh_n_steps": 1000,
  "mh_burn_in": 100,
  "mh_thin": 1,
  "mh_seed": 42
}
```

### wCDM with MCMC

```json
{
  "method": "mh",
  "model": "wcdm",
  "rd_mode": "free",
  "include_radiation": false,
  "Tcmb_K": 2.7255,
  "Neff": 3.046,
  "integration": {
    "method": "simpson_grid_interp",
    "rtol": 1e-10,
    "atol": 0.0,
    "n0": 2048,
    "nmax": 262144
  },
  "datasets": ["sn_data.json", "bao_data.json", "h0_prior.json"],
  "params": [
    {"name": "H0_km_s_Mpc", "target": "cosmo", "prior": "uniform", "min": 60, "max": 80, "start": 70.0, "step": 0.5},
    {"name": "Omega_b_h2", "target": "cosmo", "prior": "normal", "mean": 0.02237, "sigma": 0.00015, "start": 0.02237, "step": 0.0001},
    {"name": "Omega_c_h2", "target": "cosmo", "prior": "uniform", "min": 0.10, "max": 0.14, "start": 0.120, "step": 0.005},
    {"name": "Omega_k", "target": "cosmo", "prior": "fixed", "value": 0.0},
    {"name": "w0", "target": "cosmo", "prior": "uniform", "min": -2.0, "max": 0.0, "start": -1.0, "step": 0.05},
    {"name": "wa", "target": "cosmo", "prior": "fixed", "value": 0.0},
    {"name": "rd_Mpc", "target": "nuisance", "prior": "uniform", "min": 130, "max": 160, "start": 147.0, "step": 1.0},
    {"name": "M_abs_mag", "target": "nuisance", "prior": "uniform", "min": -20, "max": -18, "start": -19.3, "step": 0.05}
  ],
  "grid_max_evals": 100000,
  "mh_n_steps": 100000,
  "mh_burn_in": 20000,
  "mh_thin": 10,
  "mh_seed": 12345
}
```

## Tips for Good MCMC Runs

1. **Step sizes**: Aim for 20-50% acceptance rate. The toolkit will warn you if acceptance is too low or high.
   - If acceptance < 20%: Reduce step sizes
   - If acceptance > 50%: Increase step sizes

2. **Burn-in**: Use at least 10-20% of total steps for burn-in

3. **Thinning**: Thin by the autocorrelation length (typically 10-100)

4. **Convergence**: Run multiple chains with different seeds and compare

## Data Fetcher

The `data_fetcher.py` module provides access to real cosmological data from public repositories and includes built-in measurements from major surveys.

### Available Built-in Datasets

#### H0 Priors
| ID | Description | Value | Reference |
|----|-------------|-------|-----------|
| `shoes_2022` | SH0ES Cepheid distance ladder | 73.04 ± 1.04 | Riess et al. 2022 |
| `shoes_2019` | SH0ES 2019 measurement | 74.03 ± 1.42 | Riess et al. 2019 |
| `freedman_2020_trgb` | TRGB distance ladder | 69.8 ± 1.9 | Freedman et al. 2020 |
| `planck_2018` | CMB-inferred (ΛCDM) | 67.4 ± 0.5 | Planck 2020 |
| `h0licow_2020` | Strong lensing time delay | 73.3 ± 1.8 | Wong et al. 2020 |
| `megamaser_2020` | Megamaser Cosmology Project | 73.9 ± 3.0 | Pesce et al. 2020 |

#### BAO Measurements
| ID | Redshift | Survey | Reference |
|----|----------|--------|-----------|
| `6dfgs_2011` | z=0.106 | 6dFGS | Beutler et al. 2011 |
| `sdss_dr7_mgs` | z=0.15 | SDSS MGS | Ross et al. 2015 |
| `boss_dr12_lowz` | z=0.32 | BOSS LOWZ | Alam et al. 2017 |
| `boss_dr12_cmass` | z=0.57 | BOSS CMASS | Alam et al. 2017 |
| `eboss_dr16_lrg` | z=0.698 | eBOSS LRG | Bautista et al. 2021 |
| `eboss_dr16_elg` | z=0.845 | eBOSS ELG | de Mattia et al. 2021 |
| `eboss_dr16_qso` | z=1.48 | eBOSS QSO | Neveux et al. 2020 |
| `eboss_dr16_lya` | z=2.33 | eBOSS Ly-α | du Mas des Bourboux et al. 2020 |
| `desi_dr1_bgs` | z=0.295 | DESI BGS | DESI 2024 |
| `desi_dr1_lrg1` | z=0.51 | DESI LRG | DESI 2024 |

#### CMB Compressed
| ID | Parameters | Reference |
|----|------------|-----------|
| `planck_2018_compressed` | R, l_A, Ω_b h² | Planck 2020 |
| `planck_2018_R_lA` | R, l_A | Planck 2020 |

#### Fetchable SN Datasets
| ID | Description | Source |
|----|-------------|--------|
| `pantheon_plus` | 1701 Type Ia SNe | GitHub/PantheonPlusSH0ES |

### Usage Examples

#### Python API

```python
from data_fetcher import (
    get_builtin_dataset,
    fetch_pantheon_plus,
    save_dataset,
    list_available_datasets
)

# List all available datasets
datasets = list_available_datasets()
print(datasets)

# Get a built-in H0 prior
h0_data = get_builtin_dataset("shoes_2022")
save_dataset(h0_data, "shoes_h0.json")

# Get BAO measurements
bao_boss = get_builtin_dataset("boss_dr12_cmass")
bao_eboss = get_builtin_dataset("eboss_dr16_lrg")

# Fetch Pantheon+ supernovae (downloads from GitHub)
sn_data = fetch_pantheon_plus(
    output_path="pantheon_plus.json",
    include_covariance=False,  # True for full cov (large file)
    z_min=0.01,
    z_max=2.0,
    max_sne=500  # Limit for faster testing
)

# Get compressed CMB constraints
cmb_data = get_builtin_dataset("planck_2018_compressed")
```

#### Command Line

```bash
# Interactive mode - guided through all options
python data_fetcher.py

# List all available datasets with references
python data_fetcher.py --list

# Export a built-in dataset to JSON
python data_fetcher.py --get boss_dr12_cmass -o bao_boss.json
python data_fetcher.py --get shoes_2022 -o h0_prior.json

# Fetch Pantheon+ (diagonal uncertainties only, faster)
python data_fetcher.py --fetch-pantheon -o pantheon.json

# Fetch Pantheon+ with full covariance (larger download)
python data_fetcher.py --fetch-pantheon --with-cov -o pantheon_full.json

# Fetch subset of Pantheon+ data
python data_fetcher.py --fetch-pantheon --z-min 0.01 --z-max 1.0 --max-sne 200 -o pantheon_subset.json
```

### Interactive Mode

Running `python data_fetcher.py` without arguments starts an interactive session:

```
============================================================
  COSMO FIT KIT - Interactive Dataset Builder
============================================================

What would you like to do?

  1. List available built-in datasets
  2. Load a built-in dataset
  3. Fetch Pantheon+ supernova data
  4. Build a custom H0 prior
  5. Build a custom BAO dataset
  6. Build a custom SN dataset
  7. Exit

Choice (1/2/3/4/5/6/7):
```

This is useful for:
- Exploring available datasets
- Creating custom datasets with your own measurements
- Building datasets from published values not in the built-in catalog

## Module Reference

### data_fetcher.py

Data acquisition from public repositories:
- Fetch Pantheon+ supernovae from GitHub
- Built-in catalog of H0, BAO, and CMB measurements
- Interactive dataset builder
- Automatic JSON formatting

### cosmology.py

Core cosmological calculations:
- Distance functions (comoving, angular diameter, luminosity)
- Hubble rate E(z)
- Sound horizon prediction
- CMB shift parameter and acoustic scale

### datasets.py

Data loading and validation:
- JSON and CSV parsers
- Covariance matrix handling
- Toy dataset generators for testing

### likelihoods.py

Likelihood computations:
- χ² calculations for each dataset type
- Total log-likelihood aggregation
- Error handling with graceful fallbacks

### fit.py

Fitting infrastructure:
- Configuration parsing
- Log-posterior construction
- Grid search and MH samplers
- Results serialization

### gui.py

Tkinter graphical interface:
- Config validation
- Dry run (single evaluation)
- Full fit execution
- Results viewing

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a pull request.

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{cosmo_fit_kit,
  title = {Cosmo Fit Kit: A Python Toolkit for Cosmological Parameter Estimation},
  author = {M3C3I},
  year = {2025},
  url = {https://github.com/M3C3I/cosmo-fit-kit}
}
```
