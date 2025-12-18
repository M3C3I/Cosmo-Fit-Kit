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

## Module Reference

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
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/cosmo-fit-kit}
}
```
