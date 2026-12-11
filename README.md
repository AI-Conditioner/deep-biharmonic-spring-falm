# Resolving Variational Antiparallel Equilibrium and Curvature Bottlenecks in Deep Biharmonic PDEs

[![arXiv](https://img.shields.io/badge/arXiv-2612.16006-b31b1b.svg)](https://arxiv.org/abs/2612.16006)
[![Precision](https://img.shields.io/badge/precision-IEEE754%20float64-blue.svg)](#environment--reproducibility)
[![Framework](https://img.shields.io/badge/framework-Pure%20Functional%20JAX-9cf.svg)](#codebase-structure)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official pure-JAX reference implementation for **["Resolving Variational Antiparallel Equilibrium and Curvature Bottlenecks in Deep Biharmonic PDEs"](https://arxiv.org/abs/2612.16006)** (*Kunjian Wang*, arXiv:2612.16006).

---

## Overview & Key Results

Training Deep Ritz neural solvers on fourth-order biharmonic PDEs stalls or diverges under squared operator ill-conditioning ($\kappa(\Delta^2) \approx \kappa(\Delta)^2$) and stiff boundary penalties ($\beta \in [10^4, 10^6]$). Across **729 double-precision (`float64`) pure-JAX runs** spanning nine 2D/3D linear and nonlinear biharmonic benchmarks under an **11.2 GiB VRAM ceiling**:

- **Antiparallel Equilibrium & Gradient Surgery Collapse:** Euler–Lagrange force balance forces interior and boundary gradients into near-exact antiparallel opposition ($\cos(g_{\mathrm{int}}, g_{\mathrm{bc}}) \to -1$), inflating $\|g_{\mathrm{bc}}\|/\|g_{\mathrm{int}}\|$ to $401.7$ (\textsc{PCGrad}) and $7{,}408.2$ (\textsc{ConFIG}) while Subspace SPRING-QMC restores $1.0000$ equilibrium balance and lifts secondary curvature $\lambda_{10}$ by **$3{,}136\times$** over Adam.
- **Memory-Bounded Subspace Natural Gradients:** Overlapping layer-subspace round-robin cycling, $256$-point chunked `jax.jacrev` (**$11.7\times$** VRAM reduction: $8{,}398 \to 718\;\mathrm{MiB}$), Woodbury/Nyström preconditioning, Safe-\textsc{VarPro}, and a deterministic probe tail-guard allow skip-free `Plain-MLP` to match `RitzNet` accuracy ($p = 0.584$) at **$3.1\times$** lower 3D VRAM.
- **Multiplier-Free Functional Variational ALM (`F-ALM`):** Replaying frozen stage checkpoints (`stop_gradient`) via shifted boundary targets leaves the Gauss–Newton curvature matrix invariant and breaks finite-$\beta$ penalty floors in both **Neural `F-ALM`** (general linear + nonlinear PDEs) and **Linear `Frozen-ALM`** (single-shot SVD specialization for static linear PDEs).
- **Nonlinear Fourth-Order PDE & Zero-Teacher Cold Start:** On semilinear cubic biharmonic $\Delta^2 u + 40 u^3 = f$ ($\beta = 10^4$, pure Xavier `prestep=0`) where static linear SVD (`Frozen-ALM`) cannot apply, **Neural `F-ALM`** reaches **$1.501 \times 10^{-4}$** ($3.91\times$ ahead of `SPRING-QMC`, $12.4\times$ ahead of `L-BFGS`, $13.0\times$ ahead of `Muon`, $28.9\times$ ahead of `Adam`; $p < 0.008$).

<p align="center">
  <img src="assets/fig1_equilibrium_mechanics.png" width="95%" alt="Equilibrium mechanics and curvature spectrum"/>
</p>
<p align="center">
  <img src="assets/fig8_nonlinear_and_coldstart.png" width="95%" alt="Nonlinear cubic biharmonic PDE and zero-teacher cold start"/>
</p>

---

## Codebase Structure

Every solver and verification module inside `src/` is implemented in **pure functional JAX (`float64`) + Optax** with zero NumPy, SciPy, or PyTorch dependencies (`Matplotlib` is isolated strictly to figure generation in `scripts/`).

```text
deep-biharmonic-spring-falm/
├── README.md
├── LICENSE
├── .gitignore
├── environment.yml                      # Exact reference Conda environment (Python 3.9.23, JAX 0.2.25)
├── requirements.txt                     # Exact pinned pip dependencies (legacy CUDA 11 / K80 reference)
├── requirements-modern-jax.txt          # Modern Python >= 3.10 / CUDA 12 / CPU portability track
├── data/                                # Verified offline summary JSONs backing main tables & figures
│   ├── stats_report.json
│   ├── curves_for_fig7.json
│   └── path2_summary.json
├── assets/                              # Highlight figures displayed in README
├── src/
│   ├── pde_core.py                      # Analytical PDE formulations, exact residuals, float64 autodiff
│   ├── generateData.py                  # Deterministic Quasi-Monte Carlo (RQMC) & i.i.d. samplers
│   ├── jax_functional.py                # Pure-JAX two-loop L-BFGS zoom line search, Welch/paired tests
│   ├── sota_v4_suite.py                 # Neural F-ALM, SFLI/FAN/LPINNs/PirateNets embeddings, homotopy
│   ├── frozen_alm_suite.py              # Static-linear single-shot SVD Frozen-ALM baseline
│   ├── path2_nonlinear_coldstart_suite.py # Semilinear cubic biharmonic PDE & prestep=0 cold starts
│   ├── spring_suite.py                  # Subspace SPRING-QMC, Safe-VarPro, Woodbury duality
│   ├── spring_v3_suite.py               # Chunked jacrev (256-pt), momentum taper, deterministic tail-guard
│   ├── pde3d_nystrom_suite.py           # 3D Ball / Cube Nyström natural-gradient benchmarks
│   ├── clamped_pde3_suite.py            # 3-term clamped plate benchmarks
│   ├── hard_bc_suite.py                 # Distance-ansatz Hard-BC O(d^2) corner drift & L-BFGS polish
│   ├── annulus_multiscale_suite.py      # Clamped Annulus & 81x multi-scale square benchmarks
│   ├── diag_runner.py                   # Spectral & gradient-alignment diagnostics (lambda_10, cos)
│   └── ...                              # Supporting trainers & baseline suites (Adam, Muon, SOAP, etc.)
└── scripts/
    ├── verify_env.py                    # Compiles src/, checks zero NumPy/SciPy/Torch AST, tests float64
    ├── aggregate_all_rounds.py          # Pure-JAX campaign aggregator & statistical test suite
    ├── make_arxiv_figures_v2.py         # Reproduces all publication figures from data/
    └── run_one_gpu*.sh                  # Portable single-GPU launch scripts (configurable via DEEPRITZ_EXP_DIR)
```

---

## Environment & Reproducibility

### Option A: Exact Reference Environment (Paper Reference Build)

```bash
conda env create -f environment.yml
conda activate deep-biharmonic-jax
python scripts/verify_env.py
```

Pinned reference package versions:
- `python=3.9.23`, `jax==0.2.25`, `jaxlib==0.1.70`, `optax==0.1.3`, `matplotlib==3.8.4`

> **Note:** `jaxlib==0.1.70` targets CUDA 11 legacy GPUs. On newer CUDA 12 hardware, Apple Silicon, or CPU-only workstations, use Option B below.

### Option B: Modern Python / CUDA 12 / CPU Portability Track

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements-modern-jax.txt
python scripts/verify_env.py
```

---

## Quick Verification & Usage

All verification commands run with `PYTHONPATH=src` and IEEE-754 double precision (`jax_enable_x64=True`):

```bash
# 1. Verify zero NumPy/SciPy/PyTorch AST policy, bytecode compilation, and JSON integrity
python scripts/verify_env.py

# 2. Fast pure-JAX smoke verification of nonlinear cubic PDE + factorized O_NL Jacobian (exact to ~3.6e-12)
PYTHONPATH=src python -u src/path2_nonlinear_coldstart_suite.py --verify-only

# 3. Fast pure-JAX verification of static-linear Frozen-ALM single-shot SVD
PYTHONPATH=src python -u src/frozen_alm_suite.py --verify-only

# 4. Regenerate paper figures into ./figs/ directly from ./data/*.json
python scripts/make_arxiv_figures_v2.py
```

Custom output and data paths can be configured without editing any source files via environment variables:

```bash
export DEEPRITZ_EXP_DIR="./outputs"
export DEEPRITZ_DATA_DIR="./data"
export DEEPRITZ_FIG_DIR="./figs"
```

---

## Citation

If you find this codebase or analysis useful in your research, please cite:

```bibtex
@misc{wang2026biharmonic,
  title         = {Resolving Variational Antiparallel Equilibrium and Curvature Bottlenecks in Deep Biharmonic PDEs},
  author        = {Wang, Kunjian},
  year          = {2026},
  eprint        = {2612.16006},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.16006}
}
```

## License

This project is released under the [MIT License](LICENSE).
