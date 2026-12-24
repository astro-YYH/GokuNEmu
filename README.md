# GokuNEmu: A Neural Network Emulator Based on the Goku Simulation Suite

**GokuNEmu** is a neural network (NN) emulator for the nonlinear matter power spectrum, trained on simulations from the **Goku** suite using the [T2N-MusE](https://github.com/astro-YYH/T2N-MusE) emulation technique.

The nonlinear matter power spectrum describes how matter clusters across cosmic scales and is a key link between cosmological models and observations of large-scale structure and gravitational lensing. GokuNEmu provides fast predictions across a broad cosmological parameter space—including models with dynamical dark energy and massive neutrinos—so users can explore and constrain cosmology without running a new, computationally expensive $N$-body simulation for every parameter choice. **GokuNEmu is the fastest matter power spectrum emulator, taking approximately 1 millisecond per single-cosmology evaluation**; see the [speed benchmark](examples/speed_benchmark.ipynb).

> **Post-publication update:** By default, the package now loads **GokuNEmu**, the emulator trained on the Goku-W and Goku-N data together, as in the paper. **GokuNEmu-W** (trained on Goku-W only) and **GokuNEmu-N** (trained on Goku-N only) are loaded only when requested with `variant="W"` or `variant="N"` (see [Usage](#usage)). All three were retrained on training data corrected for an initial-condition artifact in the Goku simulations ([T2N-MusE commit `28157e7`](https://github.com/astro-YYH/T2N-MusE/commit/28157e7); see `data/IC_CORRECTIONS.md` there), using the updated, more robust T2N-MusE methods introduced before [commit `49acdc1`](https://github.com/astro-YYH/T2N-MusE/commit/49acdc1514e838bc41e6bed48856a4a7e2371155). The L1-L2 transition uses sigmoid sharpness 3 for GokuNEmu, 4 for GokuNEmu-W and 6 for GokuNEmu-N. The training power spectra were regenerated with `pmesh` on higher-resolution grids, improving their accuracy at the smallest scales (highest $k$) by reducing aliasing effects. In addition, inference was accelerated to approximately 1 millisecond per single-cosmology evaluation.

### Updated leave-one-out validation

![Updated leave-one-out cross-validation errors for GokuNEmu, GokuNEmu-W and GokuNEmu-N](docs/images/updated_LOOCV.png)

*Leave-one-out cross-validation fractional mean absolute errors of the retrained emulators, shown across scale and redshift in the same format as the paper. Left: GokuNEmu on the Goku-W (top) and Goku-N (bottom) high-fidelity test sets. Right: GokuNEmu-W (top) and GokuNEmu-N (bottom) on their own test sets. Lines show the mean over the held-out cosmologies and bands their range; the gray band marks the 1% error region.*

## Cosmological parameter space

GokuNEmu takes ten cosmological parameters. The bounds of the broad **Goku-W** parameter space are:

- Total matter density, $\Omega_m$ (`Om`): $[0.22, 0.40]$
- Baryon density, $\Omega_b$ (`Ob`): $[0.040, 0.055]$
- Reduced Hubble parameter, $h$ (`hubble`): $[0.60, 0.76]$
- Primordial scalar amplitude, $A_s$ (`As`): $[1.0 \times 10^{-9}, 3.0 \times 10^{-9}]$
- Scalar spectral index, $n_s$ (`ns`): $[0.80, 1.10]$
- Dark-energy equation-of-state parameter, $w_0$ (`w0`): $[-1.30, 0.25]$
- Dark-energy evolution parameter, $w_a$ (`wa`): $[-3.0, 0.5]$
- Sum of neutrino masses, $\sum m_\nu$ (`mnu`): $[0.0, 0.6]\,\mathrm{eV}$
- Effective number of relativistic species, $N_\mathrm{eff}$ (`Neff`): $[2.2, 4.5]$
- Running of the scalar spectral index, $\alpha_s$ (`alphas`): $[-0.05, 0.05]$

---

## Installation

We recommend installing GokuNEmu via `pip`:

```bash
pip install gokunemu
```

> **Note for Intel Mac users:**  
> PyTorch 2.2 was the final release with macOS x86_64 binaries. Use Python 3.10 or 3.11 and install an Intel-compatible PyTorch stack before GokuNEmu:
> ```bash
> python -m pip install "numpy<2" "torch==2.2.2"
> python -m pip install gokunemu
> ```

---

## Usage

Example notebooks are provided in the `examples/` directory:

- `example.ipynb`: Demonstrates how to use GokuNEmu for predicting the nonlinear matter power spectrum.
- `speed_benchmark.ipynb`: Benchmarks the runtime performance.

```python
import numpy as np
from gokunemu import MatterPowerEmulator

emu = MatterPowerEmulator()               # GokuNEmu (default)
# emu = MatterPowerEmulator(variant="W")  # GokuNEmu-W
# emu = MatterPowerEmulator(variant="N")  # GokuNEmu-N (Goku-N parameter box only)

k, Pk = emu.get_matter_power(Om=0.3, Ob=0.05, hubble=0.7, As=2.1e-9, ns=0.96,
                             w0=-1.0, wa=0.0, mnu=0.06, Neff=3.044, alphas=0.0,
                             redshifts=np.array([0.0, 1.0]))
```

GokuNEmu and GokuNEmu-W cover the Goku-W parameter box below; GokuNEmu-N covers the narrower Goku-N box (`gokunemu/input_limits-N.txt`). A warning is issued for inputs outside the box of the loaded emulator.

## Training data
The data used as the training set for the emulator are available at https://github.com/astro-YYH/T2N-MusE.

---

## Citation

If you use **GokuNEmu**, please cite:

- The main GokuNEmu paper: https://arxiv.org/abs/2507.07177  
- The Goku simulations (optional): https://arxiv.org/abs/2501.06296  
- The T2N-MusE emulation method (optional): https://arxiv.org/abs/2507.07184

---

## License

This project is licensed under the **MIT License**.
