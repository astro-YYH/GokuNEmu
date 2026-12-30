# GokuNEmu: A Neural Network Emulator Based on the Goku Simulation Suite

**GokuNEmu** is a neural network (NN) emulator for the nonlinear matter power spectrum, trained on simulations from the **Goku** suite using the [T2N-MusE](https://github.com/astro-YYH/T2N-MusE) emulation technique.

The nonlinear matter power spectrum describes how matter clusters across cosmic scales and is a key link between cosmological models and observations of large-scale structure and gravitational lensing. GokuNEmu provides fast predictions across a broad cosmological parameter space—including models with dynamical dark energy and massive neutrinos—so users can explore and constrain cosmology without running a new, computationally expensive $N$-body simulation for every parameter choice. **A single-cosmology evaluation takes approximately 1 millisecond** (see the [speed benchmark](examples/speed_benchmark.ipynb)); in the independent timing by [Tanaka et al. (2026, table 8)](https://arxiv.org/abs/2605.28596), GokuNEmu (version 0.1.10) was the fastest of the twelve emulators and fitting formulas compared.

> **Post-publication update:** By default, the package now loads **GokuNEmu**, the emulator trained on the Goku-W and Goku-N data together, as in the paper. **GokuNEmu-W** (trained on Goku-W only) and **GokuNEmu-N** (trained on Goku-N only) are loaded only when requested with `variant="W"` or `variant="N"` (see [Usage](#usage)). All three were retrained on training data corrected for an initial-condition artifact in the Goku simulations ([T2N-MusE commit `28157e7`](https://github.com/astro-YYH/T2N-MusE/commit/28157e7); see `data/IC_CORRECTIONS.md` there), using the updated, more robust T2N-MusE methods as of [commit `49acdc1`](https://github.com/astro-YYH/T2N-MusE/commit/49acdc1514e838bc41e6bed48856a4a7e2371155). The L1-L2 transition uses sigmoid sharpness 3 for GokuNEmu, 4 for GokuNEmu-W and 6 for GokuNEmu-N. The training power spectra were regenerated with `pmesh` on higher-resolution grids, improving their accuracy at the smallest scales (highest $k$) by reducing aliasing effects. In addition, inference was accelerated to approximately 1 millisecond per single-cosmology evaluation.

### Updated leave-one-out validation

![Updated leave-one-out cross-validation errors for GokuNEmu, GokuNEmu-W and GokuNEmu-N](docs/images/updated_LOOCV.png)

*Leave-one-out cross-validation fractional mean absolute errors of the retrained emulators, shown across scale and redshift in the same format as the paper. Left: GokuNEmu on the Goku-W (top) and Goku-N (bottom) high-fidelity test sets. Right: GokuNEmu-W (top) and GokuNEmu-N (bottom) on their own test sets. Lines show the mean over the held-out cosmologies and bands their range; the gray band marks the 1% error region.*

### Updated comparison with Dark Emulator 2

![Ratios of GokuNEmu 0.1.10 and 0.3.0 to Dark Emulator 2 for 500 cosmologies at z = 0](docs/images/dark_emulator2_comparison.png)

*Ratio of GokuNEmu to Dark Emulator 2 for the nonlinear (top) and linear (bottom) total-matter power spectrum at $z=0$, for 500 flat $w_0w_a$CDM $+\sum m_\nu$ cosmologies drawn from the parameter volume supported by both emulators. Left: release 0.1.10, the release available when [Tanaka et al. (2026)](https://arxiv.org/abs/2605.28596) made their comparison; right: 0.3.0. Colors give $\sum m_\nu$, black lines the median and dashed lines $\pm1\%$.*

Tanaka et al. (2026) compared GokuNEmu with their Dark Emulator 2 (their figure 24). We repeat that comparison for the retrained emulator, using the sampler, parameter conversion and validity cuts of their comparison notebooks, with Dark Emulator 2 1.2.1, $N_\mathrm{eff}=3.044$ and $\alpha_s=0$. Dark Emulator 2 uses three degenerate neutrinos, whereas GokuNEmu was trained on simulations with the normal mass ordering. The script is [`docs/comparisons/compare_dark_emulator2.py`](docs/comparisons/compare_dark_emulator2.py); the numbers below are in [`dark_emulator2_summary.json`](docs/comparisons/dark_emulator2_summary.json), where the deviation of a cosmology is its largest $|P_\mathrm{GokuNEmu}/P_\mathrm{DE2}-1|$ within a $k$ band.

- **Nonlinear spectra.** For $k\le3\,h\,\mathrm{Mpc}^{-1}$ and $0\le z\le1$, GokuNEmu 0.3.0 and Dark Emulator 2 agree to about 2%: in each $k$ band the deviations have a median of 1.2–2.0% and a 95th percentile of at most 3.1% (0.1.10: 1.2–2.0% and 3.3%). At $3\le k\le10\,h\,\mathrm{Mpc}^{-1}$ the 95th percentile stays below 4.2% at $z=0.5$ and 1 but grows to 12% at $z=0$ (10.5% with 0.1.10).
- **Large scales.** Below $k\approx0.1\,h\,\mathrm{Mpc}^{-1}$, percent-level features are common to all cosmologies. They are consistent with residual sample variance in the Goku training simulations, which all share one random seed.
- **Linear spectra.** The median deviation is below 1% in every band, and the 95th percentile reaches 1.9% around the BAO wiggles. The ratio rises with $\sum m_\nu$ by 2.2–2.7% per eV at $k\approx0.1$–$0.3\,h\,\mathrm{Mpc}^{-1}$ (1.9–2.3% for 0.1.10), and the nonlinear ratio of 0.3.0 shows a similar trend. The ratio of the nonlinear boosts $P_\mathrm{NL}/P_\mathrm{lin}$ varies with $\sum m_\nu$ by at most 1.9% per eV in both releases, below 1% across the sampled range $0\le\sum m_\nu\le0.5$ eV. The trend therefore arises mainly at the level of the linear spectra; Tanaka et al. suggest the different neutrino mass orderings as one contributor.
- **Effect of the retraining.** Relative to 0.1.10, 0.3.0 lowers the predictions for $\sum m_\nu<0.06$ eV by 0.5–1.0% (median at $z=0$, $0.03\le k\le3\,h\,\mathrm{Mpc}^{-1}$) and changes those for $\sum m_\nu>0.3$ eV by less than 0.5%. These shifts are smaller than the differences between the two emulators, so the comparison changes little.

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

The Goku design also imposes $w_0+w_a<-0.2$. GokuNEmu-N covers the narrower **Goku-N** box listed in [`gokunemu/input_limits-N.txt`](gokunemu/input_limits-N.txt).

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

`get_matter_power` returns `k` in $h\,\mathrm{Mpc}^{-1}$ (from about 0.006 to 11) and `Pk` in $(h^{-1}\mathrm{Mpc})^3$, with shape `(n_cosmologies, n_redshifts, n_k)`. Several cosmologies can be passed at once as an array `cosmo_params` of shape `(n, 10)`, with the parameters in the order listed [above](#cosmological-parameter-space). The emulator covers $0\le z\le3$; other redshifts are extrapolated. `get_matter_power_lin` takes the same arguments and returns the linear matter power spectrum for $0.001<k\le100\,h\,\mathrm{Mpc}^{-1}$, from GokuNEmu's linear emulator, trained on CLASS spectra and shared by all variants.

GokuNEmu and GokuNEmu-W cover the Goku-W parameter box listed [above](#cosmological-parameter-space); GokuNEmu-N covers the narrower Goku-N box. `get_matter_power` warns for inputs outside the box of the loaded emulator; neither method checks $w_0+w_a<-0.2$.

## Training data
The data used as the training set for the emulator are available at https://github.com/astro-YYH/T2N-MusE.

---

## Citation

If you use **GokuNEmu**, please cite:

- The main GokuNEmu paper: Yang et al., [Phys. Rev. Lett. 136, 061001 (2026)](https://doi.org/10.1103/8yzy-t59w), [arXiv:2507.07177](https://arxiv.org/abs/2507.07177)
- The Goku simulations (optional): Yang et al., [Phys. Rev. D 111, 083529 (2025)](https://doi.org/10.1103/PhysRevD.111.083529), [arXiv:2501.06296](https://arxiv.org/abs/2501.06296)
- The T2N-MusE emulation method (optional): Yang et al., [Phys. Rev. D 113, 043508 (2026)](https://doi.org/10.1103/cqrc-k8wq), [arXiv:2507.07184](https://arxiv.org/abs/2507.07184)

---

## License

This project is licensed under the **MIT License**.
