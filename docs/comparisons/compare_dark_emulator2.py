"""Compare GokuNEmu with Dark Emulator 2 in the setup of Tanaka et al. (2026, arXiv:2605.28596).

The cosmologies, parameter conversion and validity cut follow the GokuNEmu sections of the
Dark Emulator 2 notebooks `05a_compare_public_emulators_pk.ipynb` (nonlinear) and
`05c_comp_linear_pk.ipynb` (linear): flat w0waCDM+Mnu drawn from the volume supported by both
emulators, accepted only if Dark Emulator 2's own support check passes, with 0.040 <= Omega_b <=
0.055, N_eff = 3.044 and alpha_s = 0. Dark Emulator 2 uses three degenerate neutrinos; GokuNEmu
was trained on simulations with the normal mass ordering (one massive state below 0.06 eV).

Each stage runs in an environment that provides the package it needs, so that several GokuNEmu
versions can be compared on the same cosmologies:

    python compare_dark_emulator2.py sample --out DIR                 # needs dark_emulator2
    python compare_dark_emulator2.py goku   --out DIR --label 0.3.0   # needs that gokunemu version
    python compare_dark_emulator2.py plot   --out DIR --labels 0.1.10 0.3.0 --figure FIG

To evaluate an older release without installing it, unpack its wheel and put the directory on
PYTHONPATH for the `goku` stage.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

N_COSMO = 500        # as in Tanaka et al. (2026), figure 24
SEED = 10            # seed of the Dark Emulator 2 comparison notebook
REDSHIFTS = np.array([0.0, 0.5, 1.0])
KLIST = np.logspace(-2, 1, 201)
NEFF, ALPHA_S = 3.044, 0.0
PARAMS = ('Omega_m', 'omega_b', 'h0', 'As', 'ns', 'w0', 'wa', 'Mnu')


def to_goku(p):
    """GokuNEmu input row (Om, Ob, h, As, ns, w0, wa, mnu, Neff, alphas) for a Dark Emulator 2 dict."""
    return [p['Omega_m'], p['omega_b'] / p['h0'] ** 2, p['h0'], p['As'], p['ns'],
            p['w0'], p['wa'], p['Mnu'], NEFF, ALPHA_S]


def sample(out):
    """Draw the cosmologies with Dark Emulator 2's sampler and save its linear and nonlinear P(k)."""
    from dark_emulator2 import DarkEmulator2
    from dark_emulator2.__version__ import __version__ as de2_version

    random.seed(SEED)
    np.random.seed(SEED)
    emu = DarkEmulator2()
    range_dict = emu.param.get_preset_range_dict_pair('preset_de2', 'preset_goku')
    params, ntry = [], 0
    while len(params) < N_COSMO:
        ntry += 1
        p = emu.param.rand_param_cosmology(range_dict=range_dict, nu=True, w0=True, wa=True, K=False)
        if not emu.is_in_support(p):
            continue
        p['Omega_nu'] = p['Mnu'] / (93.14 * p['h0'] ** 2)
        emu.param.clear_As(p)
        emu.param.clear_lnAs(p)
        p['As'] = emu.get_As(p)
        if 'As' in range_dict and not range_dict['As'][0] <= p['As'] <= range_dict['As'][1]:
            continue
        if not 0.040 <= p['omega_b'] / p['h0'] ** 2 <= 0.055:
            continue
        params.append(p)
    nonlin, lin = [], []
    for p in params:
        k, y = emu.get_pk_total(p, zred=REDSHIFTS, klist=KLIST, method='emulator')
        kl, yl = emu.get_lin_pk_total(p, zred=REDSHIFTS, klist=KLIST, method='emulator')
        nonlin.append(y)
        lin.append(yl)
    np.savez(out / 'de2.npz', k=np.asarray(k), k_lin=np.asarray(kl), pk=np.asarray(nonlin),
             pk_lin=np.asarray(lin), z=REDSHIFTS,
             params=np.array([[p[key] for key in PARAMS] for p in params]),
             goku=np.array([to_goku(p) for p in params]))
    meta = dict(dark_emulator2=de2_version, n_cosmo=N_COSMO, seed=SEED, tries=ntry,
                redshifts=REDSHIFTS.tolist(), param_order=PARAMS)
    (out / 'de2.json').write_text(json.dumps(meta, indent=1))


def goku(out, label):
    """Evaluate the importable GokuNEmu version on the saved cosmologies."""
    import gokunemu
    from gokunemu import MatterPowerEmulator

    origin = str(Path(gokunemu.__file__).resolve().parent)
    if label not in origin:
        raise RuntimeError(f'gokunemu {label} requested, but {origin} was imported')
    cosmo = np.load(out / 'de2.npz')['goku']
    emu = MatterPowerEmulator()
    k, pk = emu.get_matter_power(cosmo, redshifts=REDSHIFTS)
    kl, pkl = emu.get_matter_power_lin(cosmo, redshifts=REDSHIFTS)
    np.savez(out / f'goku_{label}.npz', k=np.asarray(k), pk=np.asarray(pk),
             k_lin=np.asarray(kl), pk_lin=np.asarray(pkl), origin=origin)


def ratios(out, label, linear):
    """GokuNEmu / Dark Emulator 2 on GokuNEmu's k grid, shape (n_cosmo, n_z, n_k)."""
    de2 = np.load(out / 'de2.npz')
    gk = np.load(out / f'goku_{label}.npz')
    sfx = '_lin' if linear else ''
    kd, pd = de2['k' + sfx], de2['pk' + sfx]
    kt, pt = gk['k' + sfx], gk['pk' + sfx]
    keep = (kt >= kd.min()) & (kt <= kd.max())
    kt, pt = kt[keep], pt[..., keep]
    if not (np.all(pd > 0) and np.all(pt > 0)):
        raise ValueError(f'Non-positive power in {label} ({"linear" if linear else "nonlinear"})')
    ref = np.exp(np.stack([[np.interp(np.log(kt), np.log(kd), np.log(pd[i, j]))
                            for j in range(pd.shape[1])] for i in range(pd.shape[0])]))
    return kt, pt / ref


def summary(out, labels):
    """Median and 68%/95% ranges of |ratio - 1| in k bands, for each version, spectrum and z."""
    bands = [(0.01, 0.1), (0.1, 1.0), (1.0, 3.0), (3.0, 10.0)]
    res = {}
    for label in labels:
        for linear in (False, True):
            k, r = ratios(out, label, linear)
            for iz, z in enumerate(REDSHIFTS):
                for lo, hi in bands:
                    sel = (k >= lo) & (k <= hi)
                    if not sel.any():
                        continue
                    dev = np.abs(r[:, iz, sel] - 1).max(axis=1)
                    key = f'{label}/{"linear" if linear else "nonlinear"}/z={z:g}/k={lo:g}-{hi:g}'
                    res[key] = dict(median_max_abs=float(np.median(dev)),
                                    q68_max_abs=float(np.quantile(dev, 0.68)),
                                    q95_max_abs=float(np.quantile(dev, 0.95)),
                                    frac_within_1pc=float(np.mean(dev <= 0.01)),
                                    frac_within_2pc=float(np.mean(dev <= 0.02)))
    return res


def mnu_slopes(out, labels):
    """Linear-fit slope, per eV, of the ratio to Dark Emulator 2 against Mnu.

    Given for the nonlinear and linear spectra and for the ratio of nonlinear boosts P_NL/P_lin,
    which removes differences already present in the linear spectra.
    """
    mnu = np.load(out / 'de2.npz')['params'][:, PARAMS.index('Mnu')]
    res = {}
    for label in labels:
        k, rn = ratios(out, label, False)
        kl, rl = ratios(out, label, True)
        rl = np.stack([[np.interp(np.log(k), np.log(kl), rl[i, j]) for j in range(rl.shape[1])]
                       for i in range(rl.shape[0])])
        for name, r in (('nonlinear', rn), ('linear', rl), ('boost', rn / rl)):
            for iz, z in enumerate(REDSHIFTS):
                res[f'{label}/{name}/z={z:g}'] = {
                    f'k={k[j]:.3g}': float(np.polyfit(mnu, r[:, iz, j], 1)[0])
                    for j in (int(np.argmin(np.abs(k - kk))) for kk in (0.1, 0.3, 1.0, 3.0))}
    return res


def version_change(out, old, new, iz=0):
    """Median nonlinear P_new/P_old - 1 at z = REDSHIFTS[iz], for low and high neutrino masses."""
    mnu = np.load(out / 'de2.npz')['params'][:, PARAMS.index('Mnu')]
    a, b = np.load(out / f'goku_{old}.npz'), np.load(out / f'goku_{new}.npz')
    k, r = a['k'], b['pk'][:, iz] / a['pk'][:, iz]
    res = {}
    for kk in (0.03, 0.1, 0.3, 1.0, 3.0):
        j = np.argmin(np.abs(k - kk))
        res[f'k={k[j]:.3g}'] = {'all': float(np.median(r[:, j]) - 1),
                                'mnu<0.06': float(np.median(r[mnu < 0.06, j]) - 1),
                                'mnu>0.3': float(np.median(r[mnu > 0.3, j]) - 1)}
    return res


def plot(out, labels, figure, iz=0):
    """Ratios at one redshift: columns are GokuNEmu versions, rows nonlinear and linear P(k)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams['text.usetex'] = True
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['text.latex.preamble'] = r'\usepackage{newtxtext,newtxmath}'

    mnu = np.load(out / 'de2.npz')['params'][:, PARAMS.index('Mnu')]
    norm = mpl.colors.Normalize(vmin=0.0, vmax=max(0.5, mnu.max()))
    cmap = plt.cm.viridis
    nrows, ncols = 2, len(labels)
    fig, axs = plt.subplots(nrows, ncols, figsize=(3.3 * ncols + 0.6, 5.2), squeeze=False)
    fig.subplots_adjust(wspace=0.06, hspace=0.08)
    rows = [('nonlinear', False, (0.94, 1.06)), ('linear', True, (0.97, 1.03))]
    for row, (name, linear, ylim) in enumerate(rows):
        for col, label in enumerate(labels):
            ax = axs[row, col]
            k, r = ratios(out, label, linear)
            for i in np.argsort(mnu):
                ax.plot(k, r[i, iz], color=cmap(norm(mnu[i])), lw=0.5, alpha=0.5)
            ax.plot(k, np.median(r[:, iz], axis=0), color='k', lw=1.2)
            for y in (0.99, 1.01):
                ax.axhline(y, color='0.3', ls='--', lw=0.8)
            ax.axhline(1.0, color='0.3', lw=0.6)
            ax.set_xscale('log')
            ax.set_xlim(KLIST[0], KLIST[-1])
            ticks = [1e-2, 1e-1, 1e0, 1e1] if col == ncols - 1 else [1e-2, 1e-1, 1e0]
            ax.xaxis.set_major_locator(mpl.ticker.FixedLocator(ticks))
            ax.set_ylim(*ylim)
            ax.grid(ls=':')
            if row == 0:
                ax.set_title(rf'GokuNEmu {label}')
            if row == nrows - 1:
                ax.set_xlabel(r'$k\,[h\,\mathrm{Mpc}^{-1}]$')
            else:
                ax.set_xticklabels([])
            if col == 0:
                ax.set_ylabel(rf'$P^\mathrm{{{name}}}_\mathrm{{GokuNEmu}}/P^\mathrm{{{name}}}_\mathrm{{DE2}}$')
            else:
                ax.set_yticklabels([])
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axs, pad=0.02, fraction=0.03)
    cbar.set_label(r'$\sum m_\nu\,[\mathrm{eV}]$')
    for ext in ('.png', '.pdf'):
        fig.savefig(Path(figure).with_suffix(ext), bbox_inches='tight', dpi=150)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['sample', 'goku', 'plot'])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--label')
    ap.add_argument('--labels', nargs='+')
    ap.add_argument('--figure')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == 'sample':
        sample(a.out)
    elif a.stage == 'goku':
        goku(a.out, a.label)
    else:
        plot(a.out, a.labels, a.figure)
        res = dict(ratio_to_de2=summary(a.out, a.labels), mnu_slope_per_eV=mnu_slopes(a.out, a.labels))
        if len(a.labels) == 2:
            res[f'nonlinear_{a.labels[1]}_over_{a.labels[0]}_z0'] = version_change(a.out, *a.labels)
        (a.out / 'summary.json').write_text(json.dumps(res, indent=1))
