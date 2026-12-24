# import sys
import numpy as np
from .mfbox import gokunet_df_ratio
from importlib.resources import files
import warnings

def sigmoid_ramp(x, x_start, x_end, sharpness=10):
    """Smooth transition from 0 to 1 over [x_start, x_end] using a sigmoid."""
    x_mid = 0.5 * (x_start + x_end)
    scale = sharpness / (x_end - x_start)
    return 1 / (1 + np.exp(-scale * (x - x_mid)))

def blend_predictions(Pk1_com, Pk2_com, weights):
    return Pk1_com * (1 - weights) + Pk2_com * weights


def _interpolate_redshifts(z_bins, values, redshifts):
    """Linearly interpolate or extrapolate batched spectra along redshift."""
    redshifts = np.asarray(redshifts)
    indices = np.clip(
        np.searchsorted(z_bins, redshifts, side="right") - 1,
        0,
        len(z_bins) - 2,
    )
    fractions = (
        (redshifts - z_bins[indices])
        / (z_bins[indices + 1] - z_bins[indices])
    )
    lower = values[:, indices, :]
    return lower + (values[:, indices + 1, :] - lower) * np.expand_dims(
        fractions, axis=(0, -1)
    )


# Model variants: checkpoint prefix under models/, input-limits file and the
# L1-L2 sigmoid sharpness chosen by leave-one-out cross-validation.
VARIANTS = {
    "combined": {"prefix": "", "bounds": "W", "sharpness": 3},  # GokuNEmu (W + N data)
    "W": {"prefix": "W_", "bounds": "W", "sharpness": 4},       # GokuNEmu-W
    "N": {"prefix": "N_", "bounds": "N", "sharpness": 6},       # GokuNEmu-N
}


def _normalize_variant(variant):
    """Map user spellings such as 'GokuNEmu-N' or 'n' to a VARIANTS key."""
    name = str(variant).strip()
    if name.lower().startswith("gokunemu"):
        name = name[len("gokunemu"):].lstrip("-_ ")
    name = name or "combined"
    key = "combined" if name.lower() == "combined" else name.upper()
    if key not in VARIANTS:
        raise ValueError(
            f"Unknown variant {variant!r}; choose 'combined' (default), 'W' or 'N'"
        )
    return key


class MatterPowerEmulator:
    """
    Emulator class to predict the matter power spectrum P(k, z).

    Parameters
    ----------
    device : str
        Torch device used for inference (default 'cpu').
    variant : str
        'combined' (default): GokuNEmu, trained on the Goku-W and Goku-N data together.
        'W': GokuNEmu-W, trained on Goku-W only.
        'N': GokuNEmu-N, trained on Goku-N only (narrow parameter box).
    """

    def __init__(self, device: str = 'cpu', variant: str = 'combined'):
        """
        Initialize emulator by loading neural network models and preparing redshift bins and stitching indices.
        """
        self.variant = _normalize_variant(variant)
        config = VARIANTS[self.variant]

        # Redshift bin setup
        lna = np.linspace(0, -np.log(1 + 3), 30)
        zs_uniform = 1 / np.exp(lna) - 1
        zs_manual = np.array([0, 0.2, 0.5, 1, 2, 3])
        self.z_bins = np.unique(np.concatenate((zs_uniform, zs_manual)))

        # Nonlinear emulator: L1 (large scales) and L2 (small scales) paths
        prefix = config["prefix"]
        bounds_path = str(files("gokunemu").joinpath(f"input_limits-{config['bounds']}.txt"))
        self.bounds = np.loadtxt(bounds_path)
        self.emu1 = gokunet_df_ratio(
            path_LF=str(files("gokunemu").joinpath(f"models/{prefix}L1A/best_model.pth")),
            path_LHr=str(files("gokunemu").joinpath(f"models/{prefix}L1HAr/best_model.pth")),
            bounds_path=bounds_path,
            device=device
        )
        self.emu2 = gokunet_df_ratio(
            path_LF=str(files("gokunemu").joinpath(f"models/{prefix}L2/best_model.pth")),
            path_LHr=str(files("gokunemu").joinpath(f"models/{prefix}L2Hr/best_model.pth")),
            bounds_path=bounds_path,
            device=device
        )

        # L1/L2 stitching: sigmoid blend over the overlapping k range
        k1 = self.emu1.k
        k2 = self.emu2.k
        self.i_1_cut = np.where(k1 <= k2.min())[0][-1]
        self.i_2_cut = np.where(k2 > k1.max())[0][0]
        k_com = k1[self.i_1_cut:]
        self.k = np.concatenate((k1, k2[self.i_2_cut:]))
        self.weights = sigmoid_ramp(k_com, k_com[0], k_com[-1], sharpness=config["sharpness"])

        self.emu_lin = gokunet_df_ratio(
            path_LF=str(files("gokunemu").joinpath("models/W_L2_linear/best_model.pth")),
            bounds_path=str(files("gokunemu").joinpath("input_limits-W.txt")),
            device=device
        )

        # load P+F correction factor
        pf_correction_file = "pplusf_0195.npy"
        self.alpha_pf = np.load(str(files("gokunemu").joinpath(pf_correction_file)))

    def _warn_out_of_bounds(self, cosmo_params):
        """Warn when inputs lie outside the training box of the loaded variant."""
        outside = np.any(
            (cosmo_params < self.bounds[:, 0]) | (cosmo_params > self.bounds[:, 1]),
            axis=1,
        )
        if np.any(outside):
            name = "GokuNEmu" if self.variant == "combined" else f"GokuNEmu-{self.variant}"
            warnings.warn(
                f"{outside.sum()} of {len(outside)} input cosmologies lie outside the "
                f"{name} parameter box; predictions there are extrapolations.",
                stacklevel=3,
            )

    def _expand_params(self, cosmo_params, Om, Ob, hubble, As, ns, w0, wa, mnu, Neff, alphas):
        if cosmo_params is None:
            return np.array([[Om, Ob, hubble, As, ns, w0, wa, mnu, Neff, alphas]])
        return np.atleast_2d(cosmo_params)


    def get_matter_power(
        self,
        cosmo_params: np.ndarray = None,
        Om: float = 0.3,
        Ob: float = 0.05,
        hubble: float = 0.7,
        As: float = 2.1e-9,
        ns: float = 0.96,
        w0: float = -1.0,
        wa: float = 0.0,
        mnu: float = 0.06,
        Neff: float = 3.044,
        alphas: float = 0.0,
        redshifts: np.ndarray = np.array([0.])
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Predicts the matter power spectrum for given cosmological parameters and redshifts.
        Uses precomputed kAB and stitching indices to speed up repeated inference.

        Returns:
        - kAB: Combined k-array
        - Pk_obj: Array of P(k, z) predictions, shape (n_samples, len(redshifts), len(kAB))
        """
        # Expand cosmological parameters to 2D array if needed
        cosmo_params = self._expand_params(cosmo_params, Om, Ob, hubble, As, ns, w0, wa, mnu, Neff, alphas)
        self._warn_out_of_bounds(cosmo_params)

        # Predict the L1 and L2 spectra on the full redshift grid and blend them
        _, Pk1 = self.emu1.predict(cosmo_params)
        _, Pk2 = self.emu2.predict(cosmo_params)
        Pk_blend = blend_predictions(
            Pk1[:, :, self.i_1_cut:], Pk2[:, :, :self.i_2_cut], self.weights
        )
        Pk = np.concatenate(
            (Pk1[:, :, :self.i_1_cut], Pk_blend, Pk2[:, :, self.i_2_cut:]), axis=2
        )

        # apply P+F correction
        Pk *= self.alpha_pf

        # Interpolate log10 P(k) in redshift space to target redshifts
        log_Pk = np.log10(Pk)
        log_Pk_interp = _interpolate_redshifts(self.z_bins, log_Pk, redshifts)

        return self.k, 10 ** log_Pk_interp

    def get_matter_power_lin(
        self,
        cosmo_params: np.ndarray = None,
        Om: float = 0.3,
        Ob: float = 0.05,
        hubble: float = 0.7,
        As: float = 2.1e-9,
        ns: float = 0.96,
        w0: float = -1.0,
        wa: float = 0.0,
        mnu: float = 0.06,
        Neff: float = 3.044,
        alphas: float = 0.0,
        redshifts: np.ndarray = np.array([0.])
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Predicts the linear matter power spectrum for given cosmological parameters and redshifts.

        Returns:
        - k_lin: linear theory k-array
        - Pk_obj: Array of P(k, z) predictions, shape (n_samples, len(redshifts), len(k_lin))
        """
        # Expand cosmological parameters to 2D array if needed
        cosmo_params = self._expand_params(cosmo_params, Om, Ob, hubble, As, ns, w0, wa, mnu, Neff, alphas)

        # Predict full redshift grid
        k_lin, Pk = self.emu_lin.predict_LF(cosmo_params)

        # keep only k > 0.001 h/Mpc (large errors at very large scales)
        mask = k_lin > 0.001
        k_lin = k_lin[mask]
        Pk = Pk[:, :, mask]

        # Interpolate log10 P(k) in redshift space to target redshifts
        log_Pk = np.log10(Pk)
        log_Pk_interp = _interpolate_redshifts(self.z_bins, log_Pk, redshifts)

        return k_lin, 10 ** log_Pk_interp
