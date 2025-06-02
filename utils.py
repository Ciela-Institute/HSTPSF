from time import time
import os

import numpy as np
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.stats import norm, kstest


from scipy.signal import convolve2d

try:
    from score_models import EnergyModel, NullNet, JointScoreModel
except:
    print("unable to load score_models")

try:
    import torch

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DTYPE = torch.float64
except:
    print("unable to load torch")

cmap_bi = mpl.colormaps.get_cmap("seismic")
cmap_bi.set_bad(color="yellow")
cmap_grey = mpl.colormaps.get_cmap("gray")
cmap_grey.set_bad(color="yellow")
cmap_cool = mpl.colormaps.get_cmap("inferno")
cmap_cool.set_bad(color="yellow")


def plot_model(data, var, mask, model, sample, save_dir, name):
    H, W = data.shape
    fig = plt.figure(figsize=(27, 5))
    gs = GridSpec(1, 18, figure=fig)
    tempdata = data.copy()
    tempdata[mask] = np.nan
    residuals = (tempdata - model) / np.sqrt(var)
    log_like = -0.5 * np.sum((~mask) * residuals**2)

    ax0 = fig.add_subplot(gs[0, 0:3])
    im = ax0.imshow(
        np.tanh(tempdata),
        origin="lower",
        cmap=cmap_grey,
        extent=(-1, 1, -1, 1),
    )
    ax0.axvline(0, color="red", linewidth=0.5, linestyle="--")
    ax0.axhline(0, color="red", linewidth=0.5, linestyle="--")
    ax0.axis("off")
    ax0.set_title(f"Data [tanh]")

    ax1 = fig.add_subplot(gs[0, 3:6])
    im = ax1.imshow(np.tanh(model), origin="lower", cmap=cmap_grey, extent=(-1, 1, -1, 1))
    ax1.axvline(0, color="red", linewidth=0.5, linestyle="--")
    ax1.axhline(0, color="red", linewidth=0.5, linestyle="--")
    ax1.axis("off")
    ax1.set_title("forward(Model) [tanh]")

    ax2 = fig.add_subplot(gs[0, 6:9])
    tempsample = sample / np.nanmax(sample)
    tempsample[tempsample <= 0] = np.nan
    im = ax2.imshow(
        tempsample,
        origin="lower",
        cmap=cmap_grey,
        extent=(-1, 1, -1, 1),
        norm=LogNorm(vmin=1e-5, vmax=1),
    )
    ax2.axis("off")
    ax2.set_title("Model [log]")

    ax3 = fig.add_subplot(gs[0, 9])
    fig.colorbar(im, cax=ax3, use_gridspec=True, orientation="vertical")
    ax3.set_position(
        [
            ax3.get_position().x0,  # Move left bound inwards
            ax3.get_position().y0,  # Keep vertical position
            ax3.get_position().width * 0.5,  # Reduce width
            ax3.get_position().height * 0.95,  # Keep height
        ]
    )

    ax4 = fig.add_subplot(gs[0, 10:13])
    im = ax4.imshow(residuals, origin="lower", cmap=cmap_bi, extent=(-1, 1, -1, 1), vmin=-5, vmax=5)
    ax4.axvline(0, color="red", linewidth=0.5, linestyle="--")
    ax4.axhline(0, color="red", linewidth=0.5, linestyle="--")
    ax4.axis("off")
    ax4.set_title("Residual (data - model)/std")

    ax5 = fig.add_subplot(gs[0, 13])
    fig.colorbar(im, cax=ax5, use_gridspec=True, orientation="vertical")
    ax5.set_position(
        [
            ax5.get_position().x0,  # Move left bound inwards
            ax5.get_position().y0,  # Keep vertical position
            ax5.get_position().width * 0.5,  # Reduce width
            ax5.get_position().height * 0.95,  # Keep height
        ]
    )

    ax6 = fig.add_subplot(gs[0, 14:17])
    hist, bins = np.histogram(
        np.clip(residuals[~mask], -4.99, 4.99),
        bins=50,
        density=True,
        range=(-5, 5),
    )
    ax6.step((bins[:-1] + bins[1:]) / 2, hist, where="mid", color="purple", linewidth=2)
    ax6.plot(bins, norm.pdf(bins), color="k", linestyle="--")
    ax6.set_xlim([-5, 5])
    ax6.set_ylim([0, None])
    ax6.set_yticks([])
    pval = kstest(residuals[~mask], "norm").pvalue
    ax6.set_title(f"Residual histogram (p: {pval:.1e})")

    plt.savefig(os.path.join(save_dir, f"psf_model_{name}.png"), bbox_inches="tight")
    plt.close()


def skycoord_in_image(skycoord, wcs, image_shape):
    """
    Check whether a SkyCoord is within the bounds of an image.

    Parameters
    ----------
    skycoord : astropy.coordinates.SkyCoord
        The sky coordinate to check.
    wcs : astropy.wcs.WCS
        The WCS transformation of the image.
    image_shape : tuple
        Shape of the image array as (ny, nx).

    Returns
    -------
    in_image : bool
        True if the coordinate is within the image bounds, False otherwise.
    """
    # Convert sky coordinate to pixel coordinates (origin=0 → Python convention)
    x, y = wcs.world_to_pixel(skycoord)

    # Image shape is (ny, nx), i.e., (height, width)
    ny, nx = image_shape

    # Check if pixel coordinates fall within the image bounds
    in_bounds = (0 <= x < nx) and (0 <= y < ny)
    return in_bounds


def center_img(img, mask=None):
    assert len(img.shape) == 2
    amax = np.argmax(img) if mask is None else np.argmax(img * (~mask))
    index = np.unravel_index(amax, img.shape)
    center = (np.array(img.shape) // 2).astype(int)
    roll = center - index
    img = np.roll(img, tuple(roll), (0, 1))
    return img, roll


def build_psf_score_model(psf_prior, log_likelihood, fwd_model, x_shape, prior_mean):
    sde = psf_prior.sde

    # Likelihood model
    ###################################################
    class Likelihood(EnergyModel):
        def __init__(self, sde, log_likelihood, AAT, **kwargs):
            super().__init__(
                net=NullNet(isenergy=True), sde=sde, path=None, checkpoint=None, **kwargs
            )
            self.log_likelihood = log_likelihood
            self.AAT = AAT

        def energy(self, t, x, *args, **kwargs):
            return -self.log_likelihood(
                [x.squeeze() * prior_mean],
                anneal=self.AAT * self.sde.sigma(t[0]) ** 2,
            )

    # AAT by sample
    start = time()
    # samples = []
    # for _ in range(1000):
    #     x = torch.randn(*x_shape, device=DEVICE, dtype=DTYPE)
    #     samples.append(fwd_model([x]))
    # samples = torch.stack(samples, dim=0)
    # AAT = torch.var(samples, dim=0)

    # AAT by gradient
    with torch.no_grad():
        jacobian = torch.func.jacrev(lambda a: fwd_model([a.squeeze() * prior_mean]))(
            torch.ones(*x_shape, device=DEVICE, dtype=DTYPE)
        ).squeeze(0)
        AAT = torch.sum(jacobian**2, dim=(-2, -1))
        print("AAT time", time() - start)
        print("AAT", AAT.mean().item(), AAT.std().item())

    likelihood_model = Likelihood(sde, log_likelihood, AAT)

    # Posterior model
    posterior_model = JointScoreModel(
        models=[psf_prior, likelihood_model],
        x_shapes=((1,) + x_shape,),
        model_uses=[(0,), (0,)],
    )

    return posterior_model


def expand_cr_mask(mask, n_neighbors=1, dilation=1):
    neighbormask = mask.copy().astype(np.float64)

    # Remove columns
    neighbormask[np.all(neighbormask, axis=-2, keepdims=True).repeat(mask.shape[-2], axis=-2)] = 0

    # Identify pixels with neighbors
    neighbormask = convolve2d(neighbormask, np.ones((3, 3)), mode="same")
    neighbormask = neighbormask > (n_neighbors + 0.1)

    # Dilate the mask
    kernelsize = 2 * dilation + 1
    neighbormask = convolve2d(neighbormask, np.ones((kernelsize, kernelsize)), mode="same")
    neighbormask = neighbormask > 0.5

    # Apply to the original mask
    mask[neighbormask] = True
    return mask.astype(bool)


def mask_bad_regions(residuals, mask, n_neighbors=7, dilation=2, bad_sigma=2.0):
    # mask known bad pixels
    residuals = (~mask) * np.abs(residuals)

    # mask out center
    h, w = residuals.shape
    residuals[int(h // 2.7) : -int(h // 2.7), int(w // 2.7) : -int(w // 2.7)] = 0.0

    # identify high residuals
    neighbors = np.where(residuals > bad_sigma, 1.0, 0.0)
    neighbors = convolve2d(neighbors, np.ones((3, 3)), mode="same")
    neighbors = neighbors >= n_neighbors

    # Identify regions of bad residuals
    badres = convolve2d(residuals, np.ones((3, 3)), mode="same")
    badres = badres > (n_neighbors * bad_sigma * 5)

    # combine the two checks
    badmask = badres | neighbors
    count_bad = np.sum(badmask)

    # Dilate the mask
    kernelsize = 2 * dilation + 1
    badmask = convolve2d(badmask, np.ones((kernelsize, kernelsize)), mode="same")
    badmask = badmask > 0.5
    count_all = np.sum(badmask)

    print(f"Found {count_bad} bad pixels to mask, dilated to {count_all} pixels")

    return badmask.astype(bool)
