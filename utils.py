from typing import Tuple, Union, Annotated, Optional
from time import time
import os

import numpy as np
import matplotlib as mpl
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.stats import norm, kstest
from caskade import Module, Param, forward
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


def meshgrid(
    pixelscale, nx, ny=None, device=None, dtype=torch.float32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates a 2D meshgrid based on the provided pixelscale and dimensions.

    Copied from `caustics.utils.meshgrid`.

    Parameters
    ----------
    pixelscale: float
        The scale of the meshgrid in each dimension.
    nx: int
        The number of grid points along the x-axis.
    ny: int
        The number of grid points along the y-axis.
    device: torch.device, optional
        The device on which to create the tensor. Defaults to None.
    dtype: torch.dtype, optional
        The desired data type of the tensor. Defaults to torch.float32.

    Returns
    -------
    Tuple: [Tensor, Tensor]
        The generated meshgrid as a tuple of Tensors.
    """
    if ny is None:
        ny = nx
    xs = torch.linspace(-1, 1, nx, device=device, dtype=dtype) * pixelscale * (nx - 1) / 2  # fmt: skip
    ys = torch.linspace(-1, 1, ny, device=device, dtype=dtype) * pixelscale * (ny - 1) / 2  # fmt: skip
    return torch.meshgrid([xs, ys], indexing="xy")


def interp2d(
    im: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """
    Interpolates a 2D image at specified coordinates. Similar to
    `torch.nn.functional.grid_sample` with `align_corners=False`.

    Parameters
    ----------
    im: Tensor
        A 2D tensor representing the image.
    x: Tensor
        A 0D or 1D tensor of x coordinates at which to interpolate.
    y: Tensor
        A 0D or 1D tensor of y coordinates at which to interpolate.

    Returns
    -------
    Tensor
        Tensor with the same shape as `x` and `y` containing the interpolated
        values.
    """

    idxs_out_of_bounds = (y < -1) | (y > 1) | (x < -1) | (x > 1)

    # Convert coordinates to pixel indices
    h, w = im.shape
    x = 0.5 * ((x + 1) * w - 1)
    y = 0.5 * ((y + 1) * h - 1)

    x0 = x.floor().long()
    y0 = y.floor().long()
    x1 = x0 + 1
    y1 = y0 + 1
    x0 = x0.clamp(0, w - 2)
    x1 = x1.clamp(1, w - 1)
    y0 = y0.clamp(0, h - 2)
    y1 = y1.clamp(1, h - 1)

    fa = im[y0, x0]
    fb = im[y1, x0]
    fc = im[y0, x1]
    fd = im[y1, x1]

    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)

    result = fa * wa + fb * wb + fc * wc + fd * wd

    result = torch.where(idxs_out_of_bounds, torch.zeros_like(result), result)

    return result


class Pixelated(Module):
    """
    ``Pixelated`` represents the brightness profile of source
    with a pixelated grid of intensity values.

    Adapted from `caustics.Pixelated`.

    Attributes
    ----------
    x0 : Tensor, optional
        The x-coordinate of the source image's center.

       *Unit: arcsec*

    y0 : Tensor, optional
        The y-coordinate of the source image's center.

        *Unit: arcsec*

    image : Tensor, optional
        The source image from which brightness values will be interpolated.

        *Unit: flux*

    pixelscale : Tensor, optional
        The pixelscale of the source image in the lens plane.

        *Unit: arcsec/pixel*

    shape : Tuple of ints, optional
        The shape of the source image.

    """

    def __init__(
        self,
        image: Annotated[
            Optional[torch.Tensor],
            "The source image from which brightness values will be interpolated.",
            True,
        ] = None,
        x0: Annotated[
            Optional[Union[torch.Tensor, float]],
            "The x-coordinate of the source image's center.",
            True,
        ] = None,
        y0: Annotated[
            Optional[Union[torch.Tensor, float]],
            "The y-coordinate of the source image's center.",
            True,
        ] = None,
        pixelscale: Annotated[
            Optional[Union[torch.Tensor, float]],
            "The pixelscale of the source image in the lens plane",
            True,
            "arcsec/pixel",
        ] = None,
        shape: Annotated[Optional[tuple[int, ...]], "The shape of the source image."] = None,
        name=None,
    ):
        if image is not None and image.ndim not in [2, 3]:
            raise ValueError(
                f"image must be 2D or 3D (channels first). Received a {image.ndim}D tensor)"
            )
        elif shape is not None and len(shape) not in [2, 3]:
            raise ValueError(f"shape must be specify 2D or 3D tensors. Received shape={shape}")
        super().__init__(name=name)
        self.x0 = Param("x0", x0, units="arcsec")
        self.y0 = Param("y0", y0, units="arcsec")
        self.image = Param("image", image, shape, units="flux")
        self.pixelscale = Param("pixelscale", pixelscale, units="arcsec/pixel", valid=(0, None))

    @forward
    def brightness(
        self,
        x,
        y,
        x0: Annotated[torch.Tensor, "Param"],
        y0: Annotated[torch.Tensor, "Param"],
        image: Annotated[torch.Tensor, "Param"],
        pixelscale: Annotated[torch.Tensor, "Param"],
    ):
        """
        Implements the `brightness` method for `Pixelated`.
        The brightness at a given point is determined
        by interpolating values from the source image.

        Parameters
        ----------
        x : Tensor
            The x-coordinate(s) at which to calculate the source brightness.
            This could be a single value or a tensor of values.

            *Unit: arcsec*

        y : Tensor
            The y-coordinate(s) at which to calculate the source brightness.
            This could be a single value or a tensor of values.

            *Unit: arcsec*

        Returns
        -------
        Tensor
            The brightness of the source at the given coordinate(s).

            *Unit: flux*

        """
        fov_x = pixelscale * image.shape[1]
        fov_y = pixelscale * image.shape[0]
        return interp2d(
            image,
            (x - x0).view(-1) / fov_x * 2,
            (y - y0).view(-1) / fov_y * 2,
        ).reshape(x.shape)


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
