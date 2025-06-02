from time import time
import os

import numpy as np

try:
    from score_models import ScoreModel
except:
    print("unable to load score models")
import torch
from scipy.optimize import minimize

from stack import Cutout
from utils import (
    build_psf_score_model,
    DEVICE,
    DTYPE,
    center_img,
    expand_cr_mask,
    mask_bad_regions,
    plot_model,
)


def _optimize_positions(system, save_dir, name, fit_sky=True):
    start = time()
    system.starf_mode = "exact"
    system.to_static(local_only=False)
    system.to(dtype=DTYPE, device=DEVICE)
    system.center.to_dynamic()
    if fit_sky:
        system.sky.to_dynamic()
    res = minimize(
        lambda x: -system.log_likelihood(torch.tensor(x, dtype=DTYPE, device=DEVICE)).item(),
        x0=system.build_params_array().detach().cpu().numpy(),
        method="Nelder-Mead",
    )
    system.fill_dynamic_values(torch.tensor(res.x, dtype=DTYPE, device=DEVICE))
    system.to_static()
    print(f"{system.name} Optimization success", res.success)
    plot_model(
        system.data.detach().cpu().numpy(),
        system.variance.detach().cpu().numpy(),
        system.mask.detach().cpu().numpy(),
        system.sample().detach().cpu().numpy(),
        system.psf.image.value.detach().cpu().numpy(),
        save_dir,
        name,
    )
    print(f"Position fitting log likelihood: {system.log_likelihood().item():.2e}")
    print("position time", time() - start)


def _sample_psf(system, psfmodel, B, corrector_steps, save_dir, name, steps=2048):
    start = time()
    system.starf_mode = "param"
    system.to_static(local_only=False)
    system.to(dtype=DTYPE, device=DEVICE)

    print("Now sampling psf for", system.name)
    system.starf = system.exact_starf()
    system.psf.image.to_dynamic()
    system.to(dtype=DTYPE, device=DEVICE)
    posteriormodel = build_psf_score_model(
        psfmodel,
        system.log_likelihood,
        system.sample,
        system.psf.image.shape,
        prior_mean=system.meta.prior_mean,
    )
    psf_image = posteriormodel.sample(
        shape=(B, np.prod(system.psf.image.shape)),
        steps=steps,
        progress_bar=False,
        corrector_steps=corrector_steps,
        solver="HeunSDESolverAdaptive",
        max_dt=1.0 / steps,
    ).squeeze()
    psf_image = psf_image.reshape(B, *system.psf.image.shape) * system.meta.prior_mean
    system.psf.image.meta.posterior_samples = psf_image
    system.psf.image = psf_image[0]

    plot_model(
        system.data.detach().cpu().numpy(),
        system.variance.detach().cpu().numpy(),
        system.mask.detach().cpu().numpy(),
        system.sample().detach().cpu().numpy(),
        system.psf.image.value.detach().cpu().numpy(),
        save_dir,
        name,
    )
    print(f"PSF sampling log likelihood: {system.log_likelihood().item():.2e}")
    print("psf sample time", time() - start)

    system.psf.image = system.psf.image.meta.posterior_samples.squeeze()
    del system.psf.image.meta.posterior_samples


def sample_cutout_posteriors(data, mask, err, sky, exposure_time, save_dir):

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Load the PSF prior
    ###############################################################
    prior_mean = np.load("F814W_prior/prior_mean.npy")
    prior_mean = torch.tensor(prior_mean, dtype=DTYPE, device=DEVICE).squeeze()
    psf_upsample = 4
    psf_size = prior_mean.shape[-1]
    psfmodel = ScoreModel(checkpoints_directory="F814W_prior", device=DEVICE)

    # Load the data
    ###############################################################
    H, W = data.shape
    mask = np.array(mask, dtype=bool)  # (stars, H, W)

    # Globally subtract sky
    data = (data - sky) / exposure_time
    sky = np.zeros_like(sky)
    var = err**2 / exposure_time**2

    # Remove all nans/infs
    mask[~np.isfinite(data)] = True

    # Make cosmic ray masks larger
    mask = expand_cr_mask(mask)

    # mask bright pixels which are non-linear
    mask[data > (3e4 / exposure_time)] = True

    # set masked data values to crazy numbers to make sure I notice if they leak in
    data[mask] = 100000
    var[mask] = 1e-5

    # Make initial PSF
    ###############################################################
    XX, YY = np.meshgrid(np.linspace(-16, 16, psf_size), np.linspace(-16, 16, psf_size))
    RR = np.sqrt(XX**2 + YY**2)
    start = time()
    psf_init = np.exp(-0.5 * (RR / 1.5) ** 2)
    psf_init = psf_init / psf_init.max()

    # Build cutout simulator
    ###############################################################
    system = Cutout(
        data=data,
        mask=mask,
        variance=var,
        upsample=16,
        psf=psf_init,
        center=np.zeros(2),
        sky=sky,
        name=f"cutout",
        starf_mode="exact",
        psf_upsample=psf_upsample,
    )

    system.meta.prior_mean = torch.clamp(prior_mean, min=1e-3, max=None)
    system.variance_scale = 1.0
    system.to_static(local_only=False)
    system.to(dtype=DTYPE, device=DEVICE)

    print(system)
    system.graphviz(saveto=os.path.join(save_dir, "model_graph.png"))
    print("setup time", time() - start)

    # Optimize star position (gaussian psf)
    ###############################################################
    print("Optimizing star position (gaussian psf)")
    _optimize_positions(system, save_dir, "init_gauss", fit_sky=False)

    # Optimize star position (prior psf)
    ###############################################################
    print("Optimizing star position (mean prior psf)")
    system.psf.image = prior_mean.abs() / prior_mean.abs().max()
    _optimize_positions(system, save_dir, "init_prior")
    bad_regions = mask_bad_regions(
        system.residuals().detach().cpu().numpy(),
        system._mask.detach().cpu().numpy(),
        bad_sigma=5.0,
    )
    system.meta.bad_obj_mask = torch.tensor(bad_regions, dtype=torch.bool, device=DEVICE)

    # Sample PSF fit nuisance parameters
    ###############################################################
    start = time()
    ngibbs = 3

    for g in range(ngibbs):
        if g == 0:  # anneal on first gibbs step
            system.anneal = torch.median(system.variance) * 4
            system.variance_scale = 2.0
            system.center_mask = True
        _sample_psf(
            system,
            psfmodel,
            B=1,
            corrector_steps=0 if g < 2 else 1,
            save_dir=save_dir,
            name=f"psf_gibbs_{g}",
        )
        if g == 0:
            system.anneal = 0.0
            system.variance_scale = 1.0
            system.center_mask = False

        # Mask bad regions of image
        bad_regions = mask_bad_regions(
            system.residuals().detach().cpu().numpy(), system._mask.detach().cpu().numpy()
        )
        system.meta.bad_obj_mask = torch.tensor(bad_regions, dtype=torch.bool, device=DEVICE)
        # center and abs the psf
        system.psf.image = np.clip(
            center_img(
                (system.psf.image.value / torch.max(system.psf.image.value)).detach().cpu().numpy()
            )[0],
            a_min=1e-5,
            a_max=None,
        )

        _optimize_positions(system, save_dir, f"pos_gibbs_{g}")

        system.save_state(os.path.join(save_dir, f"psf_samples_gibbs_{g}.h5"), appendable=True)

    # Final run of multiple posterior samples
    #####################################################################
    print("Final psoterior sample run")
    _sample_psf(
        system,
        psfmodel,
        B=32,
        corrector_steps=2,
        save_dir=save_dir,
        name="final",
        steps=4096,
    )
    system.save_state(os.path.join(save_dir, f"psf_posterior_samples_final.h5"))
    print("Done saving samples")


if __name__ == "__main__":
    D = np.load("demo_data.npz")
    sample_cutout_posteriors(
        data=D["data"],
        mask=D["mask"],
        err=D["err"],
        sky=D["sky"],
        exposure_time=D["exposure_time"],
        save_dir="psf_posterior_samples",
    )
