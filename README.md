# HSTPSF
Bayesian PSF posterior sampling for HST data

## How to use:

### Step 1: Install

Create a fresh virtual environment and then install the requirements for the
package found in `requirements.txt`. There's a good chance you can just run
this:

```bash
python3 -m venv newvenv
source newvenv/bin/activate
pip install -r requirements.txt
```

### Step 2: Collect data

You need to collect the relevant data from your HST FLT F814W image. This
includes a 32x32 cutout of: data ("SCI" extension), mask ("DQ" extension), and
err ("ERR" extension). You will also need an estimate of the sky level, which
you can just use the median of all pixel not flagged by the DQ image. You will
also need the exposure time, which you can get from the header. For most FLT
images it would look something like this:

```python
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
import numpy as np

ver = 2 # layer with your data
_ra = 0.0 # location of your point source
_dec = 0.0

with fits.open("j9op01l8q_flt.fits") as hdu:
    exposure_time = hdu[0].header.get("EXPTIME")
    data = hdu["SCI", ver].data
    mask = np.array(hdu["DQ", ver].data != 0, dtype=bool)
    err = hdu["ERR", var].data
    sky = np.nanmedian(data[~mask])
    wcs = WCS(hdu["SCI", ver].header, fobj=hdu)

sky_coord = SkyCoord(ra=_ra, dec=_dec, unit="deg", frame="icrs")
data = Cutout2D(data, sky_coord, size=32, wcs=wcs, mode="partial", fill_value=np.nan).data
mask = Cutout2D(mask, sky_coord, size=32, wcs=wcs, mode="partial", fill_value=np.nan).data
err = Cutout2D(err, sky_coord, size=32, wcs=wcs, mode="partial", fill_value=np.nan).data

np.savez("my_data.npz", data=data, mask=mask, err=err, sky=sky, exposure_time=exposure_time)
```

We also include a demo file with some example data in it at `demo_data.npz`

### Step 3: Run the sampler

You will need to run the `sample_cutout_posterior` function from the `sample_psf_posterior` file. A demo will run if you call the file with python from the command line:

```bash
python sample_psf_posterior.py
```

Ths will demonstrate what the results look like. To run with your own data, lets presume you have a `npz` file from the previous step, here is how you would set the analysis going:

```python
import numpy as np
from sample_psf_posterior import sample_psf_posterior

D = np.load("my_data.npz")

sample_psf_posterior(
    data = D["data"],
    mask = D["mask"],
    err = D["err"],
    sky = D["sky"],
    exposure_time = D["exposure_time"],
)
```

## Example outputs

