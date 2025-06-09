from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.nddata import Cutout2D
import numpy as np


def load_from_fits(ra, dec, filename, saveto="my_data.npz", ver=2):
    """
    Loads a cutout from a FITS file at the specified RA and Dec, for use in the
    PSF posterior sampler.

    This works for the FLT files we tried, you may need to do some modifications.

    Parameters
    ----------
    ra : float
        Right Ascension of the point source in degrees.
    dec : float
        Declination of the point source in degrees.
    filename : str
        Path to the FITS file containing the data.
    saveto : str, optional
        Path to save the cutout data as a `.npz` file. Default is "my_data.npz".
    ver : int, optional
        Version of the data layer to use from the FITS file. Default is 2.
    """

    with fits.open(filename) as hdu:
        exposure_time = hdu[0].header.get("EXPTIME")
        data = hdu["SCI", ver].data
        mask = np.array(hdu["DQ", ver].data != 0, dtype=bool)
        err = hdu["ERR", ver].data
        sky = np.nanmedian(data[~mask])
        wcs = WCS(hdu["SCI", ver].header, fobj=hdu)

    sky_coord = SkyCoord(ra=ra, dec=dec, unit="deg", frame="icrs")
    data = Cutout2D(data, sky_coord, size=32, wcs=wcs, mode="partial", fill_value=np.nan).data
    mask = Cutout2D(mask, sky_coord, size=32, wcs=wcs, mode="partial", fill_value=np.nan).data
    err = Cutout2D(err, sky_coord, size=32, wcs=wcs, mode="partial", fill_value=np.nan).data

    np.savez(saveto, data=data, mask=mask, err=err, sky=sky, exposure_time=exposure_time)
    print(f"Saved data to {saveto}")
