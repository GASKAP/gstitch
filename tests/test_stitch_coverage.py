"""Known-answer test for regrid_v + stich_v on fields with different velocity coverage.

Two fields observe the same flat sky (1 K in every channel). Field A covers 100-140 km/s,
field B only 100-120 km/s, with noise 0.1 K and 0.2 K (inverse-variance weights 100 and 25).
Wherever a field has data the stitched value must be 1 K; where neither field has data it
must be blank (NaN), not 0.
"""
import os

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits

from gstitch import stitch
from gstitch.core import combine_fields

NPIX = 6
BEAM = 30 * u.arcsec
TARGET_DV = 1 * u.km / u.s


def _header(v0_kms, dv_kms, nchan):
    hdr = fits.Header()
    hdr["NAXIS"] = 3
    hdr["NAXIS1"] = NPIX
    hdr["NAXIS2"] = NPIX
    hdr["NAXIS3"] = nchan
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRPIX1"] = NPIX / 2
    hdr["CRPIX2"] = NPIX / 2
    hdr["CRVAL1"] = 80.0
    hdr["CRVAL2"] = -69.0
    hdr["CDELT1"] = -0.00333333
    hdr["CDELT2"] = 0.00333333
    hdr["CTYPE3"] = "VRAD"
    hdr["CRPIX3"] = 1
    hdr["CRVAL3"] = v0_kms * 1e3
    hdr["CDELT3"] = dv_kms * 1e3
    return hdr


def _write_field(path, name, vmin, vmax, rms, value=1.0, nan_range=None):
    dv = 0.5
    nchan = int(round((vmax - vmin) / dv)) + 1
    hdr = _header(vmin, dv, nchan)
    cube = np.full((nchan, NPIX, NPIX), value)
    if nan_range is not None:
        v = vmin + dv * np.arange(nchan)
        cube[(v >= nan_range[0]) & (v <= nan_range[1])] = np.nan
    fits.writeto(os.path.join(path, "tmp/PPV/30arcsec", f"{name}_30.fits"), cube, hdr)
    # stich_v reads the reprojected rms map; the field and target grids are the same here
    rms_map = np.full((NPIX, NPIX), rms)
    hdr2 = _header(vmin, dv, nchan)
    for key in ("NAXIS3", "CTYPE3", "CRPIX3", "CRVAL3", "CDELT3"):
        del hdr2[key]
    hdr2["NAXIS"] = 2
    fits.writeto(os.path.join(path, "tmp/RMS/reproj", f"{name}_RMS_large.fits"), rms_map, hdr2)


def _stitch(tmp_path, fields):
    path = str(tmp_path) + "/"
    for sub in ("tmp/PPV/30arcsec/1kms", "tmp/RMS/reproj"):
        os.makedirs(path + sub)
    for name, args in fields.items():
        _write_field(path, name, *args)
    flist = path + "files.txt"
    with open(flist, "w") as f:
        f.write("release/A/A.fits\nrelease/B/B.fits\n")

    core = stitch(hdr=None, path=path)
    vmin, vmax = 95.0, 145.0
    core.regrid_v(flist, target_dv=TARGET_DV, vmin=vmin, vmax=vmax, beam=BEAM)
    v = np.arange(vmin, vmax + TARGET_DV.value, TARGET_DV.value)
    target = _header(vmin, 1.0, len(v))
    for key in ("NAXIS3", "CTYPE3", "CRPIX3", "CRVAL3", "CDELT3"):
        del target[key]
    target["NAXIS"] = 2
    planes = [core.stich_v(flist, target, (NPIX, NPIX), ID=k, target_dv=TARGET_DV, beam=BEAM)
              for k in range(len(v))]
    return v, np.array(planes)


@pytest.fixture
def stitched(tmp_path):
    return _stitch(tmp_path, {"A": (100.0, 140.0, 0.1), "B": (100.0, 120.0, 0.2)})


def _channel(v, cube, vel):
    return cube[int(np.argmin(np.abs(v - vel)))]


def test_both_fields_present(stitched):
    v, cube = stitched
    for vel in (105, 110, 115):
        np.testing.assert_allclose(_channel(v, cube, vel), 1.0, rtol=1e-6)


def test_one_field_absent_is_not_dimmed(stitched):
    # Only A observed 125-135 km/s. Counting B's empty channel in the denominator would
    # give 100 / (100 + 25) = 0.8 K here.
    v, cube = stitched
    for vel in (125, 130, 135):
        np.testing.assert_allclose(_channel(v, cube, vel), 1.0, rtol=1e-6)


def test_no_field_is_blank(stitched):
    v, cube = stitched
    for vel in (96, 144):
        assert np.all(np.isnan(_channel(v, cube, vel)))


def test_edge_channels_kept_and_not_dimmed(stitched):
    # 100 and 120 km/s are the first and last channels of B, 140 km/s the last of A.
    v, cube = stitched
    for vel in (100, 120, 140):
        np.testing.assert_allclose(_channel(v, cube, vel), 1.0, rtol=1e-6)


def test_nan_gap_inside_a_field_leaves_it_out(tmp_path):
    # A (1 K) has no data at 115-125 km/s, B (2 K) covers everything. Inside the gap the
    # velocity smoothing writes 0 for A, which must not enter the mean: B alone gives 2 K.
    # Counting it would give (0 x 100 + 2 x 25) / 125 = 0.4 K.
    v, cube = _stitch(tmp_path, {"A": (100.0, 140.0, 0.1, 1.0, (115.0, 125.0)),
                                 "B": (100.0, 140.0, 0.2, 2.0)})
    for vel in (118, 120, 122):
        np.testing.assert_allclose(_channel(v, cube, vel), 2.0, rtol=1e-6)
    for vel in (105, 135):
        np.testing.assert_allclose(_channel(v, cube, vel), 1.2, rtol=1e-6)


def test_combine_fields_known_answers():
    a = np.array([[1.0, 1.0, 1.0, 1.0]])
    b = np.array([[2.0, 0.0, np.nan, 2.0]])  # 0 is the old regrid_v fill, NaN no data
    out = combine_fields([100.0, 25.0], [a, b])
    np.testing.assert_allclose(out, [[1.2, 1.0, 1.0, 1.2]])
    # A field whose weight is NaN or infinite (rms NaN or 0) is left out everywhere.
    for bad in (np.nan, np.inf):
        np.testing.assert_allclose(combine_fields([100.0, bad], [a, b]), a)
    # No field with data gives NaN, not 0.
    assert np.all(np.isnan(combine_fields([100.0], [np.array([[0.0, np.nan]])])))
