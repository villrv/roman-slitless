"""Reference stars and host imaging around a target: Gaia DR3, 2MASS and Legacy Surveys DR9."""

from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd
import requests

GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
IRSA_TAP = "https://irsa.ipac.caltech.edu/TAP/sync"
LS_CUTOUT = "https://www.legacysurvey.org/viewer/fits-cutout"


def _tap_csv(url: str, query: str, tries: int = 4, wait: float = 30.0) -> pd.DataFrame:
    """Run an ADQL query, retrying connection failures, timeouts and 429/5xx answers with growing waits
    (30, 90, 270 s by default): IRSA refuses or drops connections when many jobs query it at once."""
    for i in range(tries):
        try:
            r = requests.get(url, params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query),
                             timeout=(60, 300))
            if r.status_code == 429 or r.status_code >= 500:
                r.raise_for_status()
            break
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if i == tries - 1:
                raise
            time.sleep(wait * 3 ** i)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def gaia(ra: float, dec: float, radius_deg: float = 0.2, gmax: float = 20.0) -> pd.DataFrame:
    """Gaia DR3 sources with columns id, ra, dec, mag (G), bp_rp."""
    q = ("SELECT source_id, ra, dec, phot_g_mean_mag, bp_rp FROM gaiadr3.gaia_source "
         f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) "
         f"AND phot_g_mean_mag < {gmax}")
    try:
        g = _tap_csv(GAIA_TAP, q, tries=1)  # no retries here: IRSA is the fallback
    except Exception:  # the ESA archive goes down at times (returns an HTML page); IRSA mirrors DR3
        g = _tap_csv(IRSA_TAP, q.replace("gaiadr3.gaia_source", "gaia_dr3_source"))
    return g.rename(columns={"source_id": "id", "phot_g_mean_mag": "mag"})


def tmass(ra: float, dec: float, radius_deg: float = 0.2) -> pd.DataFrame:
    """2MASS point sources with columns ra, dec, j_m, h_m (Vega), errors and ph_qual."""
    q = ("SELECT ra, dec, j_m, j_msigcom, h_m, h_msigcom, ph_qual FROM fp_psc "
         f"WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra}, {dec}, {radius_deg})) = 1")
    return _tap_csv(IRSA_TAP, q)


def legacy_image(ra: float, dec: float, band: str = "z", size: int = 161, pixscale: float = 0.262):
    """Legacy Surveys DR9 cutout in nanomaggies per pixel, and its WCS."""
    from astropy.io import fits
    from astropy.wcs import WCS

    r = requests.get(LS_CUTOUT, params=dict(ra=ra, dec=dec, layer="ls-dr9", pixscale=pixscale, bands=band, size=size),
                     timeout=180)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as h:
        img = np.asarray(h[0].data, float)
        w = WCS(h[0].header).celestial
    return (img[0] if img.ndim == 3 else img), w
