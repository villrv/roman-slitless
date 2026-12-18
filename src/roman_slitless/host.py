"""Host-galaxy cross-dispersion profiles from ground-based images, resampled onto a Roman cutout's pixel grid."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from .cutout import Cutout


def host_profile(image: np.ndarray, image_wcs, cut: Cutout, xrange=(-60, 60), yrange=(-90, 90),
                 mask_dx=()) -> tuple[np.ndarray, np.ndarray]:
    """The image summed along detector y on the Roman grid around the target: (dx in px, profile with peak 1).

    A dispersed host adds this profile, scaled per row, beside the point source. `mask_dx` lists
    (lo, hi) ranges of dx, e.g. compact neighbours fitted separately, interpolated over.
    """
    w = cut.wcs
    if w is None:
        raise ValueError("a host profile needs a cutout with a WCS")
    gx, gy = np.meshgrid(np.arange(xrange[0], xrange[1] + 1), np.arange(yrange[0], yrange[1] + 1))
    ra, dec = w.all_pix2world(cut.xpix + gx, cut.ypix + gy, 0)
    lx, ly = image_wcs.all_world2pix(ra, dec, 0)
    yy, xx = np.indices(image.shape)
    rr = np.hypot(xx - image.shape[1] / 2, yy - image.shape[0] / 2)
    sky = np.nanmedian(image[rr > 0.45 * min(image.shape)])
    prof = map_coordinates(np.nan_to_num(image - sky), [ly, lx], order=1, cval=0.0).sum(axis=0)
    dx = np.arange(xrange[0], xrange[1] + 1).astype(float)
    for lo, hi in mask_dx:
        m = (dx >= lo) & (dx <= hi)
        prof[m] = np.interp(dx[m], dx[~m], prof[~m])
    prof = np.clip(prof, 0, None)
    if prof.max() <= 0:
        raise ValueError("no host light in the image")
    return dx, prof / prof.max()


def trace_profile(cut: Cutout, pos, reach: int = 160, frac: float = 0.05, min_half: int = 8,
                  max_half: int = 120, rise: float = 1.5) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """The source's own cross-dispersion profile from the dispersed image: (dx in px, profile with peak 1).

    For a target with no transient left, every row of its trace is host light, so the median over the
    trace's rows of each column is the host profile. It is measured out to +-reach px so that a large,
    nearby galaxy is not mistaken for sky: the sky is a low percentile of that wide profile, and the
    profile ends where it falls below `frac` of its peak on each side (between min_half and max_half).
    Zero beyond that, so the host flux is the flux inside that aperture. Use `host_window` for the fit.

    A neighbour's trace beside the host: going outward, where the profile climbs back above `rise` x its lowest
    value so far (and by more than `frac` of the peak) the host ends at that minimum; past the host's edge, light
    above 2 x `frac` of the peak is a neighbour. The third element, (left, right) in px, is where it starts,
    which `host_window` keeps the fit window inside (2025ixn: a galaxy 16" away inside a +-160 px window
    dominated the "host" counts, at its own rows and wavelengths).
    """
    lo, hi = sorted((pos.y_blue, pos.y_red))
    rows = np.arange(max(int(np.ceil(lo)), 0), min(int(np.floor(hi)), cut.sci.shape[0] - 1) + 1)
    if len(rows) < 10:
        raise ValueError("too few trace rows on the cutout for a profile")
    dx = np.arange(-reach, reach + 1).astype(float)
    img = np.where(cut.good(), cut.sci, np.nan)
    ny, nx = img.shape
    stack = np.full((len(rows), len(dx)), np.nan)
    for i, r in enumerate(rows):
        xs = pos.x(r) + dx
        ok = (xs >= 0) & (xs <= nx - 2)
        x0 = np.floor(xs[ok]).astype(int)
        w = xs[ok] - x0
        stack[i, ok] = img[r, x0] * (1 - w) + img[r, x0 + 1] * w
    wide = np.nanmedian(stack, axis=0)
    if np.isfinite(wide).sum() < len(dx) // 2:
        raise ValueError("the trace is too close to the detector edge for a profile")
    # light smoothing so single hot columns do not set the aperture
    sm = np.convolve(np.nan_to_num(wide, nan=np.nanmedian(wide)), np.ones(5) / 5, mode="same")
    sky = np.nanpercentile(sm, 15)
    prof = sm - sky
    core = np.abs(dx) <= 3
    peak = prof[core].max()
    if not peak > 0:
        raise ValueError("no source light along the trace")
    i0 = int(np.flatnonzero(core)[np.argmax(prof[core])])
    ends, limits = [], []
    for step in (-1, 1):
        i, imin, end, limit = i0, i0, None, None
        while 0 <= i + step < len(dx):
            i += step
            if prof[i] < prof[imin]:
                imin = i
            if prof[i] < frac * peak:
                end = i
                # past the host's edge: the first light above frac of the peak further out is a neighbour
                j = i + step
                while 0 <= j < len(dx) and limit is None:
                    if prof[j] > 2 * frac * peak:
                        limit = j
                    j += step
                break
            if prof[i] > rise * max(prof[imin], 0) + frac * peak:  # climbing again: a neighbour
                end, limit = imin, i
                break
        ends.append(abs(dx[end if end is not None else (0 if step < 0 else len(dx) - 1)]))
        limits.append(None if limit is None else int(abs(dx[limit])))
    half = int(np.clip(max(ends), min_half, max_half))
    prof = np.where(np.abs(dx) <= half, np.clip(prof, 0, None), 0.0)
    lim = (-(limits[0] if limits[0] is not None else reach), limits[1] if limits[1] is not None else reach)
    return dx, prof / prof.max(), lim


def host_window(profile, wings: int = 40, margin: int = 3) -> tuple[int, int]:
    """A fit window covering the whole host profile plus `wings` px of sky either side, so the background
    is set by sky and not by the galaxy itself; kept `margin` px short of a neighbour that `trace_profile`
    found (its third element), and never narrower than the host itself."""
    dx, p = profile[0], profile[1]
    half = int(np.max(np.abs(dx[p > 0]))) if (p > 0).any() else 15
    lo, hi = -(half + wings), half + wings
    if len(profile) > 2:
        lo = min(max(lo, profile[2][0] + margin), -half)
        hi = max(min(hi, profile[2][1] - margin), half)
    return lo, hi


def host_center(image: np.ndarray, image_wcs, ra: float, dec: float, radius_arcsec: float = 6.0,
                pixscale: float = 0.11, stars: pd.DataFrame | None = None, edge_px: float = 3.0):
    """The host's nucleus near (ra, dec) on a direct image: (ra, dec, offset in arcsec, size sigma in px), or None.

    The brightest point of the smoothed, sky-subtracted image within `radius_arcsec`, skipping Gaia
    stars (`stars` with ra, dec) within 1.5". The size is the light-weighted RMS radius within 3x that radius.
    None when that point is within `edge_px` of the circle's edge (no peak inside it).
    """
    from scipy.ndimage import gaussian_filter

    img = np.nan_to_num(image - np.nanpercentile(image, 30))
    sm = gaussian_filter(img, 2.0)
    x0, y0 = image_wcs.all_world2pix([[ra, dec]], 0)[0]
    yy, xx = np.indices(img.shape)
    rr = np.hypot(xx - x0, yy - y0)
    allow = rr <= radius_arcsec / pixscale
    if stars is not None and len(stars):
        sx, sy = image_wcs.all_world2pix(np.c_[stars.ra, stars.dec], 0).T
        for a, b in zip(sx, sy):
            allow &= np.hypot(xx - a, yy - b) > 1.5 / pixscale
    if not allow.any() or not (sm[allow] > 0).any():
        return None
    k = np.argmax(np.where(allow, sm, -np.inf))
    yc, xc = np.unravel_index(k, sm.shape)
    if rr[yc, xc] > radius_arcsec / pixscale - edge_px:
        # brightest where the search circle ends: the light keeps rising outward, so the nucleus (or a brighter
        # neighbour) lies beyond the radius; re-centring there put 14 extractions on a random point of a disk or
        # beside another galaxy (2021lvk, 2025ixn at 5.97")
        return None
    rc = np.hypot(xx - xc, yy - yc)
    m = (rc <= 3 * radius_arcsec / pixscale) & (img > 0)
    size = float(np.sqrt(np.sum(img[m] * rc[m] ** 2) / np.sum(img[m]))) if m.any() else np.nan
    hra, hdec = image_wcs.all_pix2world([[xc, yc]], 0)[0]
    off = float(np.hypot((hra - ra) * np.cos(np.radians(dec)), hdec - dec) * 3600)
    return float(hra), float(hdec), off, size


IMAGING_PREFERENCE = ("F158", "F146", "F129", "F184", "F106", "F213", "F087", "F062")


def roman_image(ra: float, dec: float, avoid_mjd: tuple[float, float] | None = None, half: int = 130):
    """A Roman WFI L2 direct-image cutout around (ra, dec) for a host profile: (image, WCS, meta), or None.

    Filters near the middle of the slitless range are preferred. `avoid_mjd` (start, end) is a window in
    which the transient may be bright; an exposure outside it is taken when there is one.
    """
    from .l2 import l2_cutout
    from .mast import find_exposures

    ex = find_exposures(ra, dec, elements=IMAGING_PREFERENCE, calib_level=2)
    if ex.empty:
        return None
    ex["rank"] = ex.filters.map({f: i for i, f in enumerate(IMAGING_PREFERENCE)})
    ex["inside"] = ex.t_mid.between(*avoid_mjd) if avoid_mjd else False
    ex = ex.sort_values(["inside", "rank", "t_exptime"], ascending=[True, True, False])
    for obs in ex.obs_id[:4]:
        try:
            cut = l2_cutout(obs, ra, dec, half_x=half)
        except Exception:
            continue
        if cut is None or cut.wcs is None:
            continue
        img = np.where(cut.good(), cut.sci, np.nan).astype(float)
        row = ex[ex.obs_id == obs].iloc[0]
        return img, cut.wcs, dict(obs_id=obs, filter=row.filters, mjd=float(row.t_mid), transient_window=bool(row.inside))
    return None
