"""Host-galaxy cross-dispersion profiles from ground-based images, resampled onto a Roman cutout's pixel grid."""

from __future__ import annotations

import numpy as np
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


def trace_profile(cut: Cutout, pos, half: int = 20, bg: tuple[int, int] = (30, 45)) -> tuple[np.ndarray, np.ndarray]:
    """The source's own cross-dispersion profile from the dispersed image: (dx in px, profile with peak 1).

    For a target with no transient (only the host is left), every row of its trace is host light, so
    the median over the trace's rows of each column's background-subtracted flux is the host profile.
    Columns between `bg` px either side give the per-row background. Beyond +-half the profile is zero,
    so the host flux is the flux inside that aperture.
    """
    lo, hi = sorted((pos.y_blue, pos.y_red))
    rows = np.arange(max(int(np.ceil(lo)), 0), min(int(np.floor(hi)), cut.sci.shape[0] - 1) + 1)
    if len(rows) < 10:
        raise ValueError("too few trace rows on the cutout for a profile")
    dx = np.arange(-bg[1], bg[1] + 1).astype(float)
    good = cut.good()
    img = np.where(good, cut.sci, np.nan)
    ny, nx = img.shape
    stack = np.full((len(rows), len(dx)), np.nan)
    for i, r in enumerate(rows):
        xs = pos.x(r) + dx
        if xs[0] < 0 or xs[-1] > nx - 2:
            continue
        x0 = np.floor(xs).astype(int)
        w = xs - x0
        v = img[r, x0] * (1 - w) + img[r, x0 + 1] * w
        side = (np.abs(dx) >= bg[0]) & np.isfinite(v)
        if side.sum() < 8:
            continue
        stack[i] = v - np.median(v[side])
    prof = np.nanmedian(stack, axis=0)
    keep = np.abs(dx) <= half
    if not np.isfinite(prof[keep]).sum() > half:
        raise ValueError("no usable trace rows for a profile")
    prof = np.where(keep & np.isfinite(prof), np.clip(prof, 0, None), 0.0)
    if prof.max() <= 0:
        raise ValueError("no source light along the trace")
    return dx, prof / prof.max()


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
