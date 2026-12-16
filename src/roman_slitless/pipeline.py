"""End-to-end reduction: exposures of a target -> per-exposure spectra -> combined spectrum per element."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .calib import ELEMENTS, FluxTie, load_absflux
from .cutout import Cutout
from .extract import (
    cross_profile,
    extract_rows,
    geometry_solution,
    predict_trace,
    refine_trace,
    solve_rows,
    tie_2mass,
)
from .geometry import DOUBLED, doubling, edge_crossings, fit_geometry, star_traces
from .spectrum import FrameSpectrum, combine, combine_host, default_bins

log = logging.getLogger(__name__)

# Rows read above and below the target: enough field stars for the trace planes. Whole rows are
# read anyway (chunks span the detector width), so cutouts take the full width.
HALF_ROWS = {"PRISM": 600, "GRISM": 900}


def star_pixels(cut: Cutout, cat: pd.DataFrame):
    """Cutout pixel positions of catalogue rows, from the WCS or from xabs/yabs columns."""
    if cut.wcs is not None and {"ra", "dec"} <= set(cat.columns):
        x, y = cut.world_to_pix(cat.ra.values, cat.dec.values)
    elif {"xabs", "yabs"} <= set(cat.columns):
        x, y = cat.xabs.values - cut.x0, cat.yabs.values - cut.y0
    else:
        raise ValueError("catalogue needs ra/dec (with a WCS cutout) or xabs/yabs")
    ny, nx = cut.sci.shape
    inside = (x > -50) & (x < nx + 50) & (y > -50) & (y < ny + 50)
    return x, y, inside


def reduce_frame(cut: Cutout, stars: pd.DataFrame, tmass: pd.DataFrame | None = None, host=None,
                 model: str | None = None, window: tuple[int, int] | None = None,
                 trace_shift: float | None = None, min_trace_snr: float = 30.0,
                 reject_doubled: bool = True, edge_slack: float = 0.0,
                 row_reject: float | None = None) -> FrameSpectrum:
    """Extract the target in one cutout.

    stars: Gaia-like catalogue (ra, dec, mag) for the trace geometry and profiles. tmass: 2MASS
    rows for the flux tie (skipped when None). host: (dx, profile) from `host.host_profile`.
    model, window: per-row model ("linear", "host+linear", "host") and its column range about the
    trace; defaults depend on whether a host profile is given.
    trace_shift: x offset (px) of the trace from the star-plane prediction; None fits it from
    the target's own trace. A target fainter than its host needs it measured on imaging, since
    the fit then follows the host.
    reject_doubled: refuse a frame whose star traces show a second image (`geometry.doubling`).
    row_reject: drop rows whose profile fit has chi2/dof above this many times the median of the 15 rows
    around it (a fit the profile cannot describe: a glitch, not a line, which keeps a smooth chi2 rise);
    None keeps every row. Dropped rows keep their counts but get NaN fluxes and rejected=True.
    edge_slack: rows by which the target's position along the dispersion is uncertain; a measured trace
    edge that far from the geometry's prediction still anchors the wavelengths (`extract.solve_rows`).
    """
    el = ELEMENTS[cut.element]
    det = cut.detector
    sx, sy, inside = star_pixels(cut, stars)
    mags = stars.mag.values if "mag" in stars else None
    traces = star_traces(cut, sx[inside], sy[inside], el.name, None if mags is None else mags[inside])
    dbl = doubling(cut, traces, el.name)
    if reject_doubled and dbl["second"] > DOUBLED:
        raise ValueError(
            f"doubled traces: a second image {dbl['offset']:+d} px across the dispersion at about "
            f"{dbl['second']:.0%} of the first (median of {dbl['n']} stars), from a pointing jump during the exposure"
        )
    geom = fit_geometry(traces, el.name, det)
    profile = cross_profile(cut, traces)
    pos = predict_trace(cut, geom)
    from_trace = isinstance(host, str) and host == "trace"
    if trace_shift is None:
        pos = refine_trace(cut, pos, profile, None if from_trace else host)
    else:
        pos.shift = float(trace_shift)
    if from_trace:
        # no transient left: the host's profile comes from its own trace, fitted without a point source
        from .host import host_window, trace_profile

        host = trace_profile(cut, pos)
        # constant sky only: a slope over a window this wide would trade off with the galaxy's wings
        model = model or "host_only"
        window = window or host_window(host)
    rows_in = None
    if edge_slack > 0:
        # the trace may sit edge_slack rows off its prediction: extract far enough past both ends to see its edges
        pad = (15 if el.name == "PRISM" else 25) + int(np.ceil(edge_slack))
        rows_in = np.arange(int(min(pos.y_blue, pos.y_red)) - pad, int(max(pos.y_blue, pos.y_red)) + pad + 1)
    rows = extract_rows(cut, pos, profile, rows=rows_in, host=host, model=model, window=window)

    xabs, yabs = cut.xpix + cut.x0, cut.ypix + cut.y0
    fallback = geometry_solution(geom, xabs, yabs)
    on = rows.frac.between(0, 1)
    sig, sig_err = (rows.host, rows.host_err) if rows.counts.isna().all() else (rows.counts, rows.counts_err)
    snr = np.nansum(sig[on]) / np.sqrt(np.nansum(sig_err[on] ** 2))
    yb = yr = np.nan
    if snr > min_trace_snr:
        top, bot = edge_crossings(sig.values, rows.row.values.astype(float), el)
        yb, yr = (top, bot) if el.blue_up else (bot, top)
    sol, src = solve_rows(el.name, det, yb, yr, fallback, slack=edge_slack)

    table = load_absflux(el.name, det)
    tie, tie_stars = FluxTie.none(), pd.DataFrame()
    if tmass is not None and len(tmass):
        tx, ty, tin = star_pixels(cut, tmass)
        tie, tie_stars = tie_2mass(cut, tmass[tin], tx[tin], ty[tin], geom, table)
    n_rejected = 0
    if row_reject:
        med = rows.chi2r.rolling(15, center=True, min_periods=5).median()
        bad = (rows.chi2r > row_reject * med).fillna(False)
        rows["rejected"] = bad
        n_rejected = int(bad.sum())
    host_sum = np.nan
    if host is not None and np.isfinite(rows.host).any():
        # the host coefficient scales a peak-1 profile; the whole profile is the host's flux in that row
        host_sum = float(np.sum(host[1]))
    calibrate_rows(rows, sol, tie, host_sum, table)
    meta = dict(
        obs_id=cut.meta.get("OBS_ID"), element=el.name, detector=det, mjd_mid=cut.meta.get("MJD_MID"),
        exptime=cut.meta.get("EXPTIME"), level=cut.meta.get("LEVEL"),
        x_direct=float(xabs), y_direct=float(yabs), trace_dx=pos.dx, trace_tilt=pos.tilt, trace_shift=pos.shift,
        trace_refined_bands=pos.refined_bands, trace_snr=float(snr), wavelength_from=src, edge_slack=float(edge_slack),
        row_reject=row_reject, rows_rejected=n_rejected,
        y_blue=sol.y_blue, y_red=sol.y_red, stretch=sol.stretch,
        y_blue_geometry=fallback.y_blue, y_red_geometry=fallback.y_red,
        geometry=geom.summary(), nstars_profile=profile.nstars, doubling=dbl,
        tie=dict(dJ=tie.dJ, dH=tie.dH, eJ=tie.eJ, eH=tie.eH, n=tie.n, source=tie.source),
        model=model or ("host+linear" if host is not None else "linear"), window=window, host_profile_sum=host_sum,
    )
    fs = FrameSpectrum(rows, meta)
    fs.calibration = dict(solution=sol, tie=tie, host_sum=host_sum)  # for apply_light_offset
    return fs


def calibrate_rows(rows: pd.DataFrame, sol, tie: FluxTie, host_sum: float, table=None) -> None:
    """Wavelengths, sensitivity and fluxes per row from a row solution and flux tie (in place)."""
    wl, sens = sol.evaluate(rows.row.values, table)
    fac = tie.factor(wl)
    rows["wavelength_nm"], rows["sens"] = wl, sens
    rows["flam"], rows["flam_err"] = rows.counts / sens * fac, rows.counts_err / sens * fac
    if np.isfinite(host_sum):
        rows["host_flam"] = rows.host * host_sum / sens * fac
        rows["host_flam_err"] = rows.host_err * host_sum / sens * fac
    if "rejected" in rows and rows.rejected.any():
        rows.loc[rows.rejected, [c for c in ("flam", "flam_err", "host_flam", "host_flam_err") if c in rows]] = np.nan


def drow_dsky(cut: Cutout, ra: float, dec: float, step_arcsec: float = 1.0):
    """Rows the target's trace moves per arcsec of sky offset east and north: (dy/dE, dy/dN)."""
    y0 = cut.world_to_pix(ra, dec)[1][0]
    ye = cut.world_to_pix(ra + step_arcsec / 3600 / np.cos(np.radians(dec)), dec)[1][0]
    yn = cut.world_to_pix(ra, dec + step_arcsec / 3600)[1][0]
    return [float((ye - y0) / step_arcsec), float((yn - y0) / step_arcsec)]


def edge_shift(meta: dict) -> float | None:
    """Rows by which the measured trace edges sit from the star geometry's prediction (None without an edge).
    With both edges, their mean: a shift of the light, not a change in the trace's length."""
    db, dr = meta["y_blue"] - meta["y_blue_geometry"], meta["y_red"] - meta["y_red_geometry"]
    return {"edges": (db + dr) / 2, "red edge": dr, "blue edge": db}.get(meta.get("wavelength_from"))


def fit_light_offset(frames, min_frames: int = 2, clip: float = 3.0, floor_rows: float = 2.0,
                     rcond: float = 0.1, max_arcsec: float = 5.0) -> dict | None:
    """Where the target's light is relative to the extraction position, from its frames with measured edges.

    Frames taken at different roll angles project a sky offset onto the dispersion differently, so the
    edge shifts (`edge_shift`) of frames whose wavelengths come from their own edges fix the offset in both
    directions; at one roll angle only its component along that dispersion (a least-norm solution).
    Robust: frames more than max(clip x MAD, floor_rows) from the fit are dropped. None when fewer than
    min_frames frames have edges.

    rcond: sky directions whose singular value is below rcond x the largest are left at zero (the same
    cut as `rank`). Frames at one roll angle differ slightly in dispersion direction across the detector,
    so a small rcond fits the unconstrained direction from those differences and returns offsets of tens
    to hundreds of arcsec that then shift the other roll angles' wavelengths by hundreds of rows.
    max_arcsec: a larger offset means an edge was misread, not light displaced; it is returned with
    `rejected` set and `apply_light_offset` ignores it.
    """
    A, s = [], []
    for f in frames:
        d, J = edge_shift(f.meta), f.meta.get("drow_dsky")
        if d is None or J is None or not (np.isfinite(d) and np.all(np.isfinite(J))):
            continue
        A.append(J)
        s.append(d)
    if len(s) < min_frames:
        return None
    A, s = np.asarray(A, float), np.asarray(s, float)
    keep = np.ones(len(s), bool)
    for _ in range(10):
        off = np.linalg.lstsq(A[keep], s[keep], rcond=rcond)[0]
        res = s - A @ off
        new = np.abs(res) <= max(clip * 1.4826 * np.median(np.abs(res[keep])), floor_rows)
        if new.sum() < min_frames or (new == keep).all():
            break
        keep = new
    sv = np.linalg.svd(A[keep], compute_uv=False)
    out = dict(east_arcsec=float(off[0]), north_arcsec=float(off[1]), n_frames=int(keep.sum()), n_edges=len(s),
               rms_rows=float(np.sqrt(np.mean(res[keep] ** 2))), rank=int((sv > rcond * sv[0]).sum()))
    if np.hypot(*off) > max_arcsec:
        out["rejected"] = f"offset {np.hypot(*off):.1f} arcsec > {max_arcsec:g}"
    return out


def apply_light_offset(frames, offset: dict, min_rows: float = 0.5) -> int:
    """Shift the wavelengths of frames that had no edge of their own (wavelength_from "geometry") by the
    fitted light offset projected onto their dispersion; returns how many were shifted."""
    if offset.get("rejected"):
        return 0
    n = 0
    off = np.array([offset["east_arcsec"], offset["north_arcsec"]])
    for f in frames:
        J, cal = f.meta.get("drow_dsky"), getattr(f, "calibration", None)
        if f.meta.get("wavelength_from") != "geometry" or J is None or cal is None:
            continue
        d = float(np.dot(J, off))
        f.meta["light_offset_rows"] = d
        if abs(d) < min_rows:
            continue
        sol = cal["solution"].shifted(d)
        calibrate_rows(f.rows, sol, cal["tie"], cal["host_sum"])
        cal["solution"] = sol
        f.meta.update(wavelength_from="geometry+offset", y_blue=sol.y_blue, y_red=sol.y_red)
        n += 1
    return n


@dataclass
class TargetResult:
    ra: float
    dec: float
    frames: list[FrameSpectrum] = field(default_factory=list)
    combined: dict[str, pd.DataFrame] = field(default_factory=dict)
    host_combined: dict[str, pd.DataFrame] = field(default_factory=dict)
    host_source: dict | None = None
    failed: dict[str, str] = field(default_factory=dict)
    light_offset: dict | None = None


def reduce_target(ra: float, dec: float, elements=("PRISM", "GRISM"), obs_ids=None, host: str | None = "legacy",
                  bin_nm: float = 25.0, workers: int = 4, cutouts: list[Cutout] | None = None,
                  stars: pd.DataFrame | None = None, tmass: pd.DataFrame | None = None,
                  trace_shift: float | None = None, reject_doubled: bool = True,
                  transient_mjd: tuple[float, float] | None = None, center_on_host: bool = False,
                  row_reject: float | None = None, light_offset: bool = True) -> TargetResult:
    """Reduce every L2 slitless exposure covering (ra, dec), or the given cutouts.

    host: where the host's cross-dispersion profile comes from.
      "legacy"  Legacy Surveys DR9 z-band image;
      "roman"   a Roman WFI direct image, avoiding `transient_mjd` (start, end) when it can; when the
                image is inside that window the profile's core (+-3 px) is interpolated over so the
                transient is not counted as host;
      "trace"   the target's own dispersed trace, fitted with no point source (for a target whose
                transient has faded, so all its light is host);
      None      no host, a linear background only.
    row_reject: passed to `reduce_frame` (off by default).
    light_offset: fit where the light is from the frames with measured trace edges and shift the wavelengths
    of the frames without (`fit_light_offset`, `apply_light_offset`); the fit is in `TargetResult.light_offset`.
    center_on_host: with host="trace", extract at the host's nucleus found on a Roman direct image
    within 6" (`host.host_center`) instead of at (ra, dec). For large, nearby hosts the transient is
    often several arcsec from the nucleus.
    """
    from . import catalogs

    res = TargetResult(ra, dec)
    center, ra0, dec0 = None, ra, dec
    if host == "trace" and center_on_host and cutouts is None:
        from .host import host_center, roman_image

        if stars is None:
            stars = catalogs.gaia(ra, dec, 0.25)
        try:
            got = roman_image(ra, dec)
            center = got and host_center(got[0], got[1], ra, dec,
                                         stars=stars.rename(columns={"phot_g_mean_mag": "mag"}))
        except Exception as ex:
            log.warning("host centre search failed (%s); extracting at the given position", ex)
        if center:
            ra, dec = center[0], center[1]
    if cutouts is None:
        from .l2 import l2_cutout
        from .mast import find_exposures

        exps = find_exposures(ra, dec, elements=tuple(e.upper() for e in elements), calib_level=2)
        names = list(exps.obs_id)
        if obs_ids:
            # obs_ids MAST's search does not list yet (files already on the public S3 bucket) are read
            # all the same: retrieve_product serves them, and l2_cutout drops any that miss the target
            names = [o for o in names if o in set(obs_ids)] + [o for o in obs_ids if o not in set(names)]

        def get(obs):
            el = obs.rsplit("_", 1)[-1].upper()
            try:
                return l2_cutout(obs, ra, dec, half_x=4096, half_y=HALF_ROWS.get(el, 600))
            except Exception as ex:  # one bad file should not stop the rest
                res.failed[obs] = f"cutout: {ex}"
                return None

        with ThreadPoolExecutor(workers) as ex:
            cutouts = [c for c in ex.map(get, names) if c is not None]
    if stars is None:
        stars = catalogs.gaia(ra, dec, 0.25)
    elif "mag" not in stars and "phot_g_mean_mag" in stars:
        stars = stars.rename(columns={"phot_g_mean_mag": "mag"})
    tmass = catalogs.tmass(ra, dec, 0.25) if tmass is None else tmass
    img, mask, res.host_source = None, (), None
    if host == "legacy":
        try:
            img = catalogs.legacy_image(ra, dec, "z", size=241)
            res.host_source = dict(source="legacy", filter="z")
        except Exception as ex:
            log.warning("no Legacy Surveys image (%s); extracting without a host model", ex)
    elif host == "roman":
        from .host import roman_image

        try:
            got = roman_image(ra, dec, avoid_mjd=transient_mjd)
        except Exception as ex:
            got = None
            log.warning("Roman direct-image search failed (%s)", ex)
        if got is None:
            log.warning("no Roman direct image; extracting without a host model")
        else:
            img = got[:2]
            res.host_source = dict(source="roman", **got[2])
            if got[2]["transient_window"]:
                mask = ((-3, 3),)
                res.host_source["core_masked"] = True
    elif host == "trace":
        res.host_source = dict(source="trace")
        if center:
            res.host_source.update(center_ra=center[0], center_dec=center[1], center_offset_arcsec=center[2],
                                   size_px=center[3], center_image=got[2]["obs_id"])
    for cut in cutouts:
        hp = None
        if img is not None and cut.wcs is not None:
            from .host import host_profile

            try:
                hp = host_profile(img[0], img[1], cut, mask_dx=mask)
            except ValueError:
                hp = None
        # Re-centred on the nucleus: the light that sets the trace's edges (and the lines) need not come from
        # there. Allow the measured edges to sit as far off as the given position is along the dispersion, so
        # they, not the assumed centre, anchor the wavelengths (2018ktn: nucleus 12 rows off, lines shifted 40-100 nm).
        slack = 0.0
        if center and cut.wcs is not None:
            try:
                slack = abs(float(cut.world_to_pix(ra0, dec0)[1][0]) - cut.ypix) + 2.0
            except Exception:
                slack = 0.0
        try:
            fs = reduce_frame(cut, stars, tmass, host="trace" if host == "trace" else hp, trace_shift=trace_shift,
                              reject_doubled=reject_doubled, edge_slack=slack, row_reject=row_reject)
        except Exception as ex:
            res.failed[str(cut.meta.get("OBS_ID"))] = f"extract: {ex}"
            continue
        if cut.wcs is not None:
            try:
                fs.meta["drow_dsky"] = drow_dsky(cut, ra, dec)
            except Exception:
                pass
        res.frames.append(fs)
    # Frames too faint to measure their own trace edges take their wavelengths from the star geometry at the
    # extraction position. When the light sits elsewhere (a host whose nucleus is not where we centred, a TNS
    # position off the galaxy) their lines shift by tens of nm; the bright frames' edges say where it is.
    res.light_offset = fit_light_offset(res.frames) if light_offset else None
    if res.light_offset:
        res.light_offset["frames_shifted"] = apply_light_offset(res.frames, res.light_offset)
    for el in {f.meta["element"] for f in res.frames}:
        fr = [f for f in res.frames if f.meta["element"] == el]
        c = combine(fr, default_bins(el, bin_nm))
        if len(c) and "flam" in c:  # a host-only fit has no point-source spectrum
            res.combined[el] = c
        hfr = [f for f in fr if "host_flam" in f.rows]
        if hfr:
            res.host_combined[el] = combine_host(hfr, default_bins(el, bin_nm))
    return res
