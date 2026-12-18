"""Host re-centring and trace profiles (host.py)."""
from types import SimpleNamespace

import numpy as np
from astropy.wcs import WCS

from roman_slitless.host import host_center, host_window, trace_profile


def _wcs(n):
    w = WCS(naxis=2)
    w.wcs.crpix = [n / 2 + 1, n / 2 + 1]
    w.wcs.crval = [150.0, 2.0]
    w.wcs.cdelt = [-0.11 / 3600, 0.11 / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return w


def test_host_center_refuses_a_peak_on_the_edge_of_the_search_circle():
    n = 301
    yy, xx = np.indices((n, n)).astype(float)
    # a bright galaxy 12" east of the target: inside 6" its light only rises toward the edge
    img = 100 * np.exp(-np.hypot(xx - (150 + 109), yy - 150) / 10)
    assert host_center(img, _wcs(n), 150.0, 2.0) is None
    # a nucleus 3" away is found
    img2 = 100 * np.exp(-np.hypot(xx - (150 + 27), yy - 150) / 5)
    got = host_center(img2, _wcs(n), 150.0, 2.0)
    assert got is not None and abs(got[2] - 3.0) < 0.3


class _Cut:
    def __init__(self, sci):
        self.sci = sci

    def good(self):
        return np.ones(self.sci.shape, bool)


def test_trace_profile_stops_at_a_neighbour_and_the_window_stays_clear_of_it():
    ny, nx = 300, 500
    x = np.arange(nx) - 250.0
    row = 50 * np.exp(-np.abs(x) / 6) + 200 * np.exp(-0.5 * ((x - 150) / 8) ** 2) + 1.0  # host + neighbour 150 px away
    cut = _Cut(np.tile(row, (ny, 1)))
    pos = SimpleNamespace(y_blue=50.0, y_red=250.0, x=lambda r: 250.0)
    dx, prof, lim = trace_profile(cut, pos)
    assert prof[dx > 100].max() == 0  # the neighbour is not counted as host
    assert lim[1] < 150 and lim[0] == -160
    lo, hi = host_window((dx, prof, lim))
    assert hi < 140 and lo <= -40
