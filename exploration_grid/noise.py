"""Water that appears by itself with a wind without divergence, 40 m/s and 30 mm, in mm per day."""

from grid import *


def check(name, g, axis):
    w = np.cross(np.array(axis, float), g.centre) * 40
    x = g.centre
    r = np.hypot(x[:, 0], x[:, 1])
    e = np.stack([-x[:, 1] / r, x[:, 0] / r, 0 * r], 1)
    n = np.cross(x, e)
    f = g.flow(30 * (w * e).sum(1), 30 * (w * n).sum(1))
    d = (g.add_up(f) / g.area * 86400)[~g.edge]
    print(
        f"{name:16s} axis {axis}: rms {np.sqrt((d**2).mean()):8.3f}  max {abs(d).max():8.3f} mm/day"
    )


for a in ([0, 0, 1], [0, 1, 0]):
    for s in (4, 2, 1):
        check(f"lat-lon {s}", latlon(s), a)
    for k in (16, 32, 64, 128):
        check(f"HEALPix {k}", healpix(k), a)
    for n, size in ((100, 44e3), (200, 22e3), (400, 11e3)):
        check(f"Lambert {size / 1e3:.0f} km", lambert(n, size), a)
