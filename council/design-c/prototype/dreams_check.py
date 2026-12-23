"""The physical checks of the purist's and the gamer's script, on the prototype."""

import numpy as np
from moves import follow
from weather import all_moves, stored

kvf = lambda net: 3 * abs(net)  # noqa: E731
w = stored()
lat, lon = w["grid"].latitude.values, w["grid"].longitude.values
one = np.ones((24, 1, 41, 41))
rate = 10 / 86400
still = dict(water=20 * one, fx=0 * one, fy=0 * one, rain=rate * one[:, 0], evaporation=rate * one[:, 0], grid=w["grid"])
moves, area, _ = all_moves(still, kvf)
new = follow(moves, lambda i: np.ones((41, 41)))
seconds = 23 * 3600
print("purist, still air:", (new["in air"][0] / area).mean() / (20 * (1 - np.exp(-seconds * rate / 20))) - 1)
moves, area, _ = all_moves(still | {"fy": 100 * one}, kvf)
puff = follow(moves, lambda i: (lat[:, None] == 47) * np.ones((41, 41)) * (i < 6))["in air"][0]
moved = (puff * lat[:, None]).sum() / puff.sum() - 47
print("purist, south wind:", moved, "theory", 5 * 22.5 * 3600 / 111195, "ratio - 1:", moved / (5 * 22.5 * 3600 / 111195) - 1)

# Golf: pour a tenth of the water of one cell; the chance follows from backward tracking
moves, area, _ = all_moves(w, kvf)
hole = ((lat <= 51) & (lat >= 49))[:, None] * ((lon >= 6) & (lon <= 8))
near = ((lat <= 52) & (lat >= 48))[:, None] * ((lon >= 5) & (lon <= 9))
caddy = follow(moves, lambda i: hole, backward=True)["in air"] / moves[0].before * ~near
spot = np.unravel_index(caddy.argmax(), caddy.shape)


def shot(spot, moves):
    ball = np.zeros_like(caddy)
    ball[spot] = 1
    return (follow(moves, lambda i: np.zeros((41, 41)), ball)["to ground"] * hole).sum()


print("golf: tee", lat[spot[1]], lon[spot[2]], "layer", spot[0], "par", caddy[spot], "shot", shot(spot, moves))
west = np.argmin(abs(lon - 4.75))
print("  from the west:", [shot((layer, spot[1], west), moves) for layer in (0, 1)])
dry, _, _ = all_moves(w | {"rain": np.where(np.arange(24)[:, None, None] > 3, 0, w["rain"])}, kvf)
print("  rain off after 3 h:", shot(spot, dry))
