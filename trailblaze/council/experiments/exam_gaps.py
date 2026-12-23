"""Mistakes that the architect didn't list: does the exam notice them?"""
import sys
from multiprocessing import Pool
import numpy as np
import exam
MINE = [
 ("rain by the water before only", "moves", "held = np.minimum(before, after)", "held = before * 1.0"),
 ("middle layers may give double", "moves", "room[1:-1] /= 2", "room[1:-1] /= 1"),
 ("column rest not spread", "moves", "need -= mean / mean.sum(0) * need.sum(0)", "need -= 0 * mean"),
 ("column rest spread evenly", "moves", "need -= mean / mean.sum(0) * need.sum(0)", "need -= need.mean(0)"),
 ("exchange never limited by neighbour", "moves", "room = np.minimum(room, np.roll(room, -1, 0))", "room = room * 1.0"),
 ("mixing by half", "moves", "else mixing * abs(net)", "else mixing / 2 * abs(net)"),
 ("wind through the west edge lost", "moves", "edge_out[tuple(start)] += np.maximum(-first, 0) * may_give[tuple(start)]", "pass"),
 ("inflow in the west not booked", "moves", "edge_in[tuple(start)] += np.maximum(first, 0) * may_take[tuple(start)]", "pass"),
 ("held back not reported", "moves", "blocked / max(blown, 1e-300)", "0.0"),
 ("vanished not in the books", "moves", 'books["vanished"] += (moves.vanished[..., None] * earlier).sum(0)', "pass"),
 ("length of a side at the wrong edge", "flow", "edges = np.append(lat+dlat/2, lat[-1]-dlat/2)", "edges = np.append(lat-dlat/2, lat[-1]-dlat/2)"),
 ("no side shrinks to the north", "flow", "np.cos(r(np.clip(edges,-90,90)))", "np.cos(r(0*edges+lat.mean()))"),
 ("wind at the end of a step", "flow", "m = (j+.5)/parts", "m = (j+1)/parts"),
 ("water jumps at the step", "flow", "mix(w0,w1,(j+1)/parts)", "mix(w0,w1,(j+.9)/parts)"),
 ("outer side has no wind", "flow", 'n = np.pad(n, [(0,0),(1,1),(0,0)], mode="edge")', 'n = np.pad(n, [(0,0),(1,1),(0,0)])'),
]
def one(x):
    np.seterr(all="ignore")
    try: return x[0], [c for c, _ in exam.failing(exam.load(*x[1:]))]
    except AssertionError as e: return x[0], [f"NOT APPLIED: {e}"]
if __name__ == "__main__":
    with Pool(5) as p:
        for name, n in p.imap(one, MINE): print(f"{name:38}{', '.join(n) or 'NOBODY'}", flush=True)
