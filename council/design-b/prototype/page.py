"""Write the page, read it back from the file, and compare with the film."""
import base64
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from book import PROCESSES
from film import books, frames, rhine

OUT = Path.home() / "wam2layers/council/designs/B/prototype/rhine.html"
EDGE = {"name": "edge", "equation": "kg = all of it", "words": "Water in the outer ring of cells has left the map.", "code": ""}


def main():
    w, n, tag = rhine()
    runs, films = {}, {}
    for mixing in (0, 3, 10):
        film = list(frames(books(w, 0, n, 600, mixing), tag))
        x = np.array([[f[0], *f[1].values()] for f in film]).sum(axis=2) / w.area  # both layers together
        unit = np.maximum(abs(x).max(axis=(0, 2, 3)), 1e-12) / 32767  # one unit for each process
        numbers = np.round(x / unit[:, None, None]).astype("<i2")
        runs[f"mixing {mixing}"] = {"unit": unit.tolist(), "numbers": base64.b64encode(gzip.compress(numbers.tobytes())).decode()}
        films[f"mixing {mixing}"] = x
    names = [p for p in film[0][1]]
    info = [EDGE if p == "edge" else {"name": p, "equation": PROCESSES[p].equation, "words": PROCESSES[p].words, "code": PROCESSES[p].code} for p in names]
    end = pd.Timestamp(w.ds.time.values[n])
    times = [str(end - pd.Timedelta(minutes=10 * i))[:16] for i in range(len(x))]
    content = dict(frames=len(x), rows=x.shape[2], columns=x.shape[3], processes=info, runs=runs, times=times, cell=20 * 41 + 24,
                   lat=w.ds.latitude.values.tolist(), lon=w.ds.longitude.values.tolist())
    text = Path(__file__).with_name("page.html").read_text().replace("FILM", json.dumps(content).replace("<", "\\u003c"), 1)
    OUT.write_text(text)
    # from the file, not from memory
    text = OUT.read_text()
    back = json.loads(re.search(r'id="film">(.*?)</script>', text, re.S)[1])
    for name, x in films.items():
        run = back["runs"][name]
        y = np.frombuffer(gzip.decompress(base64.b64decode(run["numbers"])), "<i2").reshape(x.shape) * np.array(run["unit"])[:, None, None]
        print(f"{name}: page against film {abs(y - x).max() / x[:, 0].max():.1e} of the largest; evaporation found {-x[:, names.index('evaporation') + 1].sum():.3f}")
    print(f"{len(text) / 1e6:.1f} MB; loads from elsewhere: {re.findall(r'(?:src|href)=|https?:', text)}")


if __name__ == "__main__":
    main()
