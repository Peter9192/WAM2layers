import json
import sys
import urllib.parse
import urllib.request

S = "https://api.stac.esgf.ceda.ac.uk/search"
src, exp = sys.argv[1], sys.argv[2]
vars_ = ["hus", "ua", "va", "ps", "huss", "uas", "vas", "pr", "hfls", "evspsbl", "ta"]
flt = f"\"cmip7:source_id\"='{src}' AND \"cmip7:experiment_id\"='{exp}'"
for v in vars_:
    q = urllib.parse.urlencode(
        {
            "collections": "CMIP7",
            "limit": "100",
            "filter-lang": "cql2-text",
            "filter": flt + f" AND \"cmip7:variable_id\"='{v}'",
        }
    )
    d = json.load(urllib.request.urlopen(S + "?" + q, timeout=180))
    for f in d["features"]:
        p = f["properties"]
        if p["cmip7:frequency"] in ("mon", "fx"):
            continue
        a2021 = [
            (k, a["file:size"])
            for k, a in f["assets"].items()
            if "2021" in k.split("_")[-1]
        ]
        print(
            p["cmip7:frequency"],
            p["cmip7:variable_branded_name"],
            p["cmip7:variant_label"],
            p["start_datetime"][:10],
            p["end_datetime"][:10],
            f"nfiles={len(f['assets'])}",
            f"total={p['size'] / 1e9:.0f}GB",
            "2021:",
            [(k[-30:], round(s / 1e9, 2)) for k, s in a2021],
        )
