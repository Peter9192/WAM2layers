"""Rewrite a v3 config file in the new format, keeping its comments.

Usage: python trailblaze/upgrade_config.py config.yaml [more.yaml ...]

The settings of the raw data go under `raw_data:`, those of the forcing data under
`forcing_data:`, where the first of them was; output_folder becomes output_data.
"""

import re
import sys

import yaml

RAW = {"filename_template": "location", "calendar": "calendar"}
RAW |= {name: name for name in ["input_frequency", "level_type", "levels"]}
FORCING = {
    "preprocessed_data_folder": "store",
    "preprocess_start_date": "start_date",
    "preprocess_end_date": "end_date",
}
FORCING |= {
    name: name
    for name in [
        "parallel_preprocess",
        "parallel_processes",
        "layer_boundaries",
        "face_fluxes",
        "level_layer_boundary",
        "pressure_boundary_factor",
        "pressure_boundary_offset",
    ]
}


def upgrade(text: str, dataset: str = "era5") -> str:
    settings = yaml.safe_load(text)
    if "raw_data" in settings:
        return text
    raw = {"dataset": dataset}
    forcing = {}
    lines, first = [], {}
    for line in text.splitlines():
        match = re.match(r"([a-z_]+):", line)
        name = match.group(1) if match else None
        for old, new, section, label in [
            (RAW, raw, "raw", "raw_data"),
            (FORCING, forcing, "forcing", "forcing_data"),
        ]:
            if name in old:
                value = settings[name]
                if name == "preprocessed_data_folder" and str(value).startswith("http"):
                    new["source"] = value
                else:
                    new[old[name]] = value
                if section not in first:
                    first[section] = len(lines)
                    lines.append(f"<{label}>")
                break
        else:
            lines.append(line.replace("output_folder:", "output_data:", 1))

    # the forcing period is by default the tracking period
    for key in ["start", "end"]:
        if forcing.get(f"{key}_date") == settings.get(f"tracking_{key}_date"):
            forcing.pop(f"{key}_date", None)

    def block(label, values):
        lines = [
            f"{k}: "
            + yaml.safe_dump(v, default_flow_style=True, width=200)
            .strip()
            .removesuffix("...")
            .strip()
            for k, v in values.items()
        ]
        return f"{label}:\n" + "".join(f"  {line}\n" for line in lines)

    text = "\n".join(lines) + "\n"
    text = text.replace("<raw_data>", block("raw_data", raw).rstrip())
    return text.replace("<forcing_data>", block("forcing_data", forcing).rstrip())


if __name__ == "__main__":
    for path in sys.argv[1:]:
        with open(path) as f:
            text = f.read()
        dataset = "ukesm" if "ukesm" in path else "era5"
        with open(path, "w") as f:
            f.write(upgrade(text, dataset))
