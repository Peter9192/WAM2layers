"""The two-layer file format, which names the layers instead of using a dimension.

Inside the model, every variable with layers has a `layer` dimension, from the bottom
up. Files with two layers keep the names they always had, such as `s_lower` and
`s_upper`.
"""

import xarray as xr

LAYERS = ["lower", "upper"]

# Each variable with a layer dimension, and its name in the two-layer format
TWO_LAYER_NAMES = {
    "s": "s_{}",
    "fx": "fx_{}",
    "fy": "fy_{}",
    "fx_east": "fx_east_{}",
    "fy_south": "fy_south_{}",
    "s_track_restart": "s_track_{}_restart",
    "p_track": "p_track_{}",
}


def two_layer_names(name: str) -> list[str]:
    """Return the names of the lower and upper layer of a variable."""
    return [TWO_LAYER_NAMES[name].format(layer) for layer in LAYERS]


# The fluxes through the sides of the cells, if preprocessing gave those (face_fluxes)
AT_SIDES = {"fx_east": "fx", "fy_south": "fy"}


def with_layers(ds: xr.Dataset) -> xr.Dataset:
    """Return the data with a layer dimension, and with fx and fy also at the sides."""
    ds = from_two_layers(ds)
    return ds.rename({k: v for k, v in AT_SIDES.items() if k in ds})


def from_two_layers(ds: xr.Dataset) -> xr.Dataset:
    """Combine the lower and upper layer of each variable along a layer dimension."""
    for name in TWO_LAYER_NAMES:
        names = two_layer_names(name)
        if set(names) <= set(ds):
            layers = xr.concat(
                [ds[n] for n in names], "layer", combine_attrs="drop_conflicts"
            )
            ds = ds.drop_vars(names).assign({name: layers})
    return ds


def to_two_layers(ds: xr.Dataset) -> xr.Dataset:
    """Split each variable with a layer dimension into a lower and an upper layer."""
    if ds.sizes.get("layer", 2) != 2:
        raise ValueError(f"The two-layer format can't hold {ds.sizes['layer']} layers")
    for name in TWO_LAYER_NAMES:
        if name in ds:
            layers = ds[name].drop_vars("layer", errors="ignore")
            layers = dict(zip(two_layer_names(name), layers.transpose("layer", ...)))
            ds = ds.drop_vars(name).assign(layers)
    return ds
