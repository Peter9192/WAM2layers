"""Which variable is what, for each dataset. The only place that names one."""

from .cmip6 import cmip6
from .era5 import era5

__all__ = ["cmip6", "era5"]
