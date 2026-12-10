import dataclasses

from ndsl import Local, LocalState
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.typing import Float, Int


@dataclasses.dataclass
class GF2020Locals(LocalState):
    """GF2020 workspace fields shared by source-ordered runtime stages."""

    gf_temperature: Local = dataclasses.field(
        metadata={
            "name": "gf_temperature",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    gf_vapor: Local = dataclasses.field(
        metadata={
            "name": "gf_vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    gf_pressure: Local = dataclasses.field(
        metadata={
            "name": "gf_pressure",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    gf_height: Local = dataclasses.field(
        metadata={
            "name": "gf_height",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    gf_pressure_mb: Local = dataclasses.field(
        metadata={
            "name": "gf_pressure_mb",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "mbar",
            "dtype": Float,
        }
    )
    gf_surface_pressure_mb: Local = dataclasses.field(
        metadata={
            "name": "gf_surface_pressure_mb",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "mbar",
            "dtype": Float,
        }
    )
    gf_land_fraction_ocean_form: Local = dataclasses.field(
        metadata={
            "name": "gf_land_fraction_ocean_form",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )

    plume_error: Local = dataclasses.field(
        metadata={
            "name": "plume_error",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    active_column: Local = dataclasses.field(
        metadata={
            "name": "active_column",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Int,
        }
    )

    # Vertical accumulations use 2D propagation fields where required.
    accumulated_precipitation: Local = dataclasses.field(
        metadata={
            "name": "accumulated_precipitation",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )

    gf_interface_height: Local = dataclasses.field(
        metadata={
            "name": "gf_interface_height",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    gf_interface_pressure_mb: Local = dataclasses.field(
        metadata={
            "name": "gf_interface_pressure_mb",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "mbar",
            "dtype": Float,
        }
    )

    # cup_env/cup_env_clev workspace (CUP_gf lines 1570-1607).
    saturation_mixing_ratio: Local = dataclasses.field(
        metadata={
            "name": "saturation_mixing_ratio",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    moist_static_energy: Local = dataclasses.field(
        metadata={
            "name": "moist_static_energy",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    saturated_moist_static_energy: Local = dataclasses.field(
        metadata={
            "name": "saturated_moist_static_energy",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    cloud_mixing_ratio: Local = dataclasses.field(
        metadata={
            "name": "cloud_mixing_ratio",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    cloud_saturation_mixing_ratio: Local = dataclasses.field(
        metadata={
            "name": "cloud_saturation_mixing_ratio",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    cloud_moist_static_energy: Local = dataclasses.field(
        metadata={
            "name": "cloud_moist_static_energy",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    cloud_saturated_moist_static_energy: Local = dataclasses.field(
        metadata={
            "name": "cloud_saturated_moist_static_energy",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    cloud_height: Local = dataclasses.field(
        metadata={
            "name": "cloud_height",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    cloud_pressure: Local = dataclasses.field(
        metadata={
            "name": "cloud_pressure",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    cloud_temperature: Local = dataclasses.field(
        metadata={
            "name": "cloud_temperature",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    cloud_gamma: Local = dataclasses.field(
        metadata={
            "name": "cloud_gamma",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
