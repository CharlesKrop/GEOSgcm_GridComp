import dataclasses

from ndsl import Quantity, State
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.typing import Float, Int


@dataclasses.dataclass
class GF2020State(State):
    """Host state and GF2020 feedbacks mapped from GF2020_INTERFACE.

    Level-order convention: NDSL levels are 0-based. Fortran column levels
    are mapped by the vertical flip boundary as k_python = flip(k_fortran)-1
    at the interface/translator layer.
    """

    longitude: Quantity = dataclasses.field(
        metadata={
            "name": "longitude",
            "dims": [I_DIM, J_DIM],
            "units": "degrees",
            "dtype": Float,
        }
    )
    latitude: Quantity = dataclasses.field(
        metadata={
            "name": "latitude",
            "dims": [I_DIM, J_DIM],
            "units": "degrees",
            "dtype": Float,
        }
    )
    area: Quantity = dataclasses.field(
        metadata={"name": "area", "dims": [I_DIM, J_DIM], "units": "m2", "dtype": Float}
    )
    land_fraction: Quantity = dataclasses.field(
        metadata={
            "name": "land_fraction",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    surface_pressure: Quantity = dataclasses.field(
        metadata={
            "name": "surface_pressure",
            "dims": [I_DIM, J_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    surface_temperature: Quantity = dataclasses.field(
        metadata={
            "name": "surface_temperature",
            "dims": [I_DIM, J_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    surface_vapor: Quantity = dataclasses.field(
        metadata={
            "name": "surface_vapor",
            "dims": [I_DIM, J_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    air_temperature_at_screen_height: Quantity = dataclasses.field(
        metadata={
            "name": "air_temperature_at_screen_height",
            "dims": [I_DIM, J_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    water_vapor_at_screen_height: Quantity = dataclasses.field(
        metadata={
            "name": "water_vapor_at_screen_height",
            "dims": [I_DIM, J_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    sensible_heat_flux: Quantity = dataclasses.field(
        metadata={
            "name": "sensible_heat_flux",
            "dims": [I_DIM, J_DIM],
            "units": "W m-2",
            "dtype": Float,
        }
    )
    evaporation: Quantity = dataclasses.field(
        metadata={
            "name": "evaporation",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    surface_geopotential: Quantity = dataclasses.field(
        metadata={
            "name": "surface_geopotential",
            "dims": [I_DIM, J_DIM],
            "units": "m2 s-2",
            "dtype": Float,
        }
    )
    pbl_index: Quantity = dataclasses.field(
        metadata={
            "name": "pbl_index",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    convective_fraction: Quantity = dataclasses.field(
        metadata={
            "name": "convective_fraction",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    surface_type: Quantity = dataclasses.field(
        metadata={
            "name": "surface_type",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    stochastic_sigma: Quantity = dataclasses.field(
        metadata={
            "name": "stochastic_sigma",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )

    p_interface: Quantity = dataclasses.field(
        metadata={
            "name": "p_interface",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    z_interface: Quantity = dataclasses.field(
        metadata={
            "name": "z_interface",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    p_interface_dynamics: Quantity = dataclasses.field(
        metadata={
            "name": "p_interface_dynamics",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )

    p_mid: Quantity = dataclasses.field(
        metadata={
            "name": "p_mid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    z_mid: Quantity = dataclasses.field(
        metadata={
            "name": "z_mid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    exner: Quantity = dataclasses.field(
        metadata={
            "name": "exner",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    mass: Quantity = dataclasses.field(
        metadata={
            "name": "mass",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2",
            "dtype": Float,
        }
    )
    scalar_diffusivity: Quantity = dataclasses.field(
        metadata={
            "name": "scalar_diffusivity",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m2 s-1",
            "dtype": Float,
        }
    )

    temperature: Quantity = dataclasses.field(
        metadata={
            "name": "temperature",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    potential_temperature: Quantity = dataclasses.field(
        metadata={
            "name": "potential_temperature",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    vapor: Quantity = dataclasses.field(
        metadata={
            "name": "vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    u: Quantity = dataclasses.field(
        metadata={
            "name": "u",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    v: Quantity = dataclasses.field(
        metadata={
            "name": "v",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    vertical_velocity: Quantity = dataclasses.field(
        metadata={
            "name": "vertical_velocity",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    omega: Quantity = dataclasses.field(
        metadata={
            "name": "omega",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa s-1",
            "dtype": Float,
        }
    )
    buoyancy: Quantity = dataclasses.field(
        metadata={
            "name": "buoyancy",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )
    large_scale_liquid: Quantity = dataclasses.field(
        metadata={
            "name": "large_scale_liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    large_scale_ice: Quantity = dataclasses.field(
        metadata={
            "name": "large_scale_ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    cloud_fraction: Quantity = dataclasses.field(
        metadata={
            "name": "cloud_fraction",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    activated_liquid_number: Quantity = dataclasses.field(
        metadata={
            "name": "activated_liquid_number",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-3",
            "dtype": Float,
        }
    )

    vapor_dynamics: Quantity = dataclasses.field(
        metadata={
            "name": "vapor_dynamics",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    temperature_dynamics: Quantity = dataclasses.field(
        metadata={
            "name": "temperature_dynamics",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    u_dynamics: Quantity = dataclasses.field(
        metadata={
            "name": "u_dynamics",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    v_dynamics: Quantity = dataclasses.field(
        metadata={
            "name": "v_dynamics",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )

    shortwave_forcing: Quantity = dataclasses.field(
        metadata={
            "name": "shortwave_forcing",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    longwave_forcing: Quantity = dataclasses.field(
        metadata={
            "name": "longwave_forcing",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    boundary_layer_vapor_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "boundary_layer_vapor_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    boundary_layer_temperature_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "boundary_layer_temperature_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    dynamic_temperature_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "dynamic_temperature_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    dynamic_vapor_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "dynamic_vapor_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )

    # Thermodynamic and momentum feedbacks from GF2020_DRV to the host.
    temperature_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "temperature_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    vapor_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "vapor_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    cloud_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "cloud_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    u_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "u_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )
    v_tendency: Quantity = dataclasses.field(
        metadata={
            "name": "v_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )

    surface_precipitation: Quantity = dataclasses.field(
        metadata={
            "name": "surface_precipitation",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    lightning_density: Quantity = dataclasses.field(
        metadata={
            "name": "lightning_density",
            "dims": [I_DIM, J_DIM],
            "units": "flashes km-2 s-1",
            "dtype": Float,
        }
    )
