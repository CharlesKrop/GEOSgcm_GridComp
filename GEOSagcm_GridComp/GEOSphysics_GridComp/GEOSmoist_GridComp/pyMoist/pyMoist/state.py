import dataclasses

from ndsl import Quantity, State
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.typing import Float

from pyMoist.convection.state import ConvectionState
from pyMoist.microphysics.state import MicrophysicsState


@dataclasses.dataclass
class Atmos(State):
    """Atmospheric fields at layer centers and interfaces."""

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
            "name": "geopotential_height_interface",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    t: Quantity = dataclasses.field(
        metadata={
            "name": "t",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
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
    omega: Quantity = dataclasses.field(
        metadata={
            "name": "omega",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa s-1",
            "dtype": Float,
        }
    )
    scalar_diffusivity_interface: Quantity | None = dataclasses.field(
        metadata={
            "name": "scalar_diffusivity_interface",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "m2 s-1",
            "dtype": Float,
        }
    )
    w: Quantity = dataclasses.field(
        metadata={
            "name": "velocity",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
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


@dataclasses.dataclass
class Grid(State):
    """Horizontal grid geometry and diagnosed grid-cell properties."""

    area: Quantity = dataclasses.field(
        metadata={
            "name": "area",
            "dims": [I_DIM, J_DIM],
            "units": "m2",
            "dtype": Float,
        }
    )
    convection_fraction: Quantity = dataclasses.field(
        metadata={
            "name": "convection_fraction",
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
    latitude: Quantity = dataclasses.field(
        metadata={
            "name": "latitude",
            "dims": [I_DIM, J_DIM],
            "units": "radians",
            "dtype": Float,
        }
    )
    longitude: Quantity = dataclasses.field(
        metadata={
            "name": "longitude",
            "dims": [I_DIM, J_DIM],
            "units": "radians",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class Surface(State):
    """Surface forcing shared by moist schemes."""

    land_fraction: Quantity = dataclasses.field(
        metadata={
            "name": "land_fraction",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    sensible_heat_flux: Quantity | None = dataclasses.field(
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
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    surface_geopotential_height: Quantity = dataclasses.field(
        metadata={
            "name": "surface_geopotential_height",
            "dims": [I_DIM, J_DIM],
            "units": "m2 s-2",
            "dtype": Float,
        }
    )
    t_2m: Quantity = dataclasses.field(
        metadata={
            "name": "t_2m",
            "dims": [I_DIM, J_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    specific_humidity_2m: Quantity = dataclasses.field(
        metadata={
            "name": "specific_humidity_2m",
            "dims": [I_DIM, J_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    t: Quantity = dataclasses.field(
        metadata={
            "name": "surface_t",
            "dims": [I_DIM, J_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    specific_humidity: Quantity = dataclasses.field(
        metadata={
            "name": "surface_specific_humidity",
            "dims": [I_DIM, J_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class BoundaryLayer(State):
    """Boundary-layer and lower-tropospheric diagnostics."""

    lower_tropospheric_stability: Quantity = dataclasses.field(
        metadata={
            "name": "lower_tropospheric_stability",
            "dims": [I_DIM, J_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    estimated_inversion_strength: Quantity = dataclasses.field(
        metadata={
            "name": "estimated_inversion_strength",
            "dims": [I_DIM, J_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    boundary_layer_level_for_uw_shallow_conv: Quantity | None = dataclasses.field(
        metadata={
            "name": "boundary_layer_level_for_uw_shallow_conv",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class DynamicsInput(State):
    """Atmospheric fields at the beginning of the dynamics time step."""

    p_interface: Quantity = dataclasses.field(
        metadata={
            "name": "p_interface_timestep_start",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    t: Quantity = dataclasses.field(
        metadata={
            "name": "t_timestep_start",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    u: Quantity = dataclasses.field(
        metadata={
            "name": "u_timestep_start",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    v: Quantity = dataclasses.field(
        metadata={
            "name": "v_timestep_start",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    vapor: Quantity = dataclasses.field(
        metadata={
            "name": "vapor_timestep_start",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class Forcing(State):
    """Dynamics, radiation and boundary-layer forcing at layer centers."""

    dt_dt_dynamics: Quantity = dataclasses.field(
        metadata={
            "name": "dt_dt_dynamics",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    vapor_dynamics: Quantity = dataclasses.field(
        metadata={
            "name": "vapor_dynamics",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    dt_dt_shortwave: Quantity = dataclasses.field(
        metadata={
            "name": "dt_dt_shortwave",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    dt_dt_longwave: Quantity = dataclasses.field(
        metadata={
            "name": "dt_dt_longwave",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    dt_dt_boundary_layer: Quantity = dataclasses.field(
        metadata={
            "name": "dt_dt_boundary_layer",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    vapor_boundary_layer: Quantity = dataclasses.field(
        metadata={
            "name": "vapor_boundary_layer",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class MixingRatio(State):
    """Water-vapor and hydrometeor mixing ratios."""

    vapor: Quantity = dataclasses.field(
        metadata={
            "name": "vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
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
    convective_liquid: Quantity = dataclasses.field(
        metadata={
            "name": "convective_liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    convective_ice: Quantity = dataclasses.field(
        metadata={
            "name": "convective_ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    rain: Quantity = dataclasses.field(
        metadata={
            "name": "rain",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    snow: Quantity = dataclasses.field(
        metadata={
            "name": "snow",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    graupel: Quantity = dataclasses.field(
        metadata={
            "name": "graupel",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class CloudFraction(State):
    """Large-scale and convective cloud fractions."""

    large_scale: Quantity = dataclasses.field(
        metadata={
            "name": "large_scale_cloud_fraction",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    convective: Quantity = dataclasses.field(
        metadata={
            "name": "convective_cloud_fraction",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class Concentration(State):
    """Cloud-droplet and ice-crystal number concentrations."""

    liquid: Quantity = dataclasses.field(
        metadata={
            "name": "liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-3",
            "dtype": Float,
        }
    )
    ice: Quantity = dataclasses.field(
        metadata={
            "name": "ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-3",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class PhysicsState(State):
    """Fields shared by moist parameterizations and their scheme substates."""

    atmos: Atmos
    grid_data: Grid
    surface: Surface
    boundary_layer: BoundaryLayer
    dynamics_input: DynamicsInput
    forcing: Forcing
    mixing_ratio: MixingRatio
    cloud_fraction: CloudFraction
    concentration: Concentration
    convection_state: ConvectionState
    microphysics_state: MicrophysicsState
