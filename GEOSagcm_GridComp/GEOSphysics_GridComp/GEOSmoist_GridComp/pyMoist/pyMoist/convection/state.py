import dataclasses

from ndsl import Quantity, State
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.typing import Float

from pyMoist.convection.gf.state import GFState


@dataclasses.dataclass
class DeepConvectionTendencies(State):
    """Deep-convection tendencies and detrainment number diagnostics."""

    u: Quantity = dataclasses.field(
        metadata={
            "name": "deep_u_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )
    v: Quantity = dataclasses.field(
        metadata={
            "name": "deep_v_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )
    t: Quantity = dataclasses.field(
        metadata={
            "name": "deep_t_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    vapor: Quantity = dataclasses.field(
        metadata={
            "name": "deep_vapor_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    liquid: Quantity = dataclasses.field(
        metadata={
            "name": "deep_liquid_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    ice: Quantity = dataclasses.field(
        metadata={
            "name": "deep_ice_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    cloud_fraction: Quantity = dataclasses.field(
        metadata={
            "name": "deep_cloud_fraction_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )
    droplet_number: Quantity = dataclasses.field(
        metadata={
            "name": "deep_droplet_number_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-3 s-1",
            "dtype": Float,
        }
    )
    ice_number: Quantity = dataclasses.field(
        metadata={
            "name": "deep_ice_number_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-3 s-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class DeepConvectionCloud(State):
    """Deep-convection cloud and mass-flux exports."""

    cloud_base_mass_flux: Quantity = dataclasses.field(
        metadata={
            "name": "deep_cloud_base_mass_flux",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    updraft_mass_flux: Quantity = dataclasses.field(
        metadata={
            "name": "deep_updraft_mass_flux",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    detrained_mass_flux: Quantity = dataclasses.field(
        metadata={
            "name": "deep_detrained_mass_flux",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    condensate_source: Quantity = dataclasses.field(
        metadata={
            "name": "deep_condensate_source",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    precipitation_generated: Quantity = dataclasses.field(
        metadata={
            "name": "deep_precipitation_generated",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    updraft_fraction: Quantity = dataclasses.field(
        metadata={
            "name": "deep_updraft_fraction",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    omega_updraft: Quantity = dataclasses.field(
        metadata={
            "name": "deep_omega_updraft",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "hPa s-1",
            "dtype": Float,
        }
    )
    condensate: Quantity = dataclasses.field(
        metadata={
            "name": "deep_condensate",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    total_water_flux: Quantity = dataclasses.field(
        metadata={
            "name": "deep_total_water_flux",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "kg kg-1 m s-1",
            "dtype": Float,
        }
    )
    ice_fraction: Quantity | None = dataclasses.field(
        metadata={
            "name": "deep_ice_fraction",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    water_path: Quantity | None = dataclasses.field(
        metadata={
            "name": "deep_cloud_water_path",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class DeepConvectionPrecipitation(State):
    """Deep-convection precipitation rate, sources and phase-separated fluxes.

    The precipitation flux arrays include the top interface.
    """

    surface_rate: Quantity = dataclasses.field(
        metadata={
            "name": "deep_precipitation_rate",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    rain_source: Quantity | None = dataclasses.field(
        metadata={
            "name": "deep_rain_source",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    evaporation: Quantity = dataclasses.field(
        metadata={
            "name": "deep_precipitation_evaporation",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    sublimation: Quantity = dataclasses.field(
        metadata={
            "name": "deep_precipitation_sublimation",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    liquid_flux: Quantity = dataclasses.field(
        metadata={
            "name": "deep_liquid_precipitation_flux",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    ice_flux: Quantity = dataclasses.field(
        metadata={
            "name": "deep_ice_precipitation_flux",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class DeepConvectionFillTendencies(State):
    """Optional mixing-ratio tendency corrections made after deep convection."""

    vapor: Quantity | None = dataclasses.field(
        metadata={
            "name": "deep_fill_vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    large_scale_liquid: Quantity | None = dataclasses.field(
        metadata={
            "name": "deep_fill_large_scale_liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    convective_liquid: Quantity | None = dataclasses.field(
        metadata={
            "name": "deep_fill_convective_liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    large_scale_ice: Quantity | None = dataclasses.field(
        metadata={
            "name": "deep_fill_large_scale_ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    convective_ice: Quantity | None = dataclasses.field(
        metadata={
            "name": "deep_fill_convective_ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class ConvectionState(State):
    """Convection-produced fields and scheme-specific state."""

    deep_tendencies: DeepConvectionTendencies
    deep_cloud: DeepConvectionCloud
    deep_precipitation: DeepConvectionPrecipitation
    deep_fill_tendencies: DeepConvectionFillTendencies
    gf_state: GFState
