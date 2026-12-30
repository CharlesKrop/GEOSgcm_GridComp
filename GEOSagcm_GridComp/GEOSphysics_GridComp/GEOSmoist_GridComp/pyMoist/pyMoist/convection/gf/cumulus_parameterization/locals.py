import dataclasses

from ndsl import Local, LocalState
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.typing import Float, Int

from pyMoist.convection_tracers import CONVECTION_TRACER_DIM


PLUME_DIM = "gf_plume"


@dataclasses.dataclass
class PlumeSurfaceLocals:
    """Prepared surface quantities shared with the plume loop."""

    pressure: Local = dataclasses.field(
        metadata={
            "name": "pressure",
            "dims": [I_DIM, J_DIM],
            "units": "hPa",
            "dtype": Float,
        }
    )
    topography: Local = dataclasses.field(
        metadata={
            "name": "topography",
            "dims": [I_DIM, J_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    longitude: Local = dataclasses.field(
        metadata={
            "name": "longitude",
            "dims": [I_DIM, J_DIM],
            "units": "degrees",
            "dtype": Float,
        }
    )
    latitude: Local = dataclasses.field(
        metadata={
            "name": "latitude",
            "dims": [I_DIM, J_DIM],
            "units": "degrees",
            "dtype": Float,
        }
    )
    sensible_heat_flux: Local = dataclasses.field(
        metadata={
            "name": "sensible_heat_flux",
            "dims": [I_DIM, J_DIM],
            "units": "W m-2",
            "dtype": Float,
        }
    )
    latent_heat_flux: Local = dataclasses.field(
        metadata={
            "name": "latent_heat_flux",
            "dims": [I_DIM, J_DIM],
            "units": "W m-2",
            "dtype": Float,
        }
    )
    velocity_scale: Local = dataclasses.field(
        metadata={
            "name": "velocity_scale",
            "dims": [I_DIM, J_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    t_excess: Local = dataclasses.field(
        metadata={
            "name": "t_excess",
            "dims": [I_DIM, J_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    vapor_excess: Local = dataclasses.field(
        metadata={
            "name": "vapor_excess",
            "dims": [I_DIM, J_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    last_error: Local = dataclasses.field(
        metadata={
            "name": "last_error",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Int,
        }
    )


@dataclasses.dataclass
class PlumeEnvironmentLocals:
    """Bottom-to-top profiles prepared for the plume loop and feedback."""

    height: Local = dataclasses.field(
        metadata={
            "name": "height",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    pressure: Local = dataclasses.field(
        metadata={
            "name": "pressure",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "hPa",
            "dtype": Float,
        }
    )
    density: Local = dataclasses.field(
        metadata={
            "name": "density",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-3",
            "dtype": Float,
        }
    )
    t: Local = dataclasses.field(
        metadata={
            "name": "t",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    vapor: Local = dataclasses.field(
        metadata={
            "name": "vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    current_vapor: Local = dataclasses.field(
        metadata={
            "name": "current_vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    u: Local = dataclasses.field(
        metadata={
            "name": "u",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    v: Local = dataclasses.field(
        metadata={
            "name": "v",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    mass: Local = dataclasses.field(
        metadata={
            "name": "mass",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2",
            "dtype": Float,
        }
    )
    buoyancy: Local = dataclasses.field(
        metadata={
            "name": "buoyancy",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    ice: Local = dataclasses.field(
        metadata={
            "name": "ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    liquid: Local = dataclasses.field(
        metadata={
            "name": "liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    cloud_fraction: Local = dataclasses.field(
        metadata={
            "name": "cloud_fraction",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    t_advected: Local = dataclasses.field(
        metadata={
            "name": "t_advected",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    vapor_advected: Local = dataclasses.field(
        metadata={
            "name": "vapor_advected",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    temperature_perturbation: Local = dataclasses.field(
        metadata={
            "name": "temperature_perturbation",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    omega: Local = dataclasses.field(
        metadata={
            "name": "omega",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa s-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class PlumeFeedbackLocals:
    """Feedback work initialized before the plume loop and used afterwards."""

    vapor_fix: Local = dataclasses.field(
        metadata={
            "name": "vapor_fix",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    vapor_tendency: Local = dataclasses.field(
        metadata={
            "name": "vapor_tendency",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class CumulusParameterizationLocals(LocalState):
    """Workspace shared by cumulus preprocessing, the core, and postprocessing.

    Three-dimensional driver inputs use bottom-to-top vertical indexing.
    ``dz`` and ``air_density`` retain the host's top-to-bottom indexing.
    The plume data dimension follows Fortran's deep, shallow, mid order.
    Cloud-top levels are zero-based in the bottom-to-top driver grid. The
    plume loop accumulates ``precipitation_rate`` and leaves its shared
    evaporation and precipitation-flux profiles in the corresponding locals.
    """

    plume_surface: PlumeSurfaceLocals
    plume_environment: PlumeEnvironmentLocals
    feedback: PlumeFeedbackLocals

    aerosol_optical_thickness: Local = dataclasses.field(
        metadata={
            "name": "aerosol_optical_thickness",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    surface_t: Local = dataclasses.field(
        metadata={
            "name": "surface_t",
            "dims": [I_DIM, J_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    surface_pressure: Local = dataclasses.field(
        metadata={
            "name": "surface_pressure",
            "dims": [I_DIM, J_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    surface_moisture_flux: Local = dataclasses.field(
        metadata={
            "name": "surface_moisture_flux",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    surface_heat_flux: Local = dataclasses.field(
        metadata={
            "name": "surface_heat_flux",
            "dims": [I_DIM, J_DIM],
            "units": "K m s-1",
            "dtype": Float,
        }
    )
    topography: Local = dataclasses.field(
        metadata={
            "name": "topography",
            "dims": [I_DIM, J_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    ocean_fraction: Local = dataclasses.field(
        metadata={
            "name": "ocean_fraction",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    grid_length: Local = dataclasses.field(
        metadata={
            "name": "grid_length",
            "dims": [I_DIM, J_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    pbl_level: Local = dataclasses.field(
        metadata={
            "name": "pbl_level",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    column_saturation: Local = dataclasses.field(
        metadata={
            "name": "column_saturation",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    convection_fraction: Local = dataclasses.field(
        metadata={
            "name": "convection_fraction",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    surface_type: Local = dataclasses.field(
        metadata={
            "name": "surface_type",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    stochastic_multiplier: Local = dataclasses.field(
        metadata={
            "name": "stochastic_multiplier",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    lightning_density: Local = dataclasses.field(
        metadata={
            "name": "lightning_density",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    work_function_0: Local = dataclasses.field(
        metadata={
            "name": "work_function_0",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    work_function_1: Local = dataclasses.field(
        metadata={
            "name": "work_function_1",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    work_function_2: Local = dataclasses.field(
        metadata={
            "name": "work_function_2",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    work_function_3: Local = dataclasses.field(
        metadata={
            "name": "work_function_3",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    work_function_boundary_layer: Local = dataclasses.field(
        metadata={
            "name": "work_function_boundary_layer",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    work_function_inhibition: Local = dataclasses.field(
        metadata={
            "name": "work_function_inhibition",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    timescale_boundary_layer: Local = dataclasses.field(
        metadata={
            "name": "timescale_boundary_layer",
            "dims": [I_DIM, J_DIM],
            "units": "s",
            "dtype": Float,
        }
    )
    timescale_deep: Local = dataclasses.field(
        metadata={
            "name": "timescale_deep",
            "dims": [I_DIM, J_DIM],
            "units": "s",
            "dtype": Float,
        }
    )
    timescale_mid: Local = dataclasses.field(
        metadata={
            "name": "timescale_mid",
            "dims": [I_DIM, J_DIM],
            "units": "s",
            "dtype": Float,
        }
    )

    t: Local = dataclasses.field(
        metadata={
            "name": "t",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    p: Local = dataclasses.field(
        metadata={
            "name": "p",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    vapor: Local = dataclasses.field(
        metadata={
            "name": "vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    current_vapor: Local = dataclasses.field(
        metadata={
            "name": "current_vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    u: Local = dataclasses.field(
        metadata={
            "name": "u",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    v: Local = dataclasses.field(
        metadata={
            "name": "v",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    omega: Local = dataclasses.field(
        metadata={
            "name": "omega",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa s-1",
            "dtype": Float,
        }
    )
    layer_height: Local = dataclasses.field(
        metadata={
            "name": "layer_height",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    edge_height: Local = dataclasses.field(
        metadata={
            "name": "edge_height",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    mass: Local = dataclasses.field(
        metadata={
            "name": "mass",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2",
            "dtype": Float,
        }
    )
    diffusivity: Local = dataclasses.field(
        metadata={
            "name": "diffusivity",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m2 s-1",
            "dtype": Float,
        }
    )
    ccn: Local = dataclasses.field(
        metadata={
            "name": "ccn",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "cm-3",
            "dtype": Float,
        }
    )
    liquid: Local = dataclasses.field(
        metadata={
            "name": "liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    ice: Local = dataclasses.field(
        metadata={
            "name": "ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    cloud_fraction: Local = dataclasses.field(
        metadata={
            "name": "cloud_fraction",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    buoyancy_excess: Local = dataclasses.field(
        metadata={
            "name": "buoyancy_excess",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    w_subgrid_deep: Local = dataclasses.field(
        metadata={
            "name": "w_subgrid_deep",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    w_subgrid_mid: Local = dataclasses.field(
        metadata={
            "name": "w_subgrid_mid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    w_subgrid_shallow: Local = dataclasses.field(
        metadata={
            "name": "w_subgrid_shallow",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    grid_forcing_t: Local = dataclasses.field(
        metadata={
            "name": "grid_forcing_t",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    grid_forcing_vapor: Local = dataclasses.field(
        metadata={
            "name": "grid_forcing_vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    advective_forcing_t: Local = dataclasses.field(
        metadata={
            "name": "advective_forcing_t",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    subgrid_forcing_t: Local = dataclasses.field(
        metadata={
            "name": "subgrid_forcing_t",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    subgrid_forcing_vapor: Local = dataclasses.field(
        metadata={
            "name": "subgrid_forcing_vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )

    dz: Local = dataclasses.field(
        metadata={
            "name": "dz",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    air_density: Local = dataclasses.field(
        metadata={
            "name": "air_density",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-3",
            "dtype": Float,
        }
    )
    dynamics_p: Local = dataclasses.field(
        metadata={
            "name": "dynamics_p",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    dynamics_mass: Local = dataclasses.field(
        metadata={
            "name": "dynamics_mass",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2",
            "dtype": Float,
        }
    )
    dynamics_layer_height: Local = dataclasses.field(
        metadata={
            "name": "dynamics_layer_height",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m",
            "dtype": Float,
        }
    )
    dynamics_edge_height: Local = dataclasses.field(
        metadata={
            "name": "dynamics_edge_height",
            "dims": [I_DIM, J_DIM, K_INTERFACE_DIM],
            "units": "m",
            "dtype": Float,
        }
    )

    do_this_column: Local = dataclasses.field(
        metadata={
            "name": "do_this_column",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    error_code: Local = dataclasses.field(
        metadata={
            "name": "error_code",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    updraft_origin_level: Local = dataclasses.field(
        metadata={
            "name": "updraft_origin_level",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    lcl_level: Local = dataclasses.field(
        metadata={
            "name": "lcl_level",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    downdraft_origin_level: Local = dataclasses.field(
        metadata={
            "name": "downdraft_origin_level",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    cloud_base_level: Local = dataclasses.field(
        metadata={
            "name": "cloud_base_level",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    cloud_top_level: Local = dataclasses.field(
        metadata={
            "name": "cloud_top_level",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    stable_level: Local = dataclasses.field(
        metadata={
            "name": "stable_level",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    stable_level_mid: Local = dataclasses.field(
        metadata={
            "name": "stable_level_mid",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Int,
        }
    )
    cloud_base_mass_flux: Local = dataclasses.field(
        metadata={
            "name": "cloud_base_mass_flux",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    precipitation: Local = dataclasses.field(
        metadata={
            "name": "precipitation",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    downdraft_efficiency: Local = dataclasses.field(
        metadata={
            "name": "downdraft_efficiency",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    integrated_condensate: Local = dataclasses.field(
        metadata={
            "name": "integrated_condensate",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    scale_dependence: Local = dataclasses.field(
        metadata={
            "name": "scale_dependence",
            "dims": [I_DIM, J_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    cloud_pressure: Local = dataclasses.field(
        metadata={
            "name": "cloud_pressure",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    entrainment: Local = dataclasses.field(
        metadata={
            "name": "entrainment",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    updraft_entrainment: Local = dataclasses.field(
        metadata={
            "name": "updraft_entrainment",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    updraft_detrainment: Local = dataclasses.field(
        metadata={
            "name": "updraft_detrainment",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    downdraft_entrainment: Local = dataclasses.field(
        metadata={
            "name": "downdraft_entrainment",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    downdraft_detrainment: Local = dataclasses.field(
        metadata={
            "name": "downdraft_detrainment",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    updraft_mass_flux: Local = dataclasses.field(
        metadata={
            "name": "updraft_mass_flux",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    downdraft_mass_flux: Local = dataclasses.field(
        metadata={
            "name": "downdraft_mass_flux",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    updraft_precipitation: Local = dataclasses.field(
        metadata={
            "name": "updraft_precipitation",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    downdraft_precipitation: Local = dataclasses.field(
        metadata={
            "name": "downdraft_precipitation",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    updraft_liquid: Local = dataclasses.field(
        metadata={
            "name": "updraft_liquid",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    updraft_t: Local = dataclasses.field(
        metadata={
            "name": "updraft_t",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "K",
            "dtype": Float,
        }
    )
    convective_cloud_fraction: Local = dataclasses.field(
        metadata={
            "name": "convective_cloud_fraction",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    source_t: Local = dataclasses.field(
        metadata={
            "name": "source_t",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    source_vapor: Local = dataclasses.field(
        metadata={
            "name": "source_vapor",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    source_condensate: Local = dataclasses.field(
        metadata={
            "name": "source_condensate",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    source_u: Local = dataclasses.field(
        metadata={
            "name": "source_u",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )
    source_v: Local = dataclasses.field(
        metadata={
            "name": "source_v",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )
    source_buoyancy: Local = dataclasses.field(
        metadata={
            "name": "source_buoyancy",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )
    source_liquid_number: Local = dataclasses.field(
        metadata={
            "name": "source_liquid_number",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    source_ice_number: Local = dataclasses.field(
        metadata={
            "name": "source_ice_number",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    source_liquid: Local = dataclasses.field(
        metadata={
            "name": "source_liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    source_ice: Local = dataclasses.field(
        metadata={
            "name": "source_ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    subsidence_ice: Local = dataclasses.field(
        metadata={
            "name": "subsidence_ice",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    subsidence_liquid: Local = dataclasses.field(
        metadata={
            "name": "subsidence_liquid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    subsidence_cloud_fraction: Local = dataclasses.field(
        metadata={
            "name": "subsidence_cloud_fraction",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )
    evaporation_sublimation: Local = dataclasses.field(
        metadata={
            "name": "evaporation_sublimation",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    precipitation_flux: Local = dataclasses.field(
        metadata={
            "name": "precipitation_flux",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    precipitation_rate: Local = dataclasses.field(
        metadata={
            "name": "precipitation_rate",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )

    plume_t_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_t_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "K s-1",
            "dtype": Float,
        }
    )
    plume_vapor_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_vapor_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    plume_condensate_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_condensate_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    plume_u_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_u_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )
    plume_v_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_v_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "m s-2",
            "dtype": Float,
        }
    )
    plume_buoyancy_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_buoyancy_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )
    plume_liquid_number_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_liquid_number_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    plume_ice_number_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_ice_number_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    plume_liquid_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_liquid_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    plume_ice_tendency: Local = dataclasses.field(
        metadata={
            "name": "plume_ice_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    plume_subsidence_ice: Local = dataclasses.field(
        metadata={
            "name": "plume_subsidence_ice",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    plume_subsidence_liquid: Local = dataclasses.field(
        metadata={
            "name": "plume_subsidence_liquid",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    plume_subsidence_cloud_fraction: Local = dataclasses.field(
        metadata={
            "name": "plume_subsidence_cloud_fraction",
            "dims": [I_DIM, J_DIM, K_DIM, PLUME_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class CumulusParameterizationTracerLocals(LocalState):
    """Chemistry workspace shared by cumulus phases, indexed bottom to top."""

    chemistry: Local = dataclasses.field(
        metadata={
            "name": "chemistry",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    source: Local = dataclasses.field(
        metadata={
            "name": "source",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )
    tendency_shallow: Local = dataclasses.field(
        metadata={
            "name": "tendency_shallow",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )
    tendency_mid: Local = dataclasses.field(
        metadata={
            "name": "tendency_mid",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )
    tendency_deep: Local = dataclasses.field(
        metadata={
            "name": "tendency_deep",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "s-1",
            "dtype": Float,
        }
    )
