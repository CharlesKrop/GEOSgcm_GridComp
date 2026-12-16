import dataclasses

from ndsl import Local, LocalState
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.typing import Float, Int

from pyMoist.convection_tracers import CONVECTION_TRACER_DIM

PLUME_DIM = "gf_plume"
NUMBER_OF_PLUMES = 3


def _field(name: str, dims: list[str], units: str, dtype: type = Float) -> dataclasses.Field[Local]:
    """Define a local field with its allocation metadata.

    Args:
        name: Field name.
        dims: Grid and optional data-dimension names.
        units: Field units.
        dtype: Field element type.

    Returns:
        Dataclass field describing the local allocation.
    """
    return dataclasses.field(metadata={"name": name, "dims": dims, "units": units, "dtype": dtype})


@dataclasses.dataclass
class PlumeSurfaceLocals:
    """Prepared surface quantities shared with the plume loop."""

    pressure: Local = _field("pressure", [I_DIM, J_DIM], "hPa")
    topography: Local = _field("topography", [I_DIM, J_DIM], "m")
    longitude: Local = _field("longitude", [I_DIM, J_DIM], "degrees")
    latitude: Local = _field("latitude", [I_DIM, J_DIM], "degrees")
    sensible_heat_flux: Local = _field("sensible_heat_flux", [I_DIM, J_DIM], "W m-2")
    latent_heat_flux: Local = _field("latent_heat_flux", [I_DIM, J_DIM], "W m-2")
    velocity_scale: Local = _field("velocity_scale", [I_DIM, J_DIM], "m s-1")
    t_excess: Local = _field("t_excess", [I_DIM, J_DIM], "K")
    vapor_excess: Local = _field("vapor_excess", [I_DIM, J_DIM], "kg kg-1")
    last_error: Local = _field("last_error", [I_DIM, J_DIM], "1", Int)


@dataclasses.dataclass
class PlumeEnvironmentLocals:
    """Bottom-to-top profiles prepared for the plume loop and feedback."""

    height: Local = _field("height", [I_DIM, J_DIM, K_DIM], "m")
    pressure: Local = _field("pressure", [I_DIM, J_DIM, K_DIM], "hPa")
    density: Local = _field("density", [I_DIM, J_DIM, K_DIM], "kg m-3")
    t: Local = _field("t", [I_DIM, J_DIM, K_DIM], "K")
    vapor: Local = _field("vapor", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    current_vapor: Local = _field("current_vapor", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    u: Local = _field("u", [I_DIM, J_DIM, K_DIM], "m s-1")
    v: Local = _field("v", [I_DIM, J_DIM, K_DIM], "m s-1")
    mass: Local = _field("mass", [I_DIM, J_DIM, K_DIM], "kg m-2")
    buoyancy: Local = _field("buoyancy", [I_DIM, J_DIM, K_DIM], "1")
    ice: Local = _field("ice", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    liquid: Local = _field("liquid", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    cloud_fraction: Local = _field("cloud_fraction", [I_DIM, J_DIM, K_DIM], "1")
    t_advected: Local = _field("t_advected", [I_DIM, J_DIM, K_DIM], "K")
    vapor_advected: Local = _field("vapor_advected", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    temperature_perturbation: Local = _field("temperature_perturbation", [I_DIM, J_DIM, K_DIM], "K")
    omega: Local = _field("omega", [I_DIM, J_DIM, K_DIM], "Pa s-1")


@dataclasses.dataclass
class PlumeFeedbackLocals:
    """Feedback work initialized before the plume loop and used afterwards."""

    vapor_fix: Local = _field("vapor_fix", [I_DIM, J_DIM], "1")
    vapor_tendency: Local = _field("vapor_tendency", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")


@dataclasses.dataclass
class CumulusParameterizationLocals(LocalState):
    """Workspace for the GF2020 interface and its handoff to the core.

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

    aerosol_optical_thickness: Local = _field("aerosol_optical_thickness", [I_DIM, J_DIM], "1")
    surface_t: Local = _field("surface_t", [I_DIM, J_DIM], "K")
    surface_pressure: Local = _field("surface_pressure", [I_DIM, J_DIM], "Pa")
    surface_moisture_flux: Local = _field("surface_moisture_flux", [I_DIM, J_DIM], "kg m-2 s-1")
    surface_heat_flux: Local = _field("surface_heat_flux", [I_DIM, J_DIM], "K m s-1")
    topography: Local = _field("topography", [I_DIM, J_DIM], "m")
    ocean_fraction: Local = _field("ocean_fraction", [I_DIM, J_DIM], "1")
    grid_length: Local = _field("grid_length", [I_DIM, J_DIM], "m")
    pbl_level: Local = _field("pbl_level", [I_DIM, J_DIM], "1", Int)
    column_saturation: Local = _field("column_saturation", [I_DIM, J_DIM], "1")
    convection_fraction: Local = _field("convection_fraction", [I_DIM, J_DIM], "1")
    surface_type: Local = _field("surface_type", [I_DIM, J_DIM], "1")
    stochastic_multiplier: Local = _field("stochastic_multiplier", [I_DIM, J_DIM], "1")
    lightning_density: Local = _field("lightning_density", [I_DIM, J_DIM], "1")
    work_function_0: Local = _field("work_function_0", [I_DIM, J_DIM], "1")
    work_function_1: Local = _field("work_function_1", [I_DIM, J_DIM], "1")
    work_function_2: Local = _field("work_function_2", [I_DIM, J_DIM], "1")
    work_function_3: Local = _field("work_function_3", [I_DIM, J_DIM], "1")
    work_function_boundary_layer: Local = _field("work_function_boundary_layer", [I_DIM, J_DIM], "1")
    work_function_inhibition: Local = _field("work_function_inhibition", [I_DIM, J_DIM], "1")
    timescale_boundary_layer: Local = _field("timescale_boundary_layer", [I_DIM, J_DIM], "s")
    timescale_deep: Local = _field("timescale_deep", [I_DIM, J_DIM], "s")
    timescale_mid: Local = _field("timescale_mid", [I_DIM, J_DIM], "s")

    t: Local = _field("t", [I_DIM, J_DIM, K_DIM], "K")
    p: Local = _field("p", [I_DIM, J_DIM, K_DIM], "Pa")
    vapor: Local = _field("vapor", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    current_vapor: Local = _field("current_vapor", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    u: Local = _field("u", [I_DIM, J_DIM, K_DIM], "m s-1")
    v: Local = _field("v", [I_DIM, J_DIM, K_DIM], "m s-1")
    omega: Local = _field("omega", [I_DIM, J_DIM, K_DIM], "Pa s-1")
    layer_height: Local = _field("layer_height", [I_DIM, J_DIM, K_DIM], "m")
    edge_height: Local = _field("edge_height", [I_DIM, J_DIM, K_DIM], "m")
    mass: Local = _field("mass", [I_DIM, J_DIM, K_DIM], "kg m-2")
    diffusivity: Local = _field("diffusivity", [I_DIM, J_DIM, K_DIM], "m2 s-1")
    ccn: Local = _field("ccn", [I_DIM, J_DIM, K_DIM], "cm-3")
    liquid: Local = _field("liquid", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    ice: Local = _field("ice", [I_DIM, J_DIM, K_DIM], "kg kg-1")
    cloud_fraction: Local = _field("cloud_fraction", [I_DIM, J_DIM, K_DIM], "1")
    buoyancy_excess: Local = _field("buoyancy_excess", [I_DIM, J_DIM, K_DIM], "1")
    w_subgrid_deep: Local = _field("w_subgrid_deep", [I_DIM, J_DIM, K_DIM], "m s-1")
    w_subgrid_mid: Local = _field("w_subgrid_mid", [I_DIM, J_DIM, K_DIM], "m s-1")
    w_subgrid_shallow: Local = _field("w_subgrid_shallow", [I_DIM, J_DIM, K_DIM], "m s-1")
    grid_forcing_t: Local = _field("grid_forcing_t", [I_DIM, J_DIM, K_DIM], "K s-1")
    grid_forcing_vapor: Local = _field("grid_forcing_vapor", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")
    advective_forcing_t: Local = _field("advective_forcing_t", [I_DIM, J_DIM, K_DIM], "K s-1")
    subgrid_forcing_t: Local = _field("subgrid_forcing_t", [I_DIM, J_DIM, K_DIM], "K s-1")
    subgrid_forcing_vapor: Local = _field("subgrid_forcing_vapor", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")

    dz: Local = _field("dz", [I_DIM, J_DIM, K_DIM], "m")
    air_density: Local = _field("air_density", [I_DIM, J_DIM, K_DIM], "kg m-3")
    dynamics_p: Local = _field("dynamics_p", [I_DIM, J_DIM, K_DIM], "Pa")
    dynamics_mass: Local = _field("dynamics_mass", [I_DIM, J_DIM, K_DIM], "kg m-2")
    dynamics_layer_height: Local = _field("dynamics_layer_height", [I_DIM, J_DIM, K_DIM], "m")
    dynamics_edge_height: Local = _field("dynamics_edge_height", [I_DIM, J_DIM, K_INTERFACE_DIM], "m")

    do_this_column: Local = _field("do_this_column", [I_DIM, J_DIM], "1", Int)
    error_code: Local = _field("error_code", [I_DIM, J_DIM, PLUME_DIM], "1", Int)
    updraft_origin_level: Local = _field("updraft_origin_level", [I_DIM, J_DIM, PLUME_DIM], "1", Int)
    lcl_level: Local = _field("lcl_level", [I_DIM, J_DIM, PLUME_DIM], "1", Int)
    downdraft_origin_level: Local = _field("downdraft_origin_level", [I_DIM, J_DIM, PLUME_DIM], "1", Int)
    cloud_base_level: Local = _field("cloud_base_level", [I_DIM, J_DIM, PLUME_DIM], "1", Int)
    cloud_top_level: Local = _field("cloud_top_level", [I_DIM, J_DIM, PLUME_DIM], "1", Int)
    stable_level: Local = _field("stable_level", [I_DIM, J_DIM, PLUME_DIM], "1", Int)
    stable_level_mid: Local = _field("stable_level_mid", [I_DIM, J_DIM, PLUME_DIM], "1", Int)
    cloud_base_mass_flux: Local = _field("cloud_base_mass_flux", [I_DIM, J_DIM, PLUME_DIM], "kg m-2 s-1")
    precipitation: Local = _field("precipitation", [I_DIM, J_DIM, PLUME_DIM], "kg m-2 s-1")
    downdraft_efficiency: Local = _field("downdraft_efficiency", [I_DIM, J_DIM, PLUME_DIM], "1")
    integrated_condensate: Local = _field("integrated_condensate", [I_DIM, J_DIM, PLUME_DIM], "1")
    scale_dependence: Local = _field("scale_dependence", [I_DIM, J_DIM, PLUME_DIM], "1")
    cloud_pressure: Local = _field("cloud_pressure", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    entrainment: Local = _field("entrainment", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    updraft_entrainment: Local = _field("updraft_entrainment", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    updraft_detrainment: Local = _field("updraft_detrainment", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    downdraft_entrainment: Local = _field("downdraft_entrainment", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    downdraft_detrainment: Local = _field("downdraft_detrainment", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    updraft_mass_flux: Local = _field("updraft_mass_flux", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    downdraft_mass_flux: Local = _field("downdraft_mass_flux", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    updraft_precipitation: Local = _field("updraft_precipitation", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    downdraft_precipitation: Local = _field("downdraft_precipitation", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    updraft_liquid: Local = _field("updraft_liquid", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    updraft_t: Local = _field("updraft_t", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "K")
    convective_cloud_fraction: Local = _field("convective_cloud_fraction", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    source_t: Local = _field("source_t", [I_DIM, J_DIM, K_DIM], "K s-1")
    source_vapor: Local = _field("source_vapor", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")
    source_condensate: Local = _field("source_condensate", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")
    source_u: Local = _field("source_u", [I_DIM, J_DIM, K_DIM], "m s-2")
    source_v: Local = _field("source_v", [I_DIM, J_DIM, K_DIM], "m s-2")
    source_buoyancy: Local = _field("source_buoyancy", [I_DIM, J_DIM, K_DIM], "s-1")
    source_liquid_number: Local = _field("source_liquid_number", [I_DIM, J_DIM, K_DIM], "1")
    source_ice_number: Local = _field("source_ice_number", [I_DIM, J_DIM, K_DIM], "1")
    source_liquid: Local = _field("source_liquid", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")
    source_ice: Local = _field("source_ice", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")
    subsidence_ice: Local = _field("subsidence_ice", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")
    subsidence_liquid: Local = _field("subsidence_liquid", [I_DIM, J_DIM, K_DIM], "kg kg-1 s-1")
    subsidence_cloud_fraction: Local = _field("subsidence_cloud_fraction", [I_DIM, J_DIM, K_DIM], "s-1")
    evaporation_sublimation: Local = _field("evaporation_sublimation", [I_DIM, J_DIM, K_DIM], "1")
    precipitation_flux: Local = _field("precipitation_flux", [I_DIM, J_DIM, K_DIM], "1")
    precipitation_rate: Local = _field("precipitation_rate", [I_DIM, J_DIM], "1")

    plume_t_tendency: Local = _field("plume_t_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "K s-1")
    plume_vapor_tendency: Local = _field("plume_vapor_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "kg kg-1 s-1")
    plume_condensate_tendency: Local = _field("plume_condensate_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "kg kg-1 s-1")
    plume_u_tendency: Local = _field("plume_u_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "m s-2")
    plume_v_tendency: Local = _field("plume_v_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "m s-2")
    plume_buoyancy_tendency: Local = _field("plume_buoyancy_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "s-1")
    plume_liquid_number_tendency: Local = _field("plume_liquid_number_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    plume_ice_number_tendency: Local = _field("plume_ice_number_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "1")
    plume_liquid_tendency: Local = _field("plume_liquid_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "kg kg-1 s-1")
    plume_ice_tendency: Local = _field("plume_ice_tendency", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "kg kg-1 s-1")
    plume_subsidence_ice: Local = _field("plume_subsidence_ice", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "kg kg-1 s-1")
    plume_subsidence_liquid: Local = _field("plume_subsidence_liquid", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "kg kg-1 s-1")
    plume_subsidence_cloud_fraction: Local = _field("plume_subsidence_cloud_fraction", [I_DIM, J_DIM, K_DIM, PLUME_DIM], "s-1")


@dataclasses.dataclass
class CumulusParameterizationTracerLocals(LocalState):
    """Interface-owned chemistry inputs and outputs, indexed bottom to top."""

    chemistry: Local = _field("chemistry", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    source: Local = _field("source", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "s-1")
    tendency_shallow: Local = _field("tendency_shallow", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "s-1")
    tendency_mid: Local = _field("tendency_mid", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "s-1")
    tendency_deep: Local = _field("tendency_deep", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "s-1")
