import dataclasses

from ndsl import Quantity, State
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.typing import Float


@dataclasses.dataclass
class GFPlumeDiagnostics(State):
    """GF deep, congestus and shallow plume diagnostics."""

    p_cloud_top_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_p_cloud_top_deep",
            "dims": [I_DIM, J_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    p_cloud_top_mid: Quantity = dataclasses.field(
        metadata={
            "name": "gf_p_cloud_top_mid",
            "dims": [I_DIM, J_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    p_cloud_top_shallow: Quantity = dataclasses.field(
        metadata={
            "name": "gf_p_cloud_top_shallow",
            "dims": [I_DIM, J_DIM],
            "units": "Pa",
            "dtype": Float,
        }
    )
    updraft_mass_flux_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_updraft_mass_flux_deep",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    updraft_mass_flux_mid: Quantity = dataclasses.field(
        metadata={
            "name": "gf_updraft_mass_flux_mid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    updraft_mass_flux_shallow: Quantity = dataclasses.field(
        metadata={
            "name": "gf_updraft_mass_flux_shallow",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    downdraft_mass_flux_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_downdraft_mass_flux_deep",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    cloud_base_mass_flux_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_cloud_base_mass_flux_deep",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    cloud_base_mass_flux_mid: Quantity = dataclasses.field(
        metadata={
            "name": "gf_cloud_base_mass_flux_mid",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    cloud_base_mass_flux_shallow: Quantity = dataclasses.field(
        metadata={
            "name": "gf_cloud_base_mass_flux_shallow",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2 s-1",
            "dtype": Float,
        }
    )
    convection_code_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_convection_code_deep",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    convection_code_mid: Quantity = dataclasses.field(
        metadata={
            "name": "gf_convection_code_mid",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    convection_code_shallow: Quantity = dataclasses.field(
        metadata={
            "name": "gf_convection_code_shallow",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    entrainment_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_entrainment_deep",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-1",
            "dtype": Float,
        }
    )
    entrainment_mid: Quantity = dataclasses.field(
        metadata={
            "name": "gf_entrainment_mid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-1",
            "dtype": Float,
        }
    )
    entrainment_shallow: Quantity = dataclasses.field(
        metadata={
            "name": "gf_entrainment_shallow",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-1",
            "dtype": Float,
        }
    )
    w_subgrid_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_w_subgrid_deep",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    w_subgrid_mid: Quantity = dataclasses.field(
        metadata={
            "name": "gf_w_subgrid_mid",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    w_subgrid_shallow: Quantity = dataclasses.field(
        metadata={
            "name": "gf_w_subgrid_shallow",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m s-1",
            "dtype": Float,
        }
    )
    sigma_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_sigma_deep",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    sigma_mid: Quantity = dataclasses.field(
        metadata={
            "name": "gf_sigma_mid",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    entrainment_parameter: Quantity = dataclasses.field(
        metadata={
            "name": "gf_entrainment_parameter",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "m-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class GFClosureDiagnostics(State):
    """GF cloud-work functions, time scales and column diagnostics."""

    work_function_0: Quantity = dataclasses.field(
        metadata={
            "name": "gf_work_function_0",
            "dims": [I_DIM, J_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    work_function_1: Quantity = dataclasses.field(
        metadata={
            "name": "gf_work_function_1",
            "dims": [I_DIM, J_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    work_function_2: Quantity = dataclasses.field(
        metadata={
            "name": "gf_work_function_2",
            "dims": [I_DIM, J_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    work_function_3: Quantity = dataclasses.field(
        metadata={
            "name": "gf_work_function_3",
            "dims": [I_DIM, J_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    work_function_boundary_layer: Quantity = dataclasses.field(
        metadata={
            "name": "gf_work_function_boundary_layer",
            "dims": [I_DIM, J_DIM],
            "units": "J kg-1 s-1",
            "dtype": Float,
        }
    )
    work_function_inhibition: Quantity = dataclasses.field(
        metadata={
            "name": "gf_work_function_inhibition",
            "dims": [I_DIM, J_DIM],
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    timescale_boundary_layer: Quantity = dataclasses.field(
        metadata={
            "name": "gf_timescale_boundary_layer",
            "dims": [I_DIM, J_DIM],
            "units": "s",
            "dtype": Float,
        }
    )
    timescale_deep: Quantity = dataclasses.field(
        metadata={
            "name": "gf_timescale_deep",
            "dims": [I_DIM, J_DIM],
            "units": "s",
            "dtype": Float,
        }
    )
    timescale_mid: Quantity = dataclasses.field(
        metadata={
            "name": "gf_timescale_mid",
            "dims": [I_DIM, J_DIM],
            "units": "s",
            "dtype": Float,
        }
    )
    precipitable_water: Quantity = dataclasses.field(
        metadata={
            "name": "gf_precipitable_water",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2",
            "dtype": Float,
        }
    )
    saturation_precipitable_water: Quantity = dataclasses.field(
        metadata={
            "name": "gf_saturation_precipitable_water",
            "dims": [I_DIM, J_DIM],
            "units": "kg m-2",
            "dtype": Float,
        }
    )
    lightning_density: Quantity = dataclasses.field(
        metadata={
            "name": "gf_lightning_density",
            "dims": [I_DIM, J_DIM],
            "units": "km-2 day-1",
            "dtype": Float,
        }
    )
    stochastic_multiplier: Quantity | None = dataclasses.field(
        metadata={
            "name": "gf_stochastic_multiplier",
            "dims": [I_DIM, J_DIM],
            "units": "1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class GFState(State):
    """GF-specific persistent convection tracer and diagnostic exports.

    The convection tracer represents cold-pool memory, not transported
    chemistry tracers.
    """

    convection_tracer: Quantity = dataclasses.field(
        metadata={
            "name": "gf_convection_tracer",
            "dims": [I_DIM, J_DIM, K_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    plume: GFPlumeDiagnostics
    closure: GFClosureDiagnostics
