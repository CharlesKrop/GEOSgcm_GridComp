from typing import TYPE_CHECKING

from ndsl import NDSLRuntime, Quantity, QuantityFactory, State, StencilFactory, xumpy
from ndsl.dsl.gt4py import IJ, IJK
from ndsl.dsl.typing import Float
from ndsl.quantity.data_dimensions_field import DataDimensionsField

from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig, check_config
from pyMoist.convection.gf.cumulus_parameterization.core import CumulusParameterizationCore
from pyMoist.convection.gf.cumulus_parameterization.locals import PLUME_DIM, CumulusParameterizationLocals, CumulusParameterizationTracerLocals
from pyMoist.convection.gf.cumulus_parameterization.postprocessing import CumulusParameterizationPostprocessing
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import CumulusParameterizationPreprocessing
from pyMoist.convection.gf.locals import GFLocals
from pyMoist.convection_tracers import (
    CONVECTION_TRACER_DIM,
    SIZE_FOUR_DIM,
    ConvectionTracerMetaDataTable_Float,
    ConvectionTracerMetaDataTable_x4,
    ConvectionTracers,
    FloatField_ConvectionTracers,
    FloatFieldIJ_ConvectionTracers,
)

if TYPE_CHECKING:
    from pyMoist.state import PhysicsState
else:
    PhysicsState = State


class GF2020CumulusParameterization(NDSLRuntime):
    """Coordinate pre-plume preparation, the plume loop, and feedback."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        use_gcc_washout: Quantity,
        cumulus_parameterization_config: GF2020CumulusParameterizationConfig | None = None,
    ) -> None:
        """Initialize the GF2020 phases and their shared workspaces.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate shared workspace.
            config: GF interface configuration.
            cumulus_parameterization_config: Scheme controls, or None to use Fortran module defaults without MAPL overrides.
            use_gcc_washout: Per-species flags from the populated tracer state;
                required for tracer transport and unchanged for this instance.
        """
        super().__init__(stencil_factory)

        if cumulus_parameterization_config is None:
            cumulus_parameterization_config = GF2020CumulusParameterizationConfig()
        check_config(cumulus_parameterization_config, config)

        number_of_tracers = int(config.NUMBER_OF_TRACERS)
        existing_count = quantity_factory.sizer.data_dimensions.get(CONVECTION_TRACER_DIM)
        if existing_count is not None and existing_count != number_of_tracers:
            raise ValueError("Convection tracer count does not match number registered in the quantity factory")

        if DataDimensionsField.exists("FloatField_ConvectionTracers") and DataDimensionsField.get("FloatField_ConvectionTracers").size(0) != number_of_tracers:
            raise ValueError("Convection tracer field type has a different registered size")

        if existing_count is None:
            quantity_factory.add_data_dimensions({CONVECTION_TRACER_DIM: number_of_tracers})

        if not DataDimensionsField.exists("FloatField_ConvectionTracers"):
            DataDimensionsField.register(
                FloatField_ConvectionTracers,
                quantity_factory,
                data_dimensions_names=[CONVECTION_TRACER_DIM],
                axes=IJK,
                dtype=Float,
            )
        if config.USE_TRACER_TRANSP == 1:
            four_size = quantity_factory.sizer.data_dimensions.get(SIZE_FOUR_DIM)
            if four_size is None:
                quantity_factory.add_data_dimensions({SIZE_FOUR_DIM: 4})
            elif four_size != 4:
                raise ValueError("Henry-law metadata dimension must have size four")
            if not DataDimensionsField.exists("FloatFieldIJ_ConvectionTracers"):
                DataDimensionsField.register(FloatFieldIJ_ConvectionTracers, quantity_factory, data_dimensions_names=[CONVECTION_TRACER_DIM], axes=IJ, dtype=Float)
            if not DataDimensionsField.exists("ConvectionTracerMetaDataTable_Float"):
                DataDimensionsField.register(ConvectionTracerMetaDataTable_Float, quantity_factory, data_dimensions_names=[CONVECTION_TRACER_DIM], axes=[], dtype=Float)
            if not DataDimensionsField.exists("ConvectionTracerMetaDataTable_x4"):
                DataDimensionsField.register(
                    ConvectionTracerMetaDataTable_x4, quantity_factory, data_dimensions_names=[CONVECTION_TRACER_DIM, SIZE_FOUR_DIM], axes=[], dtype=Float
                )

        # Allocate workspace.
        self._tracer_locals = CumulusParameterizationTracerLocals.make_locals(
            quantity_factory,
            data_dimensions={CONVECTION_TRACER_DIM: number_of_tracers},
        )
        self._locals = CumulusParameterizationLocals.make_locals(quantity_factory, data_dimensions={PLUME_DIM: constants.NUMBER_OF_PLUMES})

        self._preprocessing = CumulusParameterizationPreprocessing(
            stencil_factory,
            quantity_factory,
            config,
            cumulus_parameterization_config,
        )
        self._core = CumulusParameterizationCore(
            stencil_factory,
            quantity_factory,
            config,
            cumulus_parameterization_config,
            use_gcc_washout,
        )
        self._postprocessing = CumulusParameterizationPostprocessing(
            stencil_factory,
            quantity_factory,
            config,
            cumulus_parameterization_config,
        )

    def __call__(
        self,
        state: PhysicsState,
        gf_locals: GFLocals,
        convection_tracers: ConvectionTracers,
    ) -> None:
        """Run the GF2020 phases using host fields and interface-owned workspace.

        Args:
            state: Host inputs and outputs. Boundary-layer level, sensible heat
                flux, and scalar diffusivity must be present.
            gf_locals: Workspace prepared by the outer GF interface.
            convection_tracers: Host chemistry tracers, required for nonzero
                tracer transport and matching the configured species count.
        """
        max_temperature: Float = xumpy.max(state.surface.t_2m.field)
        t_2m_max = Float(max_temperature)
        single_column_stop = self._preprocessing._single_column and t_2m_max < 1.0e-6

        # prepare for the GF cumulus parameterization core
        # compute neessary state derived inputs, prefill GF workspace with initial values
        self._preprocessing(
            tendencies_vapor=state.convection_state.deep_tendencies.vapor,
            tendencies_t=state.convection_state.deep_tendencies.t,
            tendencies_u=state.convection_state.deep_tendencies.u,
            tendencies_v=state.convection_state.deep_tendencies.v,
            tendencies_liquid=state.convection_state.deep_tendencies.liquid,
            tendencies_ice=state.convection_state.deep_tendencies.ice,
            tendencies_droplet_number=state.convection_state.deep_tendencies.droplet_number,
            tendencies_ice_number=state.convection_state.deep_tendencies.ice_number,
            cloud_cloud_base_mass_flux=state.convection_state.deep_cloud.cloud_base_mass_flux,
            cloud_precipitation_generated=state.convection_state.deep_cloud.precipitation_generated,
            cloud_detrained_mass_flux=state.convection_state.deep_cloud.detrained_mass_flux,
            cloud_condensate_source=state.convection_state.deep_cloud.condensate_source,
            cloud_updraft_fraction=state.convection_state.deep_cloud.updraft_fraction,
            cloud_omega_updraft=state.convection_state.deep_cloud.omega_updraft,
            cloud_condensate=state.convection_state.deep_cloud.condensate,
            plume_entrainment_parameter=state.convection_state.gf_state.plume.entrainment_parameter,
            plume_updraft_mass_flux_deep=state.convection_state.gf_state.plume.updraft_mass_flux_deep,
            plume_updraft_mass_flux_mid=state.convection_state.gf_state.plume.updraft_mass_flux_mid,
            plume_updraft_mass_flux_shallow=state.convection_state.gf_state.plume.updraft_mass_flux_shallow,
            plume_downdraft_mass_flux_deep=state.convection_state.gf_state.plume.downdraft_mass_flux_deep,
            gf_evaporation_sublimation=gf_locals.evaporation_sublimation,
            cloud_total_water_flux=state.convection_state.deep_cloud.total_water_flux,
            cloud_updraft_mass_flux=state.convection_state.deep_cloud.updraft_mass_flux,
            gf_precipitation_flux=gf_locals.precipitation_flux,
            precipitation_surface_rate=state.convection_state.deep_precipitation.surface_rate,
            closure_lightning_density=state.convection_state.gf_state.closure.lightning_density,
            plume_sigma_deep=state.convection_state.gf_state.plume.sigma_deep,
            plume_sigma_mid=state.convection_state.gf_state.plume.sigma_mid,
            plume_cloud_base_mass_flux_deep=state.convection_state.gf_state.plume.cloud_base_mass_flux_deep,
            plume_cloud_base_mass_flux_mid=state.convection_state.gf_state.plume.cloud_base_mass_flux_mid,
            plume_cloud_base_mass_flux_shallow=state.convection_state.gf_state.plume.cloud_base_mass_flux_shallow,
            plume_convection_code_deep=state.convection_state.gf_state.plume.convection_code_deep,
            plume_convection_code_mid=state.convection_state.gf_state.plume.convection_code_mid,
            plume_convection_code_shallow=state.convection_state.gf_state.plume.convection_code_shallow,
            closure_work_function_0=state.convection_state.gf_state.closure.work_function_0,
            closure_work_function_1=state.convection_state.gf_state.closure.work_function_1,
            closure_work_function_2=state.convection_state.gf_state.closure.work_function_2,
            closure_work_function_3=state.convection_state.gf_state.closure.work_function_3,
            closure_work_function_boundary_layer=state.convection_state.gf_state.closure.work_function_boundary_layer,
            closure_work_function_inhibition=state.convection_state.gf_state.closure.work_function_inhibition,
            closure_timescale_boundary_layer=state.convection_state.gf_state.closure.timescale_boundary_layer,
            closure_timescale_deep=state.convection_state.gf_state.closure.timescale_deep,
            closure_timescale_mid=state.convection_state.gf_state.closure.timescale_mid,
            surface_t_2m=state.surface.t_2m,
            t_2m_max=t_2m_max,
            boundary_layer_boundary_layer_level_for_uw_shallow_conv=state.boundary_layer.boundary_layer_level_for_uw_shallow_conv,
            surface_sensible_heat_flux=state.surface.sensible_heat_flux,
            atmos_scalar_diffusivity_interface=state.atmos.scalar_diffusivity_interface,
            atmos_t=state.atmos.t,
            mixing_ratio_vapor=state.mixing_ratio.vapor,
            atmos_p_interface=state.atmos.p_interface,
            surface_land_fraction=state.surface.land_fraction,
            gf_adjusted_area=gf_locals.adjusted_area,
            surface_evaporation=state.surface.evaporation,
            surface_surface_geopotential_height=state.surface.surface_geopotential_height,
            closure_precipitable_water=state.convection_state.gf_state.closure.precipitable_water,
            closure_saturation_precipitable_water=state.convection_state.gf_state.closure.saturation_precipitable_water,
            dynamics_input_p_interface=state.dynamics_input.p_interface,
            dynamics_input_t=state.dynamics_input.t,
            dynamics_input_vapor=state.dynamics_input.vapor,
            dynamics_input_u=state.dynamics_input.u,
            dynamics_input_v=state.dynamics_input.v,
            gf_p=gf_locals.p,
            atmos_u=state.atmos.u,
            atmos_v=state.atmos.v,
            gf_layer_height_above_surface=gf_locals.layer_height_above_surface,
            gf_edge_height_above_surface=gf_locals.edge_height_above_surface,
            gf_mass=gf_locals.mass,
            atmos_omega=state.atmos.omega,
            concentration_liquid=state.concentration.liquid,
            mixing_ratio_large_scale_liquid=state.mixing_ratio.large_scale_liquid,
            mixing_ratio_convective_liquid=state.mixing_ratio.convective_liquid,
            mixing_ratio_large_scale_ice=state.mixing_ratio.large_scale_ice,
            mixing_ratio_convective_ice=state.mixing_ratio.convective_ice,
            cloud_fraction_large_scale=state.cloud_fraction.large_scale,
            cloud_fraction_convective=state.cloud_fraction.convective,
            gf_convection_tracer=state.convection_state.gf_state.convection_tracer,
            plume_w_subgrid_deep=state.convection_state.gf_state.plume.w_subgrid_deep,
            plume_w_subgrid_mid=state.convection_state.gf_state.plume.w_subgrid_mid,
            plume_w_subgrid_shallow=state.convection_state.gf_state.plume.w_subgrid_shallow,
            forcing_dt_dt_dynamics=state.forcing.dt_dt_dynamics,
            forcing_vapor_dynamics=state.forcing.vapor_dynamics,
            forcing_dt_dt_shortwave=state.forcing.dt_dt_shortwave,
            forcing_dt_dt_longwave=state.forcing.dt_dt_longwave,
            forcing_dt_dt_boundary_layer=state.forcing.dt_dt_boundary_layer,
            forcing_vapor_boundary_layer=state.forcing.vapor_boundary_layer,
            grid_data_longitude=state.grid_data.longitude,
            grid_data_latitude=state.grid_data.latitude,
            grid_data_convection_fraction=state.grid_data.convection_fraction,
            grid_data_surface_type=state.grid_data.surface_type,
            gf_stochastic_multiplier=gf_locals.stochastic_multiplier,
            local=self._locals,
            tracer_locals=self._tracer_locals,
            chemistry_tracers=convection_tracers.tracers,
        )

        # prevent further calculations if GF has been called too early in SCM mode
        if not single_column_stop:
            self._core(
                ocean_fraction=self._locals.ocean_fraction,
                plume_surface_t_excess=self._locals.plume_surface.t_excess,
                plume_surface_vapor_excess=self._locals.plume_surface.vapor_excess,
                plume_environment_t=self._locals.plume_environment.t,
                plume_environment_vapor=self._locals.plume_environment.vapor,
                grid_forcing_t=self._locals.grid_forcing_t,
                grid_forcing_vapor=self._locals.grid_forcing_vapor,
                subgrid_forcing_t=self._locals.subgrid_forcing_t,
                subgrid_forcing_vapor=self._locals.subgrid_forcing_vapor,
                stable_level_mid=self._locals.stable_level_mid,
                precipitation=self._locals.precipitation,
                downdraft_efficiency=self._locals.downdraft_efficiency,
                lightning_density=self._locals.lightning_density,
                plume_environment_height=self._locals.plume_environment.height,
                entrainment=self._locals.entrainment,
                grid_length=self._locals.grid_length,
                stochastic_multiplier=self._locals.stochastic_multiplier,
                error_code=self._locals.error_code,
                scale_dependence=self._locals.scale_dependence,
                plume_environment_pressure=self._locals.plume_environment.pressure,
                plume_environment_u=self._locals.plume_environment.u,
                plume_environment_v=self._locals.plume_environment.v,
                plume_surface_pressure=self._locals.plume_surface.pressure,
                plume_surface_topography=self._locals.plume_surface.topography,
                plume_environment_density=self._locals.plume_environment.density,
                cloud_pressure=self._locals.cloud_pressure,
                convection_fraction=self._locals.convection_fraction,
                surface_type=self._locals.surface_type,
                updraft_origin_level=self._locals.updraft_origin_level,
                plume_environment_buoyancy=self._locals.plume_environment.buoyancy,
                work_function_inhibition=self._locals.work_function_inhibition,
                work_function_0=self._locals.work_function_0,
                work_function_2=self._locals.work_function_2,
                work_function_3=self._locals.work_function_3,
                pbl_level=self._locals.pbl_level,
                plume_environment_temperature_perturbation=self._locals.plume_environment.temperature_perturbation,
                lcl_level=self._locals.lcl_level,
                plume_environment_omega=self._locals.plume_environment.omega,
                cloud_base_level=self._locals.cloud_base_level,
                cloud_top_level=self._locals.cloud_top_level,
                stable_level=self._locals.stable_level,
                updraft_mass_flux=self._locals.updraft_mass_flux,
                updraft_entrainment=self._locals.updraft_entrainment,
                updraft_detrainment=self._locals.updraft_detrainment,
                ccn=self._locals.ccn,
                velocity_scale=self._locals.plume_surface.velocity_scale,
                updraft_condensate=self._locals.updraft_liquid,
                updraft_precipitation=self._locals.updraft_precipitation,
                integrated_precipitation=self._locals.integrated_condensate,
                deep_velocity=self._locals.w_subgrid_deep,
                shallow_velocity=self._locals.w_subgrid_shallow,
                mid_velocity=self._locals.w_subgrid_mid,
                downdraft_origin_level=self._locals.downdraft_origin_level,
                downdraft_mass_flux=self._locals.downdraft_mass_flux,
                downdraft_entrainment=self._locals.downdraft_entrainment,
                downdraft_detrainment=self._locals.downdraft_detrainment,
                downdraft_precipitation=self._locals.downdraft_precipitation,
                timescale_boundary_layer=self._locals.timescale_boundary_layer,
                timescale_deep=self._locals.timescale_deep,
                timescale_mid=self._locals.timescale_mid,
                work_function_1=self._locals.work_function_1,
                cloud_base_mass_flux=self._locals.cloud_base_mass_flux,
                updraft_temperature=self._locals.updraft_t,
                plume_t_tendency=self._locals.plume_t_tendency,
                plume_vapor_tendency=self._locals.plume_vapor_tendency,
                plume_condensate_tendency=self._locals.plume_condensate_tendency,
                plume_u_tendency=self._locals.plume_u_tendency,
                plume_v_tendency=self._locals.plume_v_tendency,
                plume_buoyancy_tendency=self._locals.plume_buoyancy_tendency,
                evaporation_sublimation=self._locals.evaporation_sublimation,
                precipitation_flux=self._locals.precipitation_flux,
                precipitation_rate=self._locals.precipitation_rate,
                chemistry=self._tracer_locals.chemistry,
                tracer_scavenging_fraction=convection_tracers.fscav,
                tracer_henry_constants=convection_tracers.vect_hcts,
                tracer_tendency_deep=self._tracer_locals.tendency_deep,
                tracer_tendency_mid=self._tracer_locals.tendency_mid,
            )

            # handle output of the cumulus parameterization core
            # feed output back to the overarching model state
            # compute diagnostics
            self._postprocessing(
                locals=self._locals,
                tracer_locals=self._tracer_locals,
                chemistry_tracers=convection_tracers.tracers,
                surface_rate=state.convection_state.deep_precipitation.surface_rate,
                evaporation_sublimation=gf_locals.evaporation_sublimation,
                precipitation_flux=gf_locals.precipitation_flux,
                tendency_t=state.convection_state.deep_tendencies.t,
                tendency_vapor=state.convection_state.deep_tendencies.vapor,
                tendency_u=state.convection_state.deep_tendencies.u,
                tendency_v=state.convection_state.deep_tendencies.v,
                tendency_liquid_number=state.convection_state.deep_tendencies.droplet_number,
                tendency_ice_number=state.convection_state.deep_tendencies.ice_number,
                tendency_liquid=state.convection_state.deep_tendencies.liquid,
                tendency_ice=state.convection_state.deep_tendencies.ice,
                work_function_2=state.convection_state.gf_state.closure.work_function_2,
                work_function_3=state.convection_state.gf_state.closure.work_function_3,
                work_function_0=state.convection_state.gf_state.closure.work_function_0,
                work_function_1=state.convection_state.gf_state.closure.work_function_1,
                work_function_boundary_layer=state.convection_state.gf_state.closure.work_function_boundary_layer,
                work_function_inhibition=state.convection_state.gf_state.closure.work_function_inhibition,
                timescale_boundary_layer=state.convection_state.gf_state.closure.timescale_boundary_layer,
                timescale_deep=state.convection_state.gf_state.closure.timescale_deep,
                timescale_mid=state.convection_state.gf_state.closure.timescale_mid,
                lightning_density=state.convection_state.gf_state.closure.lightning_density,
                top_deep=state.convection_state.gf_state.plume.p_cloud_top_deep,
                top_shallow=state.convection_state.gf_state.plume.p_cloud_top_shallow,
                top_mid=state.convection_state.gf_state.plume.p_cloud_top_mid,
                base_deep=state.convection_state.gf_state.plume.cloud_base_mass_flux_deep,
                base_shallow=state.convection_state.gf_state.plume.cloud_base_mass_flux_shallow,
                base_mid=state.convection_state.gf_state.plume.cloud_base_mass_flux_mid,
                sigma_deep=state.convection_state.gf_state.plume.sigma_deep,
                sigma_mid=state.convection_state.gf_state.plume.sigma_mid,
                code_deep=state.convection_state.gf_state.plume.convection_code_deep,
                code_shallow=state.convection_state.gf_state.plume.convection_code_shallow,
                code_mid=state.convection_state.gf_state.plume.convection_code_mid,
                w_deep=state.convection_state.gf_state.plume.w_subgrid_deep,
                w_shallow=state.convection_state.gf_state.plume.w_subgrid_shallow,
                w_mid=state.convection_state.gf_state.plume.w_subgrid_mid,
                entrainment_deep=state.convection_state.gf_state.plume.entrainment_deep,
                entrainment_shallow=state.convection_state.gf_state.plume.entrainment_shallow,
                entrainment_mid=state.convection_state.gf_state.plume.entrainment_mid,
                updraft_deep=state.convection_state.gf_state.plume.updraft_mass_flux_deep,
                updraft_shallow=state.convection_state.gf_state.plume.updraft_mass_flux_shallow,
                updraft_mid=state.convection_state.gf_state.plume.updraft_mass_flux_mid,
                downdraft_deep=state.convection_state.gf_state.plume.downdraft_mass_flux_deep,
                condensate_source=state.convection_state.deep_cloud.condensate_source,
                detrained_mass_flux=state.convection_state.deep_cloud.detrained_mass_flux,
                base_mass_flux=state.convection_state.deep_cloud.cloud_base_mass_flux,
                total_mass_flux=state.convection_state.deep_cloud.updraft_mass_flux,
                total_water_flux=state.convection_state.deep_cloud.total_water_flux,
                entrainment_parameter=state.convection_state.gf_state.plume.entrainment_parameter,
                omega_updraft=state.convection_state.deep_cloud.omega_updraft,
                condensate=state.convection_state.deep_cloud.condensate,
                precipitation_generated=state.convection_state.deep_cloud.precipitation_generated,
                updraft_fraction=state.convection_state.deep_cloud.updraft_fraction,
            )
