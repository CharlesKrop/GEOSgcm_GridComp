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
        convection_tracers: ConvectionTracers,
        gf_adjusted_area: Quantity,
        gf_edge_height_above_surface: Quantity,
        gf_evaporation_sublimation: Quantity,
        gf_layer_height_above_surface: Quantity,
        gf_mass: Quantity,
        gf_p: Quantity,
        gf_precipitation_flux: Quantity,
        gf_stochastic_multiplier: Quantity,
    ) -> None:
        """Run the GF2020 phases using host fields and interface-owned workspace.

        Args:
            state: Host inputs and outputs. Boundary-layer level, sensible heat
                flux, and scalar diffusivity must be present.
            convection_tracers: Host chemistry tracers, required for nonzero
                tracer transport and matching the configured species count.
            gf_adjusted_area: GF adjusted grid-cell area.
            gf_edge_height_above_surface: GF interface heights above the surface.
            gf_evaporation_sublimation: GF evaporation and sublimation workspace.
            gf_layer_height_above_surface: GF layer heights above the surface.
            gf_mass: GF layer mass.
            gf_p: GF layer pressure.
            gf_precipitation_flux: GF precipitation flux workspace.
            gf_stochastic_multiplier: GF stochastic multiplier.
        """
        max_temperature: Float = xumpy.max(state.surface.t_2m.field)
        t_2m_max = Float(max_temperature)
        single_column_stop = self._preprocessing._single_column and t_2m_max < 1.0e-6

        # Pass workspace fields individually to preserve Local dataflow in orchestration.
        # Compute state-derived inputs and initialize the GF workspace.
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
            gf_evaporation_sublimation=gf_evaporation_sublimation,
            cloud_total_water_flux=state.convection_state.deep_cloud.total_water_flux,
            cloud_updraft_mass_flux=state.convection_state.deep_cloud.updraft_mass_flux,
            gf_precipitation_flux=gf_precipitation_flux,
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
            gf_adjusted_area=gf_adjusted_area,
            surface_evaporation=state.surface.evaporation,
            surface_surface_geopotential_height=state.surface.surface_geopotential_height,
            closure_precipitable_water=state.convection_state.gf_state.closure.precipitable_water,
            closure_saturation_precipitable_water=state.convection_state.gf_state.closure.saturation_precipitable_water,
            dynamics_input_p_interface=state.dynamics_input.p_interface,
            dynamics_input_t=state.dynamics_input.t,
            dynamics_input_vapor=state.dynamics_input.vapor,
            dynamics_input_u=state.dynamics_input.u,
            dynamics_input_v=state.dynamics_input.v,
            gf_p=gf_p,
            atmos_u=state.atmos.u,
            atmos_v=state.atmos.v,
            gf_layer_height_above_surface=gf_layer_height_above_surface,
            gf_edge_height_above_surface=gf_edge_height_above_surface,
            gf_mass=gf_mass,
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
            gf_stochastic_multiplier=gf_stochastic_multiplier,
            workspace_do_this_column=self._locals.do_this_column,
            workspace_error_code=self._locals.error_code,
            workspace_updraft_origin_level=self._locals.updraft_origin_level,
            workspace_lcl_level=self._locals.lcl_level,
            workspace_downdraft_origin_level=self._locals.downdraft_origin_level,
            workspace_cloud_base_level=self._locals.cloud_base_level,
            workspace_cloud_top_level=self._locals.cloud_top_level,
            workspace_stable_level=self._locals.stable_level,
            workspace_stable_level_mid=self._locals.stable_level_mid,
            workspace_cloud_base_mass_flux=self._locals.cloud_base_mass_flux,
            workspace_precipitation=self._locals.precipitation,
            workspace_downdraft_efficiency=self._locals.downdraft_efficiency,
            workspace_integrated_condensate=self._locals.integrated_condensate,
            workspace_scale_dependence=self._locals.scale_dependence,
            workspace_cloud_pressure=self._locals.cloud_pressure,
            workspace_entrainment=self._locals.entrainment,
            workspace_updraft_entrainment=self._locals.updraft_entrainment,
            workspace_updraft_detrainment=self._locals.updraft_detrainment,
            workspace_downdraft_entrainment=self._locals.downdraft_entrainment,
            workspace_downdraft_detrainment=self._locals.downdraft_detrainment,
            workspace_updraft_mass_flux=self._locals.updraft_mass_flux,
            workspace_downdraft_mass_flux=self._locals.downdraft_mass_flux,
            workspace_updraft_precipitation=self._locals.updraft_precipitation,
            workspace_downdraft_precipitation=self._locals.downdraft_precipitation,
            workspace_updraft_liquid=self._locals.updraft_liquid,
            workspace_updraft_t=self._locals.updraft_t,
            workspace_convective_cloud_fraction=self._locals.convective_cloud_fraction,
            workspace_plume_t_tendency=self._locals.plume_t_tendency,
            workspace_plume_vapor_tendency=self._locals.plume_vapor_tendency,
            workspace_plume_condensate_tendency=self._locals.plume_condensate_tendency,
            workspace_plume_u_tendency=self._locals.plume_u_tendency,
            workspace_plume_v_tendency=self._locals.plume_v_tendency,
            workspace_plume_buoyancy_tendency=self._locals.plume_buoyancy_tendency,
            workspace_plume_liquid_number_tendency=self._locals.plume_liquid_number_tendency,
            workspace_plume_ice_number_tendency=self._locals.plume_ice_number_tendency,
            workspace_plume_liquid_tendency=self._locals.plume_liquid_tendency,
            workspace_plume_ice_tendency=self._locals.plume_ice_tendency,
            workspace_plume_subsidence_ice=self._locals.plume_subsidence_ice,
            workspace_plume_subsidence_liquid=self._locals.plume_subsidence_liquid,
            workspace_plume_subsidence_cloud_fraction=self._locals.plume_subsidence_cloud_fraction,
            workspace_source_t=self._locals.source_t,
            workspace_source_vapor=self._locals.source_vapor,
            workspace_source_condensate=self._locals.source_condensate,
            workspace_source_u=self._locals.source_u,
            workspace_source_v=self._locals.source_v,
            workspace_source_buoyancy=self._locals.source_buoyancy,
            workspace_source_liquid_number=self._locals.source_liquid_number,
            workspace_source_ice_number=self._locals.source_ice_number,
            workspace_source_liquid=self._locals.source_liquid,
            workspace_source_ice=self._locals.source_ice,
            workspace_subsidence_ice=self._locals.subsidence_ice,
            workspace_subsidence_liquid=self._locals.subsidence_liquid,
            workspace_subsidence_cloud_fraction=self._locals.subsidence_cloud_fraction,
            workspace_evaporation_sublimation=self._locals.evaporation_sublimation,
            workspace_precipitation_flux=self._locals.precipitation_flux,
            workspace_precipitation_rate=self._locals.precipitation_rate,
            workspace_lightning_density=self._locals.lightning_density,
            workspace_work_function_0=self._locals.work_function_0,
            workspace_work_function_1=self._locals.work_function_1,
            workspace_work_function_2=self._locals.work_function_2,
            workspace_work_function_3=self._locals.work_function_3,
            workspace_work_function_boundary_layer=self._locals.work_function_boundary_layer,
            workspace_work_function_inhibition=self._locals.work_function_inhibition,
            workspace_timescale_boundary_layer=self._locals.timescale_boundary_layer,
            workspace_timescale_deep=self._locals.timescale_deep,
            workspace_timescale_mid=self._locals.timescale_mid,
            workspace_aerosol_optical_thickness=self._locals.aerosol_optical_thickness,
            workspace_surface_t=self._locals.surface_t,
            workspace_ocean_fraction=self._locals.ocean_fraction,
            workspace_grid_length=self._locals.grid_length,
            workspace_column_saturation=self._locals.column_saturation,
            workspace_dynamics_p=self._locals.dynamics_p,
            workspace_dynamics_mass=self._locals.dynamics_mass,
            workspace_dynamics_layer_height=self._locals.dynamics_layer_height,
            workspace_dynamics_edge_height=self._locals.dynamics_edge_height,
            workspace_edge_height=self._locals.edge_height,
            workspace_diffusivity=self._locals.diffusivity,
            workspace_ccn=self._locals.ccn,
            workspace_w_subgrid_deep=self._locals.w_subgrid_deep,
            workspace_w_subgrid_mid=self._locals.w_subgrid_mid,
            workspace_w_subgrid_shallow=self._locals.w_subgrid_shallow,
            workspace_grid_forcing_t=self._locals.grid_forcing_t,
            workspace_subgrid_forcing_t=self._locals.subgrid_forcing_t,
            workspace_subgrid_forcing_vapor=self._locals.subgrid_forcing_vapor,
            workspace_dz=self._locals.dz,
            workspace_air_density=self._locals.air_density,
            workspace_plume_surface_longitude=self._locals.plume_surface.longitude,
            workspace_plume_surface_latitude=self._locals.plume_surface.latitude,
            workspace_convection_fraction=self._locals.convection_fraction,
            workspace_surface_type=self._locals.surface_type,
            workspace_stochastic_multiplier=self._locals.stochastic_multiplier,
            workspace_feedback_vapor_tendency=self._locals.feedback.vapor_tendency,
            workspace_plume_environment_temperature_perturbation=self._locals.plume_environment.temperature_perturbation,
            workspace_t=self._locals.t,
            workspace_vapor=self._locals.vapor,
            workspace_current_vapor=self._locals.current_vapor,
            workspace_p=self._locals.p,
            workspace_layer_height=self._locals.layer_height,
            workspace_u=self._locals.u,
            workspace_v=self._locals.v,
            workspace_mass=self._locals.mass,
            workspace_omega=self._locals.omega,
            workspace_buoyancy_excess=self._locals.buoyancy_excess,
            workspace_advective_forcing_t=self._locals.advective_forcing_t,
            workspace_grid_forcing_vapor=self._locals.grid_forcing_vapor,
            workspace_ice=self._locals.ice,
            workspace_liquid=self._locals.liquid,
            workspace_cloud_fraction=self._locals.cloud_fraction,
            workspace_plume_environment_current_vapor=self._locals.plume_environment.current_vapor,
            workspace_plume_environment_pressure=self._locals.plume_environment.pressure,
            workspace_plume_environment_density=self._locals.plume_environment.density,
            workspace_plume_environment_u=self._locals.plume_environment.u,
            workspace_plume_environment_v=self._locals.plume_environment.v,
            workspace_plume_environment_mass=self._locals.plume_environment.mass,
            workspace_plume_environment_omega=self._locals.plume_environment.omega,
            workspace_plume_environment_buoyancy=self._locals.plume_environment.buoyancy,
            workspace_plume_environment_t_advected=self._locals.plume_environment.t_advected,
            workspace_plume_environment_vapor_advected=self._locals.plume_environment.vapor_advected,
            workspace_plume_environment_ice=self._locals.plume_environment.ice,
            workspace_plume_environment_liquid=self._locals.plume_environment.liquid,
            workspace_plume_environment_cloud_fraction=self._locals.plume_environment.cloud_fraction,
            workspace_surface_pressure=self._locals.surface_pressure,
            workspace_topography=self._locals.topography,
            workspace_pbl_level=self._locals.pbl_level,
            workspace_plume_environment_t=self._locals.plume_environment.t,
            workspace_plume_environment_vapor=self._locals.plume_environment.vapor,
            workspace_plume_environment_height=self._locals.plume_environment.height,
            workspace_surface_heat_flux=self._locals.surface_heat_flux,
            workspace_surface_moisture_flux=self._locals.surface_moisture_flux,
            workspace_plume_surface_pressure=self._locals.plume_surface.pressure,
            workspace_plume_surface_topography=self._locals.plume_surface.topography,
            workspace_plume_surface_sensible_heat_flux=self._locals.plume_surface.sensible_heat_flux,
            workspace_plume_surface_latent_heat_flux=self._locals.plume_surface.latent_heat_flux,
            workspace_plume_surface_velocity_scale=self._locals.plume_surface.velocity_scale,
            workspace_plume_surface_t_excess=self._locals.plume_surface.t_excess,
            workspace_plume_surface_vapor_excess=self._locals.plume_surface.vapor_excess,
            workspace_feedback_vapor_fix=self._locals.feedback.vapor_fix,
            workspace_plume_surface_last_error=self._locals.plume_surface.last_error,
            tracer_workspace_source=self._tracer_locals.source,
            tracer_workspace_tendency_shallow=self._tracer_locals.tendency_shallow,
            tracer_workspace_tendency_mid=self._tracer_locals.tendency_mid,
            tracer_workspace_tendency_deep=self._tracer_locals.tendency_deep,
            tracer_workspace_chemistry=self._tracer_locals.chemistry,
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
                workspace_plume_t_tendency=self._locals.plume_t_tendency,
                workspace_plume_vapor_tendency=self._locals.plume_vapor_tendency,
                workspace_plume_condensate_tendency=self._locals.plume_condensate_tendency,
                workspace_plume_liquid_number_tendency=self._locals.plume_liquid_number_tendency,
                workspace_plume_ice_number_tendency=self._locals.plume_ice_number_tendency,
                workspace_plume_liquid_tendency=self._locals.plume_liquid_tendency,
                workspace_plume_ice_tendency=self._locals.plume_ice_tendency,
                workspace_plume_u_tendency=self._locals.plume_u_tendency,
                workspace_plume_v_tendency=self._locals.plume_v_tendency,
                workspace_feedback_vapor_fix=self._locals.feedback.vapor_fix,
                workspace_precipitation=self._locals.precipitation,
                workspace_work_function_0=self._locals.work_function_0,
                workspace_work_function_1=self._locals.work_function_1,
                workspace_work_function_boundary_layer=self._locals.work_function_boundary_layer,
                workspace_work_function_inhibition=self._locals.work_function_inhibition,
                workspace_timescale_boundary_layer=self._locals.timescale_boundary_layer,
                workspace_timescale_deep=self._locals.timescale_deep,
                workspace_timescale_mid=self._locals.timescale_mid,
                workspace_lightning_density=self._locals.lightning_density,
                tracer_workspace_tendency_deep=self._tracer_locals.tendency_deep,
                tracer_workspace_tendency_mid=self._tracer_locals.tendency_mid,
                tracer_workspace_tendency_shallow=self._tracer_locals.tendency_shallow,
                workspace_precipitation_rate=self._locals.precipitation_rate,
                workspace_evaporation_sublimation=self._locals.evaporation_sublimation,
                workspace_precipitation_flux=self._locals.precipitation_flux,
                tracer_workspace_source=self._tracer_locals.source,
                workspace_do_this_column=self._locals.do_this_column,
                workspace_w_subgrid_deep=self._locals.w_subgrid_deep,
                workspace_w_subgrid_shallow=self._locals.w_subgrid_shallow,
                workspace_w_subgrid_mid=self._locals.w_subgrid_mid,
                workspace_error_code=self._locals.error_code,
                workspace_cloud_top_level=self._locals.cloud_top_level,
                workspace_cloud_base_mass_flux=self._locals.cloud_base_mass_flux,
                workspace_downdraft_efficiency=self._locals.downdraft_efficiency,
                workspace_updraft_mass_flux=self._locals.updraft_mass_flux,
                workspace_downdraft_mass_flux=self._locals.downdraft_mass_flux,
                workspace_updraft_entrainment=self._locals.updraft_entrainment,
                workspace_updraft_detrainment=self._locals.updraft_detrainment,
                workspace_updraft_liquid=self._locals.updraft_liquid,
                workspace_updraft_t=self._locals.updraft_t,
                workspace_updraft_precipitation=self._locals.updraft_precipitation,
                workspace_downdraft_precipitation=self._locals.downdraft_precipitation,
                workspace_source_condensate=self._locals.source_condensate,
                workspace_p=self._locals.p,
                workspace_vapor=self._locals.vapor,
                workspace_dz=self._locals.dz,
                workspace_air_density=self._locals.air_density,
                workspace_scale_dependence=self._locals.scale_dependence,
                workspace_source_t=self._locals.source_t,
                workspace_source_vapor=self._locals.source_vapor,
                workspace_source_u=self._locals.source_u,
                workspace_source_v=self._locals.source_v,
                workspace_source_liquid_number=self._locals.source_liquid_number,
                workspace_source_ice_number=self._locals.source_ice_number,
                workspace_source_liquid=self._locals.source_liquid,
                workspace_source_ice=self._locals.source_ice,
                chemistry_tracers=convection_tracers.tracers,
                surface_rate=state.convection_state.deep_precipitation.surface_rate,
                evaporation_sublimation=gf_evaporation_sublimation,
                precipitation_flux=gf_precipitation_flux,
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
