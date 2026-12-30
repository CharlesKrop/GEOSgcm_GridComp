from typing import TYPE_CHECKING

from ndsl import NDSLRuntime, Quantity, QuantityFactory, State, StencilFactory

from pyMoist.convection.gf.config import GFConfig, check_config
from pyMoist.convection.gf.cumulus_parameterization import GF2020CumulusParameterization
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig
from pyMoist.convection.gf.locals import GFLocals
from pyMoist.convection.gf.postprocessing import GFPostprocessing
from pyMoist.convection.gf.preprocessing import GFPreprocessing
from pyMoist.convection_tracers import ConvectionTracers
from pyMoist.saturation_tables import get_saturation_vapor_pressure_table

if TYPE_CHECKING:
    from pyMoist.state import PhysicsState
else:
    PhysicsState = State


class GF(NDSLRuntime):
    """Coordinate GF preprocessing, cumulus parameterization, and postprocessing."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        use_gcc_washout: Quantity,
        cumulus_parameterization_config: GF2020CumulusParameterizationConfig | None = None,
    ) -> None:
        """Initialize GF components and their shared workspace.

        Args:
            stencil_factory: Factory used to compile NDSL stencils.
            quantity_factory: Factory used to allocate workspace fields.
            config: GF interface configuration.
            cumulus_parameterization_config: Scheme controls, or None to use Fortran module defaults without MAPL overrides.
            use_gcc_washout: Per-species flags from the populated tracer state;
                initialize GF after these are available and keep them unchanged
                for this instance.
        """
        super().__init__(stencil_factory)

        check_config(config)

        self._locals = GFLocals.make_locals(quantity_factory)
        saturation_tables = get_saturation_vapor_pressure_table(stencil_factory)

        self._preprocessing = GFPreprocessing(stencil_factory, config, saturation_tables)

        self._cumulus_parameterization = GF2020CumulusParameterization(
            stencil_factory,
            quantity_factory,
            config,
            use_gcc_washout,
            cumulus_parameterization_config,
        )

        self._postprocessing = GFPostprocessing(stencil_factory, quantity_factory, config)

    def __call__(self, state: PhysicsState, alarm_is_ringing: bool, convection_tracers: ConvectionTracers) -> None:
        """Run GF using the supplied moist-physics state.

        Args:
            state: Shared inputs and convection diagnostics updated in place.
            alarm_is_ringing: Whether to run GF rather than reuse held tendencies.
            convection_tracers: Host-order chemistry tracers, required for tracer transport.
        """
        self._preprocessing(
            alarm_is_ringing=alarm_is_ringing,
            z_interface=state.atmos.z_interface,
            p_interface=state.atmos.p_interface,
            t=state.atmos.t,
            omega=state.atmos.omega,
            mixing_ratio_vapor=state.mixing_ratio.vapor,
            area=state.grid_data.area,
            convection_fraction=state.grid_data.convection_fraction,
            buoyancy=state.atmos.buoyancy,
            edge_height_above_surface=self._locals.edge_height_above_surface,
            p=self._locals.p,
            p_kappa=self._locals.p_kappa,
            layer_height_above_surface=self._locals.layer_height_above_surface,
            th=self._locals.th,
            mass=self._locals.mass,
            w=self._locals.w,
            adjusted_area=self._locals.adjusted_area,
            w_subgrid_deep=state.convection_state.gf_state.plume.w_subgrid_deep,
            w_subgrid_mid=state.convection_state.gf_state.plume.w_subgrid_mid,
            w_subgrid_shallow=state.convection_state.gf_state.plume.w_subgrid_shallow,
            dliquid_dt=state.convection_state.deep_tendencies.liquid,
            dice_dt=state.convection_state.deep_tendencies.ice,
            ddroplet_number_dt=state.convection_state.deep_tendencies.droplet_number,
            dice_number_dt=state.convection_state.deep_tendencies.ice_number,
            precipitable_water=state.convection_state.gf_state.closure.precipitable_water,
            saturation_precipitable_water=state.convection_state.gf_state.closure.saturation_precipitable_water,
            stochastic_multiplier=self._locals.stochastic_multiplier,
            stochastic_multiplier_diagnostic=state.convection_state.gf_state.closure.stochastic_multiplier,
        )
        if alarm_is_ringing:
            self._cumulus_parameterization(
                state,
                convection_tracers,
                gf_adjusted_area=self._locals.adjusted_area,
                gf_edge_height_above_surface=self._locals.edge_height_above_surface,
                gf_evaporation_sublimation=self._locals.evaporation_sublimation,
                gf_layer_height_above_surface=self._locals.layer_height_above_surface,
                gf_mass=self._locals.mass,
                gf_p=self._locals.p,
                gf_precipitation_flux=self._locals.precipitation_flux,
                gf_stochastic_multiplier=self._locals.stochastic_multiplier,
            )

        self._postprocessing(
            alarm_is_ringing=alarm_is_ringing,
            t=state.atmos.t,
            u=state.atmos.u,
            v=state.atmos.v,
            vapor=state.mixing_ratio.vapor,
            large_scale_liquid=state.mixing_ratio.large_scale_liquid,
            convective_liquid=state.mixing_ratio.convective_liquid,
            large_scale_ice=state.mixing_ratio.large_scale_ice,
            convective_ice=state.mixing_ratio.convective_ice,
            convective_cloud_fraction=state.cloud_fraction.convective,
            convection_fraction=state.grid_data.convection_fraction,
            surface_type=state.grid_data.surface_type,
            du_dt=state.convection_state.deep_tendencies.u,
            dv_dt=state.convection_state.deep_tendencies.v,
            dt_dt=state.convection_state.deep_tendencies.t,
            dvapor_dt=state.convection_state.deep_tendencies.vapor,
            dliquid_dt=state.convection_state.deep_tendencies.liquid,
            dice_dt=state.convection_state.deep_tendencies.ice,
            dcloud_fraction_dt=state.convection_state.deep_tendencies.cloud_fraction,
            condensate_source=state.convection_state.deep_cloud.condensate_source,
            detrained_mass_flux=state.convection_state.deep_cloud.detrained_mass_flux,
            condensate=state.convection_state.deep_cloud.condensate,
            precipitation_generated=state.convection_state.deep_cloud.precipitation_generated,
            evaporation_sublimation=self._locals.evaporation_sublimation,
            precipitation_flux=self._locals.precipitation_flux,
            evaporation=state.convection_state.deep_precipitation.evaporation,
            sublimation=state.convection_state.deep_precipitation.sublimation,
            liquid_flux=state.convection_state.deep_precipitation.liquid_flux,
            ice_flux=state.convection_state.deep_precipitation.ice_flux,
            ice_fraction_diagnostic=state.convection_state.deep_cloud.ice_fraction,
            rain_source=state.convection_state.deep_precipitation.rain_source,
            water_path=state.convection_state.deep_cloud.water_path,
            fill_tendency_vapor=state.convection_state.deep_fill_tendencies.vapor,
            fill_tendency_large_scale_liquid=state.convection_state.deep_fill_tendencies.large_scale_liquid,
            fill_tendency_convective_liquid=state.convection_state.deep_fill_tendencies.convective_liquid,
            fill_tendency_large_scale_ice=state.convection_state.deep_fill_tendencies.large_scale_ice,
            fill_tendency_convective_ice=state.convection_state.deep_fill_tendencies.convective_ice,
            mass=self._locals.mass,
        )
