from ndsl import NDSLRuntime, QuantityFactory, StencilFactory

from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization.gf2020 import GF2020CumulusParameterization
from pyMoist.convection.gf.locals import GFLocals
from pyMoist.convection.gf.postprocessing import GFPostprocessing
from pyMoist.convection.gf.preprocessing import GFPreprocessing
from pyMoist.saturation_tables import get_saturation_vapor_pressure_table
from pyMoist.state import PhysicsState


class GF(NDSLRuntime):
    """Coordinate GF preprocessing, cumulus parameterization, and postprocessing."""

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory, config: GFConfig) -> None:
        """Initialize GF components and their shared workspace.

        Args:
            stencil_factory: Factory used to compile NDSL stencils.
            quantity_factory: Factory used to allocate workspace fields.
            config: GF interface configuration.
        """
        super().__init__(stencil_factory)

        self._locals = GFLocals.make_locals(quantity_factory)
        saturation_tables = get_saturation_vapor_pressure_table(stencil_factory)

        self._preprocessing = GFPreprocessing(stencil_factory, quantity_factory, config, saturation_tables)

        # NOTE FOR TOBIAS: everything inside GF2020_INTERFACE in GEOS_GF_InterfaceMod.F90
        self._cumulus_parameterization = GF2020CumulusParameterization(stencil_factory, quantity_factory)
        
        # NOTE FOR TOBIAS: everything after GF2020_INTERFACE in GEOS_GF_InterfaceMod.F90
        self._postprocessing = GFPostprocessing(stencil_factory, quantity_factory)

    def __call__(self, state: PhysicsState) -> None:
        """Run GF using the supplied moist-physics state.

        Args:
            state: Shared inputs and convection diagnostics updated in place.
        """
        self._preprocessing(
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
        self._cumulus_parameterization()
        self._postprocessing()
