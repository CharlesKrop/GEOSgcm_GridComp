from dataclasses import fields

import numpy as np
from ndsl import Backend, Local, NDSLRuntime, QuantityFactory, StencilFactory
from ndsl.boilerplate import get_factories_single_tile_orchestrated
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.typing import Float, Int
from ndsl.stencils.basic_operations_2d import copy_2d

from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.locals import GFLocals
from pyMoist.convection.gf.preprocessing import GFPreprocessing
from pyMoist.saturation_tables import get_saturation_vapor_pressure_table
from pyMoist.state import PhysicsState


def _smoke_config() -> GFConfig:
    """Use a minimal supported configuration with only the shallow plume enabled."""
    values = {item.name: item.type(0) for item in fields(GFConfig)}  # type: ignore
    values.update(
        DTIME=Float(300.0),
        USE_GF2020=Int(1),
        SHALLOW=Int(1),
        GF_MIN_AREA=Float(100000.0),
        SIGMA_DX=Float(100000.0),
        SIGMA_EXP=Float(1.0),
    )
    return GFConfig(**values)


def _set_vertical_profile(quantity, first: float, last: float) -> None:
    storage = quantity.field[:]
    profile = np.linspace(first, last, storage.shape[-1], dtype=storage.dtype)
    quantity.field[:] = np.broadcast_to(profile, storage.shape)


class _GFWorkspaceConsumer(NDSLRuntime):
    def __init__(self, stencil_factory: StencilFactory) -> None:
        super().__init__(stencil_factory)
        self._copy = stencil_factory.from_dims_halo(func=copy_2d, compute_dims=[I_DIM, J_DIM, K_DIM])

    def __call__(self, adjusted_area: Local, state: PhysicsState) -> None:
        self._copy(input=adjusted_area, output=state.grid_data.area)


class _GFPreprocessingSmokeDriver(NDSLRuntime):
    """Allocate GF locals in an NDSL runtime and exercise preprocessing."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
    ) -> None:
        super().__init__(stencil_factory)
        self._locals = GFLocals.make_locals(quantity_factory)
        saturation_tables = get_saturation_vapor_pressure_table(stencil_factory)
        self._preprocessing = GFPreprocessing(stencil_factory, config, saturation_tables)
        self._consumer = _GFWorkspaceConsumer(stencil_factory)

    def __call__(self, state: PhysicsState) -> None:
        self._preprocessing(
            alarm_is_ringing=True,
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
        self._consumer(self._locals.adjusted_area, state)


def test_gf_preprocessing_smoke() -> None:
    """Construct GF preprocessing, generate a state/workspace, and execute it."""
    stencil_factory, quantity_factory = get_factories_single_tile_orchestrated(
        4,
        4,
        4,
        0,
        backend=Backend("orch:dace:cpu:KIJ"),
    )
    config = _smoke_config()
    state = PhysicsState.full(quantity_factory, 0.0)

    # Supply monotonic, finite thermodynamic profiles; zero initialization alone
    # would make pressure-derived mass and density invalid for this smoke path.
    _set_vertical_profile(state.atmos.p_interface, 5000.0, 100000.0)
    _set_vertical_profile(state.atmos.z_interface, 16000.0, 0.0)
    state.atmos.t.field[:] = 280.0
    state.mixing_ratio.vapor.field[:] = 0.005
    state.surface.t_2m.field[:] = 280.0
    state.grid_data.area.field[:] = 1.0e6
    state.grid_data.convection_fraction.field[:] = 0.1
    state.surface.land_fraction.field[:] = 0.5

    preprocessing_driver = _GFPreprocessingSmokeDriver(stencil_factory, quantity_factory, config)
    preprocessing_driver(state)
    np.testing.assert_array_equal(state.grid_data.area.view[:], 910000.0)
