from ndsl import NDSLRuntime, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.dsl.gt4py import IJ, IJK, PARALLEL, computation, interval
from ndsl.dsl.typing import FloatField, FloatFieldIJ, IntField

from pyMoist.convection.gf.config import GF2020Config
from pyMoist.convection.gf.locals import GF2020Locals
from pyMoist.convection.gf.state import GF2020State


def prepare_gf2020_interface_fields(
    p_interface: FloatField,
    z_interface: FloatField,
    gf_interface_pressure_mb: FloatField,
    gf_interface_height: FloatField,
) -> None:
    """Map host interface pressure/height fields to GF units (source 322-440)."""
    with computation(PARALLEL), interval(...):
        gf_interface_pressure_mb = p_interface * 0.01
        gf_interface_height = z_interface


def prepare_gf2020_midpoint_fields(
    p_interface: FloatField,
    z_interface: FloatField,
    gf_pressure: FloatField,
    gf_pressure_mb: FloatField,
    gf_height: FloatField,
) -> None:
    """Derive 0-based mid-level GF pressure and height fields."""
    with computation(PARALLEL), interval(0, -1):
        gf_pressure = 0.5 * (p_interface + p_interface[0, 0, 1])
        gf_pressure_mb = gf_pressure * 0.01
        gf_height = 0.5 * (z_interface + z_interface[0, 0, 1])


def prepare_gf2020_2d_fields(
    surface_pressure: FloatFieldIJ,
    gf_surface_pressure_mb: FloatField,
    land_fraction: FloatFieldIJ,
    gf_land_fraction_ocean_form: FloatField,
    active_column: IntField,
) -> None:
    """Initialize source 2D surface and control fields."""
    with computation(PARALLEL), interval(0, 1):
        gf_surface_pressure_mb = surface_pressure * 0.01
        gf_land_fraction_ocean_form = 1.0 - land_fraction
        active_column = 0


class GFPreprocessing(NDSLRuntime):
    """Host-to-GF2020 mapping corresponding to GF2020_INTERFACE setup."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GF2020Config,
        state: GF2020State,
        locals: GF2020Locals,
    ) -> None:
        super().__init__(stencil_factory)
        self._config = config
        self._state = state
        self._locals = locals
        self._prepare_interface = stencil_factory.from_dims_halo(
            func=prepare_gf2020_interface_fields,
            compute_dims=[I_DIM, J_DIM, K_INTERFACE_DIM],
        )
        self._prepare_midpoints = stencil_factory.from_dims_halo(
            func=prepare_gf2020_midpoint_fields,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._prepare_2d = stencil_factory.from_dims_halo(
            func=prepare_gf2020_2d_fields,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

    def __call__(self) -> None:
        self._prepare_interface(
            p_interface=self._state.p_interface,
            z_interface=self._state.z_interface,
            gf_interface_pressure_mb=self._locals.gf_interface_pressure_mb,
            gf_interface_height=self._locals.gf_interface_height,
        )
        self._prepare_midpoints(
            p_interface=self._state.p_interface,
            z_interface=self._state.z_interface,
            gf_pressure=self._locals.gf_pressure,
            gf_pressure_mb=self._locals.gf_pressure_mb,
            gf_height=self._locals.gf_height,
        )
        self._prepare_2d(
            surface_pressure=self._state.surface_pressure,
            gf_surface_pressure_mb=self._locals.gf_surface_pressure_mb,
            land_fraction=self._state.land_fraction,
            gf_land_fraction_ocean_form=self._locals.gf_land_fraction_ocean_form,
            active_column=self._locals.active_column,
        )
