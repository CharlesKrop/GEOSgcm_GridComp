import dataclasses

from ndsl import Local, LocalState, NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import FORWARD, PARALLEL, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int

from pyMoist.constants import MAPL_GRAV
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.locals import CumulusParameterizationCoreLocals
from pyMoist.convection.gf.cumulus_parameterization.core.shared import cup_env, cup_env_clev
from pyMoist.convection.gf.cumulus_parameterization.locals import CumulusParameterizationLocals
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldPlume, IntFieldIJPlume
from pyMoist.shared.cloud_processes import ice_fraction


@dataclasses.dataclass
class EnvironmentalProfileLocals(LocalState):
    """Column scratch for normalizing the melting-layer profile."""

    melting_norm: Local = dataclasses.field(metadata={"name": "melting_norm", "dims": [I_DIM, J_DIM], "units": "kg m-2", "dtype": Float})
    pressure_span: Local = dataclasses.field(metadata={"name": "melting_pressure_span", "dims": [I_DIM, J_DIM], "units": "kg m-2", "dtype": Float})


def _hydrostatic_density_and_partition_defaults(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_height: FloatField,
    cloud_pressure: FloatField,
    density: FloatField,
    plume_cloud_pressure: FloatFieldPlume,
    hydrostatic_density: FloatField,
    liquid_fraction: FloatField,
    melting_layer: FloatField,
) -> None:
    """Initialize partition outputs and calculate hydrostatic cloud-level density.

    Args:
        plume: Plume index.
        error_code: Input per-plume column error codes.
        cloud_height: Input forced cloud-level height [m].
        cloud_pressure: Input forced cloud-level pressure [hPa].
        density: Input model-level air density [kg m-3].
        plume_cloud_pressure: Output cloud pressure for this plume [hPa].
        hydrostatic_density: Output hydrostatic density [kg m-3].
        liquid_fraction: Output initial liquid fraction.
        melting_layer: Output initial melting-layer profile.
    """
    from __externals__ import GRAV

    with computation(PARALLEL), interval(...):
        plume_cloud_pressure[0, 0, 0][plume] = cloud_pressure
        hydrostatic_density = 0.0
        liquid_fraction = 1.0
        melting_layer = 0.0
    with computation(PARALLEL), interval(0, -1):
        if error_code[0, 0][plume] == 0:
            dz = cloud_height[0, 0, 1] - cloud_height
            if dz == 0.0:
                hydrostatic_density = density
            else:
                hydrostatic_density = 100.0 * (cloud_pressure - cloud_pressure[0, 0, 1]) / (dz * GRAV)


def _partition_liquid_ice(
    plume: Int,
    error_code: IntFieldIJPlume,
    temperature: FloatField,
    cloud_pressure: FloatField,
    convection_fraction: FloatFieldIJ,
    surface_type: FloatFieldIJ,
    liquid_fraction: FloatField,
    melting_layer: FloatField,
    norm: FloatFieldIJ,
    pressure_span: FloatFieldIJ,
) -> None:
    """Apply and normalize the deep-plume liquid/ice melting partition.

    Args:
        plume: Plume index.
        error_code: Input per-plume column error codes.
        temperature: Input forced model-level temperature [K].
        cloud_pressure: Input forced cloud-level pressure [hPa].
        convection_fraction: Input convective cloud fraction.
        surface_type: Input surface category.
        liquid_fraction: Output liquid fraction on active levels.
        melting_layer: Input initialized profile; output normalized profile.
        norm: Output melting-profile integral scratch [kg m-2].
        pressure_span: Output column pressure-mass scratch [kg m-2].
    """
    from __externals__ import FRAC_MODIS, GRAV, ICE_POLYNOMIAL, k_end

    with computation(PARALLEL), interval(...):
        t_0 = 273.16
        t_ice = 235.16
        delta_t = 3.0
    with computation(PARALLEL), interval(0, -1):
        if error_code[0, 0][plume] == 0:
            if FRAC_MODIS == 1:
                liquid_fraction = 1.0 - ice_fraction(temperature, convection_fraction, surface_type, ICE_POLYNOMIAL)
            else:
                liquid_fraction = min(1.0, (max(0.0, temperature - t_ice) / (t_0 - t_ice)) ** 2)
            if temperature <= t_0 - delta_t:
                melting_layer = 0.0
            elif temperature < t_0 + delta_t and temperature > t_0 - delta_t:
                melting_layer = ((temperature - (t_0 - delta_t)) / (2.0 * delta_t)) ** 2
            else:
                melting_layer = 1.0
            melting_layer = melting_layer * (1.0 - melting_layer)
    with computation(FORWARD), interval(0, 1):
        norm = 0.0
        pressure_span = 100.0 * (cloud_pressure - cloud_pressure.at(K=k_end - 1)) / GRAV
    with computation(FORWARD), interval(0, -2):
        if error_code[0, 0][plume] == 0:
            dp = 100.0 * (cloud_pressure - cloud_pressure[0, 0, 1])
            norm = norm + melting_layer * dp / GRAV
    with computation(PARALLEL), interval(...):
        if error_code[0, 0][plume] == 0:
            melting_layer = melting_layer / (norm + 1.0e-6) * pressure_span


class EnvironmentalThermodynamicsAndProfiles(NDSLRuntime):
    """Calculate environmental and cloud-level profiles for one plume."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        scheme_config: CumulusParameterizationConfig,
    ) -> None:
        """Allocate scratch and compile environmental profile stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate column scratch.
            config: GF interface and shared-physics settings.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)
        self._scheme_config = scheme_config
        self._locals = EnvironmentalProfileLocals.make_locals(quantity_factory)
        externals = {
            "CP": constants.CP,
            "XLV": constants.XLV,
            "GRAV": MAPL_GRAV,
            "MAX_QSAT": constants.MAX_QSAT,
        }
        self._cup_env = stencil_factory.from_dims_halo(
            func=cup_env,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={**externals, "SATUR_CALC": scheme_config.general.SATUR_CALC},
        )
        self._cup_env_clev = stencil_factory.from_dims_halo(
            func=cup_env_clev,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={**externals, "CLEV_GRID": scheme_config.general.CLEV_GRID},
        )
        self._hydrostatic_density_and_partition_defaults = stencil_factory.from_dims_halo(
            func=_hydrostatic_density_and_partition_defaults,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"GRAV": MAPL_GRAV},
        )
        self._partition_liquid_ice = stencil_factory.from_dims_halo(
            func=_partition_liquid_ice,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "FRAC_MODIS": scheme_config.triggers.FRAC_MODIS,
                "ICE_POLYNOMIAL": config.ICE_FRACTION_POLYNOMIAL,
                "GRAV": MAPL_GRAV,
            },
        )

    def __call__(self, plume: Int, interface_locals: CumulusParameterizationLocals, core_locals: CumulusParameterizationCoreLocals) -> None:
        """Calculate the environmental profiles for one enabled plume.

        Args:
            plume: Plume index in deep, shallow, mid order.
            interface_locals: Input and per-plume output workspace.
            core_locals: Input and output plume-core workspace.

        """
        env = interface_locals.plume_environment
        surface = interface_locals.plume_surface
        work = core_locals.environment
        forcing = core_locals.forcing
        transport = core_locals.transport

        # Calculate moist static energy, heights, and saturation profiles.
        self._cup_env(plume, interface_locals.error_code, env.t, env.vapor, env.pressure, work.z, work.qes, work.he, work.hes)
        self._cup_env(plume, interface_locals.error_code, forcing.temperature, forcing.vapor, env.pressure, env.height, work.qeso, work.heo, work.heso)

        # Model sounding output (optional).
        if self._scheme_config.general.OUTPUT_SOUND == 1:
            ndsl_log.error("GF2020 sounding output is not implemented.")

        # Interpolate environmental values to staggered cloud levels.
        self._cup_env_clev(
            plume,
            interface_locals.error_code,
            env.t,
            work.qes,
            env.vapor,
            work.he,
            work.hes,
            work.z,
            env.pressure,
            env.u,
            env.v,
            surface.pressure,
            surface.topography,
            work.qes_cup,
            work.q_cup,
            work.he_cup,
            work.hes_cup,
            work.z_cup,
            work.p_cup,
            work.gamma_cup,
            work.t_cup,
            work.u_cup,
            work.v_cup,
        )
        self._cup_env_clev(
            plume,
            interface_locals.error_code,
            forcing.temperature,
            work.qeso,
            forcing.vapor,
            work.heo,
            work.heso,
            env.height,
            env.pressure,
            env.u,
            env.v,
            surface.pressure,
            surface.topography,
            work.qeso_cup,
            work.qo_cup,
            work.heo_cup,
            work.heso_cup,
            work.zo_cup,
            work.po_cup,
            work.gammao_cup,
            work.tn_cup,
            work.u_cup,
            work.v_cup,
        )

        # Calculate air density on cloud levels (hydrostatic balance).
        # Partition liquid and ice cloud contents.
        self._hydrostatic_density_and_partition_defaults(
            plume,
            interface_locals.error_code,
            work.zo_cup,
            work.po_cup,
            env.density,
            interface_locals.cloud_pressure,
            transport.rho_hydr,
            transport.p_liq_ice,
            transport.melting_layer,
        )
        if self._scheme_config.internal.MELT_GLAC and plume == constants.DEEP:
            self._partition_liquid_ice(
                plume,
                interface_locals.error_code,
                forcing.temperature,
                work.po_cup,
                interface_locals.convection_fraction,
                interface_locals.surface_type,
                transport.p_liq_ice,
                transport.melting_layer,
                self._locals.melting_norm,
                self._locals.pressure_span,
            )
