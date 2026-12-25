import dataclasses

from ndsl import Local, LocalState, NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import FORWARD, PARALLEL, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int

from pyMoist.constants import MAPL_GRAV
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.shared import cup_env, cup_env_clev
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
    """Run section 2: environmental thermodynamics and profiles."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        scheme_config: GF2020CumulusParameterizationConfig,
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

    def __call__(
        self,
        plume: Int,
        error_code: Local,
        plume_environment_t: Local,
        plume_environment_vapor: Local,
        plume_environment_pressure: Local,
        environment_z: Local,
        environment_qes: Local,
        environment_he: Local,
        environment_hes: Local,
        forcing_temperature: Local,
        forcing_vapor: Local,
        plume_environment_height: Local,
        environment_qeso: Local,
        environment_heo: Local,
        environment_heso: Local,
        plume_environment_u: Local,
        plume_environment_v: Local,
        plume_surface_pressure: Local,
        plume_surface_topography: Local,
        environment_qes_cup: Local,
        environment_q_cup: Local,
        environment_he_cup: Local,
        environment_hes_cup: Local,
        environment_z_cup: Local,
        environment_p_cup: Local,
        environment_gamma_cup: Local,
        environment_t_cup: Local,
        environment_u_cup: Local,
        environment_v_cup: Local,
        environment_qeso_cup: Local,
        environment_qo_cup: Local,
        environment_heo_cup: Local,
        environment_heso_cup: Local,
        environment_zo_cup: Local,
        environment_po_cup: Local,
        environment_gammao_cup: Local,
        environment_tn_cup: Local,
        plume_environment_density: Local,
        cloud_pressure: Local,
        transport_rho_hydr: Local,
        transport_p_liq_ice: Local,
        transport_melting_layer: Local,
        convection_fraction: Local,
        surface_type: Local,
    ) -> None:
        """Calculate the environmental profiles for one enabled plume.

        Args:
            plume: Plume index in deep, shallow, mid order.
            error_code: Input column error codes, indexed by plume. Shape: [I, J, PLUME].
            plume_environment_t: Input environmental temperature [K]. Shape: [I, J, K].
            plume_environment_vapor: Input environmental vapor mixing ratio [kg kg-1]. Shape: [I, J, K].
            plume_environment_pressure: Input pressure [hPa]. Shape: [I, J, K].
            environment_z: Input model-level height [m]. Shape: [I, J, K].
            environment_qes: Output saturation mixing ratio [kg kg-1]. Shape: [I, J, K].
            environment_he: Output moist static energy [J kg-1]. Shape: [I, J, K].
            environment_hes: Output saturated moist static energy [J kg-1]. Shape: [I, J, K].
            forcing_temperature: Input environmental temperature [K]. Shape: [I, J, K].
            forcing_vapor: Input environmental vapor mixing ratio [kg kg-1]. Shape: [I, J, K].
            plume_environment_height: Input model-level height [m]. Shape: [I, J, K].
            environment_qeso: Output saturation mixing ratio [kg kg-1]. Shape: [I, J, K].
            environment_heo: Output moist static energy [J kg-1]. Shape: [I, J, K].
            environment_heso: Output saturated moist static energy [J kg-1]. Shape: [I, J, K].
            plume_environment_u: Input model-level zonal wind [m s-1]. Shape: [I, J, K].
            plume_environment_v: Input model-level meridional wind [m s-1]. Shape: [I, J, K].
            plume_surface_pressure: Input surface pressure [hPa]. Shape: [I, J].
            plume_surface_topography: Input surface elevation [m]. Shape: [I, J].
            environment_qes_cup: Output cloud-level saturation mixing ratio [kg kg-1]. Shape: [I, J, K].
            environment_q_cup: Output cloud-level vapor mixing ratio [kg kg-1]. Shape: [I, J, K].
            environment_he_cup: Output cloud-level moist static energy [J kg-1]. Shape: [I, J, K].
            environment_hes_cup: Output cloud-level saturation moist static energy [J kg-1]. Shape: [I, J, K].
            environment_z_cup: Output cloud-level height [m]. Shape: [I, J, K].
            environment_p_cup: Output cloud-level pressure [hPa]. Shape: [I, J, K].
            environment_gamma_cup: Output cloud-level thermodynamic coefficient. Shape: [I, J, K].
            environment_t_cup: Output cloud-level temperature [K]. Shape: [I, J, K].
            environment_u_cup: Output cloud-level zonal wind [m s-1]. Shape: [I, J, K].
            environment_v_cup: Output cloud-level meridional wind [m s-1]. Shape: [I, J, K].
            environment_qeso_cup: Output cloud-level saturation mixing ratio [kg kg-1]. Shape: [I, J, K].
            environment_qo_cup: Output cloud-level vapor mixing ratio [kg kg-1]. Shape: [I, J, K].
            environment_heo_cup: Output cloud-level moist static energy [J kg-1]. Shape: [I, J, K].
            environment_heso_cup: Output cloud-level saturation moist static energy [J kg-1]. Shape: [I, J, K].
            environment_zo_cup: Output cloud-level height [m]. Shape: [I, J, K].
            environment_po_cup: Output cloud-level pressure [hPa]. Shape: [I, J, K].
            environment_gammao_cup: Output cloud-level thermodynamic coefficient. Shape: [I, J, K].
            environment_tn_cup: Output cloud-level temperature [K]. Shape: [I, J, K].
            plume_environment_density: Input model-level air density [kg m-3]. Shape: [I, J, K].
            cloud_pressure: Output cloud pressure for this plume [hPa]. Shape: [I, J, K, PLUME].
            transport_rho_hydr: Output hydrostatic density [kg m-3]. Shape: [I, J, K].
            transport_p_liq_ice: Output initial liquid fraction. Shape: [I, J, K].
            transport_melting_layer: Output initial melting-layer profile. Shape: [I, J, K].
            convection_fraction: Input convective cloud fraction. Shape: [I, J].
            surface_type: Input surface category. Shape: [I, J].
        """

        # 2. Environmental thermodynamics & profiles.
        # Calculate moist static energy, heights, and saturation profiles.
        self._cup_env(
            plume, error_code, plume_environment_t, plume_environment_vapor, plume_environment_pressure, environment_z, environment_qes, environment_he, environment_hes
        )
        self._cup_env(
            plume,
            error_code,
            forcing_temperature,
            forcing_vapor,
            plume_environment_pressure,
            plume_environment_height,
            environment_qeso,
            environment_heo,
            environment_heso,
        )

        # Model sounding output (optional).
        if self._scheme_config.general.OUTPUT_SOUND == 1:
            ndsl_log.error("GF2020 sounding output is not implemented. You should have been caught by the config checker.")

        # Interpolate environmental values to staggered cloud levels.
        self._cup_env_clev(
            plume,
            error_code,
            plume_environment_t,
            environment_qes,
            plume_environment_vapor,
            environment_he,
            environment_hes,
            environment_z,
            plume_environment_pressure,
            plume_environment_u,
            plume_environment_v,
            plume_surface_pressure,
            plume_surface_topography,
            environment_qes_cup,
            environment_q_cup,
            environment_he_cup,
            environment_hes_cup,
            environment_z_cup,
            environment_p_cup,
            environment_gamma_cup,
            environment_t_cup,
            environment_u_cup,
            environment_v_cup,
        )
        self._cup_env_clev(
            plume,
            error_code,
            forcing_temperature,
            environment_qeso,
            forcing_vapor,
            environment_heo,
            environment_heso,
            plume_environment_height,
            plume_environment_pressure,
            plume_environment_u,
            plume_environment_v,
            plume_surface_pressure,
            plume_surface_topography,
            environment_qeso_cup,
            environment_qo_cup,
            environment_heo_cup,
            environment_heso_cup,
            environment_zo_cup,
            environment_po_cup,
            environment_gammao_cup,
            environment_tn_cup,
            environment_u_cup,
            environment_v_cup,
        )

        # Calculate air density on cloud levels (hydrostatic balance).
        # Partition liquid and ice cloud contents.
        self._hydrostatic_density_and_partition_defaults(
            plume,
            error_code,
            environment_zo_cup,
            environment_po_cup,
            plume_environment_density,
            cloud_pressure,
            transport_rho_hydr,
            transport_p_liq_ice,
            transport_melting_layer,
        )
        if self._scheme_config.internal.MELT_GLAC and plume == constants.DEEP:
            self._partition_liquid_ice(
                plume,
                error_code,
                forcing_temperature,
                environment_po_cup,
                convection_fraction,
                surface_type,
                transport_p_liq_ice,
                transport_melting_layer,
                self._locals.melting_norm,
                self._locals.pressure_span,
            )
