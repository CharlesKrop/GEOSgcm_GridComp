import dataclasses

from ndsl import Local, LocalState, NDSLRuntime, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import FORWARD, PARALLEL, atan, computation, function, interval, log
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntFieldIJ

from pyMoist.constants import MAPL_GRAV
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.shared import get_cloud_bc
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldPlume, IntFieldIJPlume


@dataclasses.dataclass
class TriggeringLocals(LocalState):
    """Column scratch for cold-pool entrainment adjustment."""

    entrainment_multiplier: Local = dataclasses.field(metadata={"name": "trigger_entrainment_multiplier", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float})


def _find_source_levels(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_height: FloatField,
    topography: FloatFieldIJ,
    max_origin_height: FloatFieldIJ,
    detrainment_height: FloatFieldIJ,
    moist_static_energy: FloatField,
    max_origin_level: IntFieldIJ,
    detrainment_level: IntFieldIJ,
    origin_level: IntFieldIJPlume,
) -> None:
    """Find height-based bounds and the maximum-energy source level.

    Args:
        plume: Plume index.
        error_code: Input/output column error codes by plume.
        cloud_height: Input forced cloud-level height [m].
        topography: Input surface elevation [m].
        max_origin_height: Input origin-height limit above terrain [m].
        detrainment_height: Input detrainment-height threshold [m].
        moist_static_energy: Input forced cloud-level moist static energy [J kg-1].
        max_origin_level: Input/output zero-based maximum source level.
        detrainment_level: Output zero-based detrainment level when a crossing exists.
        origin_level: Output zero-based source level by plume.
    """
    from __externals__ import k_end

    with computation(FORWARD), interval(0, 1):
        origin_level[0, 0][plume] = 0
        if error_code[0, 0][plume] == 0:
            level = 0
            found = False
            while level <= k_end - 1 and not found:
                if cloud_height.at(K=level) > max_origin_height + topography:
                    max_origin_level = level
                    found = True
                level += 1
            level = 0
            found = False
            while level <= k_end - 1 and not found:
                if cloud_height.at(K=level) > detrainment_height + topography:
                    detrainment_level = level
                    found = True
                level += 1
            start = 1
            if plume == constants.SHALLOW:
                start = 0
            best_level = start
            best_energy = moist_static_energy.at(K=start)
            level = start + 1
            while level <= max_origin_level + 1:
                if moist_static_energy.at(K=level) > best_energy:
                    best_level = level
                    best_energy = moist_static_energy.at(K=level)
                level += 1
            if plume == constants.SHALLOW:
                best_level = min(1, best_level)
                if best_level > max_origin_level:
                    error_code[0, 0][plume] = 2
            elif best_level > max_origin_level:
                best_level = start
            origin_level[0, 0][plume] = best_level


def _precipitation_cwv_factor(
    plume: Int,
    error_code: IntFieldIJPlume,
    temperature: FloatField,
    pressure: FloatField,
    vapor: FloatField,
    cloud_pressure: FloatField,
    factor: FloatFieldIJ,
) -> None:
    """Compute the deep-plume precipitation column-water-vapor factor.

    Args:
        plume: Plume index.
        error_code: Input per-plume column error codes.
        temperature: Input model-level temperature [K].
        pressure: Input model-level pressure [hPa].
        vapor: Input forced vapor mixing ratio [kg kg-1].
        cloud_pressure: Input forced cloud-level pressure [hPa].
        factor: Output dimensionless pickup factor.
    """
    from __externals__ import GRAV, k_end

    with computation(FORWARD), interval(0, 1):
        fpkup = 0.8 # 90% of precip occurs above 80% of critical w

    with computation(FORWARD), interval(0, 1):
        factor = 0.0
        if plume == constants.DEEP and error_code[0, 0][plume] == 0:
            water = 0.0
            temperature_integral = 0.0
            mass = 0.0
            level = 0
            keep_going = True
            while level <= k_end - 1 and keep_going:
                if pressure.at(K=level) < 200.0:
                    keep_going = False
                else:
                    dp = 100.0 * (cloud_pressure.at(K=level) - cloud_pressure.at(K=level + 1))
                    mass = mass + dp / GRAV
                    water = water + vapor.at(K=level) * dp / GRAV
                    temperature_integral = temperature_integral + temperature.at(K=level) * dp / GRAV
                    level += 1
            temperature_mean = temperature_integral / (1.0e-8 + mass)
            critical_water = max(0.0, 56.2 + 2.1 * (temperature_mean - 268.0))
            factor = (max(0.0, water - fpkup * critical_water) / (1.0e-8 + fpkup * critical_water)) ** 0.23
            factor = max(0.0, min(1.0, factor))


def _cold_pool_memory(
    plume: Int,
    memory: Int,
    cap_maximum: Float,
    error_code: IntFieldIJPlume,
    origin_level: IntFieldIJPlume,
    buoyancy: FloatField,
    inhibition: FloatFieldIJ,
    additive_buoyancy: FloatFieldIJ,
    cap_max: FloatFieldIJ,
    cap_max_increment: FloatFieldIJ,
    work_function_0: FloatFieldIJ,
    work_function_2: FloatFieldIJ,
    work_function_3: FloatFieldIJ,
    multiplier: FloatFieldIJ,
) -> None:
    """Calculate the optional deep-plume cold-pool memory adjustment.

    Args:
        plume: Plume index.
        memory: Convective-memory selector.
        cap_maximum: Plume maximum inhibition parameter [hPa].
        error_code: Input per-plume column error codes.
        origin_level: Input zero-based source levels by plume.
        buoyancy: Input buoyancy-excess profile [J kg-1].
        inhibition: Input convective inhibition diagnostic.
        additive_buoyancy: Input/output source-parcel buoyancy [J kg-1].
        cap_max: Input/output maximum inhibition parameter [hPa].
        cap_max_increment: Input/output inhibition increment [hPa].
        work_function_0: Input/output memory diagnostic.
        work_function_2: Input/output memory diagnostic.
        work_function_3: Input/output buoyancy diagnostic.
        multiplier: Output multiplier for the entrainment profile.
    """
    from __externals__ import CP, XLV

    with computation(FORWARD), interval(0, 1):
        mx_buoy = CP * 5.0 + XLV * 2.0e-3
        entr_threshold = 0.6

    with computation(FORWARD), interval(0, 1):
        multiplier = 1.0
        if memory == 20:
            cap_max = cap_maximum
            cap_max_increment = 0.0
        if error_code[0, 0][plume] == 0 and (memory == 0 or (memory > 0 and memory <= 10) or memory == 20):
            maximum = buoyancy.at(K=0)
            level = 1
            while level <= origin_level[0, 0][plume]:
                maximum = max(maximum, buoyancy.at(K=level))
                level += 1
            additive_buoyancy = min(maximum, mx_buoy)
            if memory == 0:
                work_function_3 = additive_buoyancy
            else:
                ratio = min(maximum, mx_buoy) / mx_buoy
                factor = 0.5 * (1.0 - atan((ratio - entr_threshold) * 5.0) / 1.37)
                factor = max(0.1, min(factor, 0.9))
                if memory <= 10:
                    memory_factor = max(0.0, min(1.0 - atan(((inhibition - 1.0e-7) * 1.0e7) / 1.569), 1.0))
                    additive_buoyancy = additive_buoyancy * memory_factor
                    multiplier = factor
                    work_function_0 = memory_factor
                    work_function_2 = factor
                else:
                    cap_max = cap_maximum + (1.0 - factor) * 200.0
                    work_function_2 = 1.0 - factor
                work_function_3 = additive_buoyancy


def _apply_entrainment_multiplier(plume: Int, memory: Int, error_code: IntFieldIJPlume, multiplier: FloatFieldIJ, entrainment: FloatFieldPlume) -> None:
    """Apply the cold-pool multiplier to the complete entrainment profile.

    Args:
        plume: Plume index.
        memory: Convective-memory selector.
        error_code: Input per-plume column error codes.
        multiplier: Input valid-column memory multiplier.
        entrainment: Input/output entrainment rate by plume [m-1].
    """
    with computation(PARALLEL), interval(...):
        if memory > 0 and memory <= 10:
            entrainment[0, 0, 0][plume] = entrainment[0, 0, 0][plume] * float(memory)
            if error_code[0, 0][plume] == 0:
                entrainment[0, 0, 0][plume] = entrainment[0, 0, 0][plume] * multiplier


@function
def _get_lcl(temperature: Float, pressure: Float, vapor: Float) -> tuple[Float, Float, Float]:
    """Calculate the inexpensive Fortran lifting-condensation-level estimate.

    Args:
        temperature: Source-parcel temperature [K].
        pressure: Source-parcel pressure [Pa].
        vapor: Source-parcel mixing ratio [kg kg-1].

    Returns:
        LCL temperature [K], pressure [Pa], and displacement [m].
    """
    cp = 1004.0
    rgas = 287.0
    rr = vapor + 1.0e-8
    es = pressure * rr / (0.622 + rr)
    esln = log(es)
    dewpoint = (35.86 * esln - 4947.2325) / (esln - 23.6837)
    tlcl = dewpoint - (0.001296 * dewpoint + 0.1963) * (temperature - dewpoint)
    plcl = pressure * (tlcl / temperature) ** (cp / rgas)
    displacement = 127.0 * (temperature - dewpoint)
    if displacement <= 0.0:
        displacement = -999.0
    return tlcl, plcl, displacement


def _lifting_condensation_level(
    plume: Int,
    layer_depth: Float,
    error_code: IntFieldIJPlume,
    origin_level: IntFieldIJPlume,
    pbl_level: IntFieldIJ,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    vapor_cloud: FloatField,
    temperature_cloud: FloatField,
    pressure_cloud: FloatField,
    height_cloud: FloatField,
    temperature_perturbation: FloatField,
    vapor_excess: FloatFieldIJ,
    temperature_excess: FloatFieldIJ,
    lcl_level: IntFieldIJPlume,
) -> None:
    """Find the lifting condensation level from source-parcel properties.

    Args:
        plume: Plume index.
        layer_depth: Source-layer averaging depth [hPa].
        error_code: Input/output per-plume error codes.
        origin_level: Input zero-based source levels by plume.
        pbl_level: Input zero-based boundary-layer level.
        ocean_fraction: Input ocean fraction.
        pressure: Input model-level pressure [hPa].
        vapor_cloud: Input cloud-level vapor mixing ratio [kg kg-1].
        temperature_cloud: Input cloud-level temperature [K].
        pressure_cloud: Input cloud-level pressure [hPa].
        height_cloud: Input cloud-level height [m].
        temperature_perturbation: Input temperature perturbation profile [K].
        vapor_excess: Input source-parcel vapor excess [kg kg-1].
        temperature_excess: Input source-parcel temperature excess [K].
        lcl_level: Output zero-based LCL by plume.
    """
    from __externals__ import BC_METH, k_end

    with computation(FORWARD), interval(0, 1):
        use_lcl = False

    with computation(FORWARD), interval(0, 1):
        origin = origin_level[0, 0][plume]
        lcl_level[0, 0][plume] = origin
        if error_code[0, 0][plume] == 0:
            rlll = get_cloud_bc(vapor_cloud, pressure, temperature_perturbation, origin, ocean_fraction, BC_METH, layer_depth, k_end, vapor_excess, False)
            tlll = get_cloud_bc(temperature_cloud, pressure, temperature_perturbation, origin, ocean_fraction, BC_METH, layer_depth, k_end, temperature_excess, False)
            plll = get_cloud_bc(pressure_cloud, pressure, temperature_perturbation, origin, ocean_fraction, BC_METH, layer_depth, k_end, 0.0, False)
            tlcl, plcl, displacement = _get_lcl(tlll, 100.0 * plll, rlll)
            if displacement >= 0.0:
                zlll = get_cloud_bc(height_cloud, pressure, temperature_perturbation, origin, ocean_fraction, BC_METH, layer_depth, k_end, 0.0, False)
                level = 0
                found = False
                while level <= k_end - 1 and not found:
                    if height_cloud.at(K=level) > zlll + displacement:
                        lcl_level[0, 0][plume] = max(level, origin)
                        found = True
                    level += 1
                lcl_level[0, 0][plume] = min(lcl_level[0, 0][plume], k_end - 5)
        if use_lcl and plume == constants.MID:
            if error_code[0, 0][plume] == 0 and lcl_level[0, 0][plume] > max(0, pbl_level + 1):
                error_code[0, 0][plume] = 21


def _dynamic_temperature_trigger(
    plume: Int,
    error_code: IntFieldIJPlume,
    lcl_level: IntFieldIJPlume,
    cloud_height: FloatField,
    topography: FloatFieldIJ,
    grid_length: FloatFieldIJ,
    omega: FloatField,
    density: FloatField,
    temperature_perturbation: FloatField,
) -> None:
    """Apply the optional Kain-Fritsch dynamic temperature trigger.

    Args:
        plume: Plume index.
        error_code: Input per-plume column error codes.
        lcl_level: Input zero-based LCL by plume.
        cloud_height: Input cloud-level height [m].
        topography: Input terrain elevation [m].
        grid_length: Input horizontal grid length [m].
        omega: Input pressure velocity [Pa s-1].
        density: Input model-level air density [kg m-3].
        temperature_perturbation: Input/output temperature perturbation [K].
    """
    from __externals__ import ADV_TRIGGER, GRAV

    with computation(PARALLEL), interval(...):
        wkf = 0.02

    with computation(PARALLEL), interval(...):
        if ADV_TRIGGER == 1 and plume != constants.SHALLOW and error_code[0, 0][plume] == 0:
            level = lcl_level[0, 0][plume]
            dzlcl = cloud_height.at(K=level) - topography
            ckf = wkf
            if dzlcl <= 2000.0:
                ckf = wkf * (dzlcl / 2000.0)
            lower = max(0, level - 1)
            wkflcl = -(omega.at(K=lower) / density.at(K=lower) + omega.at(K=level) / density.at(K=level) + omega.at(K=level + 1) / density.at(K=level + 1)) / (3.0 * GRAV)
            if grid_length >= 25.0e3:
                wkflcl = wkflcl * (grid_length / 25.0e3) - ckf
            else:
                wkflcl = wkflcl - ckf
            temperature_perturbation = max(-2.0, min(4.64 * wkflcl ** (1.0 / 3.0), 2.0))


def _source_moist_static_energy(
    plume: Int,
    layer_depth: Float,
    error_code: IntFieldIJPlume,
    origin_level: IntFieldIJPlume,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    moist_static_energy: FloatField,
    forced_moist_static_energy: FloatField,
    temperature_perturbation: FloatField,
    vapor_excess: FloatFieldIJ,
    temperature_excess: FloatFieldIJ,
    additive_buoyancy: FloatFieldIJ,
    hkb: FloatFieldIJ,
    hkbo: FloatFieldIJ,
) -> None:
    """Calculate current and forced source-parcel moist static energies.

    Args:
        plume: Plume index.
        layer_depth: Source-layer averaging depth [hPa].
        error_code: Input per-plume column error codes.
        origin_level: Input zero-based source level by plume.
        ocean_fraction: Input ocean fraction.
        pressure: Input model-level pressure [hPa].
        moist_static_energy: Input cloud-level moist static energy [J kg-1].
        forced_moist_static_energy: Input forced cloud-level moist static energy [J kg-1].
        temperature_perturbation: Input temperature perturbation profile [K].
        vapor_excess: Input source-parcel vapor excess [kg kg-1].
        temperature_excess: Input source-parcel temperature excess [K].
        additive_buoyancy: Input cold-pool buoyancy [J kg-1].
        hkb: Output current source-parcel moist static energy [J kg-1].
        hkbo: Output forced source-parcel moist static energy [J kg-1].
    """
    from __externals__ import BC_METH, CP, XLV, k_end

    with computation(FORWARD), interval(0, 1):
        if error_code[0, 0][plume] == 0:
            origin = origin_level[0, 0][plume]
            additive = (XLV * vapor_excess + CP * temperature_excess) + additive_buoyancy
            hkb = get_cloud_bc(moist_static_energy, pressure, temperature_perturbation, origin, ocean_fraction, BC_METH, layer_depth, k_end, additive, True)
            hkbo = get_cloud_bc(forced_moist_static_energy, pressure, temperature_perturbation, origin, ocean_fraction, BC_METH, layer_depth, k_end, additive, True)


class ConvectiveTriggeringAndVerticalBounds(NDSLRuntime):
    """Calculate source levels, triggering, and source-parcel conditions."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        scheme_config: CumulusParameterizationConfig,
    ) -> None:
        """Allocate scratch and construct triggering stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate column scratch.
            config: GF interface and shared-physics settings.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)
        
        self._config = config
        self._scheme_config = scheme_config
        self._locals = TriggeringLocals.make_locals(quantity_factory)
        self._find_source_levels = stencil_factory.from_dims_halo(
            func=_find_source_levels,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._precipitation_cwv_factor = stencil_factory.from_dims_halo(
            func=_precipitation_cwv_factor,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"GRAV": MAPL_GRAV},
        )
        self._cold_pool_memory = stencil_factory.from_dims_halo(
            func=_cold_pool_memory, compute_dims=[I_DIM, J_DIM, K_DIM], externals={"CP": constants.CP, "XLV": constants.XLV}
        )
        self._apply_entrainment_multiplier = stencil_factory.from_dims_halo(func=_apply_entrainment_multiplier, compute_dims=[I_DIM, J_DIM, K_DIM])
        self._lifting_condensation_level = stencil_factory.from_dims_halo(
            func=_lifting_condensation_level, compute_dims=[I_DIM, J_DIM, K_DIM], externals={"BC_METH": config.BC_METH}
        )
        self._dynamic_temperature_trigger = stencil_factory.from_dims_halo(
            func=_dynamic_temperature_trigger,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"ADV_TRIGGER": scheme_config.triggers.ADV_TRIGGER, "GRAV": MAPL_GRAV},
        )
        self._source_moist_static_energy = stencil_factory.from_dims_halo(
            func=_source_moist_static_energy,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"BC_METH": config.BC_METH, "CP": constants.CP, "XLV": constants.XLV},
        )

    def __call__(
        self,
        plume: Int,
        error_code: Local,
        environment_zo_cup: Local,
        plume_surface_topography: Local,
        plume_zkbmax: Local,
        plume_z_detr: Local,
        environment_heo_cup: Local,
        plume_kbmax: Local,
        plume_kdet: Local,
        updraft_origin_level: Local,
        plume_environment_t: Local,
        plume_environment_pressure: Local,
        forcing_vapor: Local,
        environment_po_cup: Local,
        closure_p_cwv_ave: Local,
        plume_environment_buoyancy: Local,
        work_function_inhibition: Local,
        closure_x_add_buoy: Local,
        closure_cap_max: Local,
        closure_cap_max_increment: Local,
        work_function_0: Local,
        work_function_2: Local,
        work_function_3: Local,
        entrainment: Local,
        pbl_level: Local,
        ocean_fraction: Local,
        environment_q_cup: Local,
        environment_t_cup: Local,
        environment_p_cup: Local,
        environment_z_cup: Local,
        plume_environment_temperature_perturbation: Local,
        forcing_vapor_excess: Local,
        forcing_temperature_excess: Local,
        lcl_level: Local,
        grid_length: Local,
        plume_environment_omega: Local,
        plume_environment_density: Local,
        environment_he_cup: Local,
        closure_hkb: Local,
        closure_hkbo: Local,
    ) -> None:
        """Calculate triggering and vertical bounds for one enabled plume.

        Args:
            plume: Plume index in deep, shallow, mid order.
            error_code: Input/output column error codes by plume. Shape: [I, J, PLUME].
            environment_zo_cup: Input forced cloud-level height [m]. Shape: [I, J, K].
            plume_surface_topography: Input surface elevation [m]. Shape: [I, J].
            plume_zkbmax: Input origin-height limit above terrain [m]. Shape: [I, J].
            plume_z_detr: Input detrainment-height threshold [m]. Shape: [I, J].
            environment_heo_cup: Input forced cloud-level moist static energy [J kg-1]. Shape: [I, J, K].
            plume_kbmax: Input/output zero-based maximum source level. Shape: [I, J].
            plume_kdet: Output zero-based detrainment level when a crossing exists. Shape: [I, J].
            updraft_origin_level: Output zero-based source level by plume. Shape: [I, J, PLUME].
            plume_environment_t: Input model-level temperature [K]. Shape: [I, J, K].
            plume_environment_pressure: Input model-level pressure [hPa]. Shape: [I, J, K].
            forcing_vapor: Input forced vapor mixing ratio [kg kg-1]. Shape: [I, J, K].
            environment_po_cup: Input forced cloud-level pressure [hPa]. Shape: [I, J, K].
            closure_p_cwv_ave: Output dimensionless pickup factor. Shape: [I, J].
            plume_environment_buoyancy: Input buoyancy-excess profile [J kg-1]. Shape: [I, J, K].
            work_function_inhibition: Input convective inhibition diagnostic. Shape: [I, J].
            closure_x_add_buoy: Input/output source-parcel buoyancy [J kg-1]. Shape: [I, J].
            closure_cap_max: Input/output maximum inhibition parameter [hPa]. Shape: [I, J].
            closure_cap_max_increment: Input/output inhibition increment [hPa]. Shape: [I, J].
            work_function_0: Input/output memory diagnostic. Shape: [I, J].
            work_function_2: Input/output memory diagnostic. Shape: [I, J].
            work_function_3: Input/output buoyancy diagnostic. Shape: [I, J].
            entrainment: Input/output entrainment rate by plume [m-1]. Shape: [I, J, K, PLUME].
            pbl_level: Input zero-based boundary-layer level. Shape: [I, J].
            ocean_fraction: Input ocean fraction. Shape: [I, J].
            environment_q_cup: Input cloud-level vapor mixing ratio [kg kg-1]. Shape: [I, J, K].
            environment_t_cup: Input cloud-level temperature [K]. Shape: [I, J, K].
            environment_p_cup: Input cloud-level pressure [hPa]. Shape: [I, J, K].
            environment_z_cup: Input cloud-level height [m]. Shape: [I, J, K].
            plume_environment_temperature_perturbation: Input/output temperature perturbation profile [K]. Shape: [I, J, K].
            forcing_vapor_excess: Input source-parcel vapor excess [kg kg-1]. Shape: [I, J].
            forcing_temperature_excess: Input source-parcel temperature excess [K]. Shape: [I, J].
            lcl_level: Output zero-based LCL by plume. Shape: [I, J, PLUME].
            grid_length: Input horizontal grid length [m]. Shape: [I, J].
            plume_environment_omega: Input pressure velocity [Pa s-1]. Shape: [I, J, K].
            plume_environment_density: Input model-level air density [kg m-3]. Shape: [I, J, K].
            environment_he_cup: Input cloud-level moist static energy [J kg-1]. Shape: [I, J, K].
            closure_hkb: Output current source-parcel moist static energy [J kg-1]. Shape: [I, J].
            closure_hkbo: Output forced source-parcel moist static energy [J kg-1]. Shape: [I, J].
        """
        layer_depth = self._config.AVE_LAYER_DP
        if plume == constants.SHALLOW:
            layer_depth = self._config.AVE_LAYER_SH
        elif plume == constants.MID:
            layer_depth = self._config.AVE_LAYER_MD

        # Determine source layer, detrainment level, and maximum-energy origin.
        self._find_source_levels(
            plume,
            error_code,
            environment_zo_cup,
            plume_surface_topography,
            plume_zkbmax,
            plume_z_detr,
            environment_heo_cup,
            plume_kbmax,
            plume_kdet,
            updraft_origin_level,
        )
        # Get precipitation CWV factor.
        self._precipitation_cwv_factor(
            plume,
            error_code,
            plume_environment_t,
            plume_environment_pressure,
            forcing_vapor,
            environment_po_cup,
            closure_p_cwv_ave,
        )
        # Cold pool parameterization & convective memory (deep only).
        if self._scheme_config.triggers.CONVECTION_TRACER == 1 and plume == constants.DEEP:
            self._cold_pool_memory(
                plume,
                self._scheme_config.triggers.USE_MEMORY,
                self._scheme_config.physics.CUM_CAP_MAXS[0],
                error_code,
                updraft_origin_level,
                plume_environment_buoyancy,
                work_function_inhibition,
                closure_x_add_buoy,
                closure_cap_max,
                closure_cap_max_increment,
                work_function_0,
                work_function_2,
                work_function_3,
                self._locals.entrainment_multiplier,
            )
            self._apply_entrainment_multiplier(
                plume,
                self._scheme_config.triggers.USE_MEMORY,
                error_code,
                self._locals.entrainment_multiplier,
                entrainment,
            )
        # Determine lifting condensation level (LCL).
        self._lifting_condensation_level(
            plume,
            layer_depth,
            error_code,
            updraft_origin_level,
            pbl_level,
            ocean_fraction,
            plume_environment_pressure,
            environment_q_cup,
            environment_t_cup,
            environment_p_cup,
            environment_z_cup,
            plume_environment_temperature_perturbation,
            forcing_vapor_excess,
            forcing_temperature_excess,
            lcl_level,
        )
        # Dynamic temperature trigger (Kain-Fritsch 2004).
        self._dynamic_temperature_trigger(
            plume,
            error_code,
            lcl_level,
            environment_z_cup,
            plume_surface_topography,
            grid_length,
            plume_environment_omega,
            plume_environment_density,
            plume_environment_temperature_perturbation,
        )
        # Initial moist static energy of source parcels.
        self._source_moist_static_energy(
            plume,
            layer_depth,
            error_code,
            updraft_origin_level,
            ocean_fraction,
            plume_environment_pressure,
            environment_he_cup,
            environment_heo_cup,
            plume_environment_temperature_perturbation,
            forcing_vapor_excess,
            forcing_temperature_excess,
            closure_x_add_buoy,
            closure_hkb,
            closure_hkbo,
        )
