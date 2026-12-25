import dataclasses

from ndsl import Local, LocalState, NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import BACKWARD, FORWARD, PARALLEL, K, computation, exp, interval, tanh
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntField, IntFieldIJ

from pyMoist.constants import MAPL_GRAV
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.shared import get_cloud_bc, mass_flux_peak, source_moist_static_energy
from pyMoist.convection.gf.cumulus_parameterization.core.updraft_moisture import (
    finalize_updraft_moisture,
    first_guess_velocity,
    initialize_updraft_moisture,
    integrate_updraft_moisture,
    store_first_guess_velocity,
)
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldIJPlume, FloatFieldPlume, IntFieldIJPlume


@dataclasses.dataclass
class UpdraftLocals(LocalState):
    """Scratch fields for updraft profiles and the final plume budgets."""

    alpha: Local = dataclasses.field(metadata={"name": "updraft_alpha", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float})
    beta: Local = dataclasses.field(metadata={"name": "updraft_beta", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float})
    peak: Local = dataclasses.field(metadata={"name": "updraft_peak", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Int})
    maximum: Local = dataclasses.field(metadata={"name": "updraft_maximum", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Float})
    was_valid: Local = dataclasses.field(metadata={"name": "updraft_was_valid", "dims": [I_DIM, J_DIM], "units": "1", "dtype": Int})
    smooth: Local = dataclasses.field(metadata={"name": "updraft_smooth", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    prefix_value: Local = dataclasses.field(metadata={"name": "updraft_prefix_value", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    prefix_index: Local = dataclasses.field(metadata={"name": "updraft_prefix_index", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Int})
    suffix_value: Local = dataclasses.field(metadata={"name": "updraft_suffix_value", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    suffix_index: Local = dataclasses.field(metadata={"name": "updraft_suffix_index", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Int})
    weight: Local = dataclasses.field(metadata={"name": "updraft_weight", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    moisture_source: Local = dataclasses.field(metadata={"name": "updraft_moisture_source", "dims": [I_DIM, J_DIM], "units": "kg kg-1", "dtype": Float})
    subcloud_offset: Local = dataclasses.field(metadata={"name": "updraft_subcloud_offset", "dims": [I_DIM, J_DIM], "units": "kg kg-1", "dtype": Float})
    energy_offset: Local = dataclasses.field(metadata={"name": "updraft_energy_offset", "dims": [I_DIM, J_DIM], "units": "J kg-1", "dtype": Float})
    velocity: Local = dataclasses.field(metadata={"name": "updraft_first_guess_velocity", "dims": [I_DIM, J_DIM, K_DIM], "units": "m s-1", "dtype": Float})


def _updraft_entrainment_and_detrainment(
    plume: Int,
    error_code: IntFieldIJPlume,
    lcl_level: IntFieldIJPlume,
    forced_vapor_cloud: FloatField,
    forced_saturation_vapor_cloud: FloatField,
    forced_pressure_cloud: FloatField,
    entrainment: FloatFieldPlume,
    detrainment: FloatField,
) -> None:
    """Adjust updraft mixing profiles for humidity and height.

    All vertical profiles are bottom-to-top and include the final allocated
    level, as in the Fortran loop over ``kts:kte``.

    Args:
        plume: Plume index in deep, shallow, mid order.
        error_code: Input error code by column and plume.
        lcl_level: Input zero-based LCL index by column and plume.
        forced_vapor_cloud: Input forced cloud-level vapor mixing ratio [kg kg-1].
        forced_saturation_vapor_cloud: Input forced cloud-level saturation mixing ratio [kg kg-1].
        forced_pressure_cloud: Input forced cloud-level pressure [hPa].
        entrainment: Input/output entrainment rate by plume [m-1].
        detrainment: Input/output detrainment rate [m-1]; unchanged in error columns.
    """
    from __externals__ import ENTR_DP, ENTR_MD, ENTR_SH, MIN_ENTR_RATE, SMALLER_QV, ZERO_DIFF_ENTR

    with computation(PARALLEL), interval(...):
        plume_entrainment = 0.0
        if plume == constants.DEEP:
            plume_entrainment = ENTR_DP
        elif plume == constants.SHALLOW:
            plume_entrainment = ENTR_SH
        elif plume == constants.MID:
            plume_entrainment = ENTR_MD
        if error_code[0, 0][plume] == 0:
            relative_humidity = min(forced_vapor_cloud / max(forced_saturation_vapor_cloud, SMALLER_QV), 1.0)
            if ZERO_DIFF_ENTR == 1:
                if K >= lcl_level[0, 0][plume]:
                    entrainment[0, 0, 0][plume] = (
                        entrainment[0, 0, 0][plume]
                        * (1.3 - relative_humidity)
                        * (forced_saturation_vapor_cloud / forced_saturation_vapor_cloud.at(K=lcl_level[0, 0][plume])) ** 3
                    )
                else:
                    entrainment[0, 0, 0][plume] = entrainment[0, 0, 0][plume] * (1.3 - relative_humidity)
                detrainment = 0.75e-4 * (1.6 - relative_humidity)
            else:
                humidity_factor = max(0.5, min(1.3, 1.3 - 0.7 * relative_humidity))
                if K >= lcl_level[0, 0][plume]:
                    height_factor = (forced_saturation_vapor_cloud / forced_saturation_vapor_cloud.at(K=lcl_level[0, 0][plume])) ** 2.0
                    height_factor = max(0.5, min(1.6, height_factor))
                    entrainment[0, 0, 0][plume] = entrainment[0, 0, 0][plume] * humidity_factor * height_factor
                else:
                    entrainment[0, 0, 0][plume] = entrainment[0, 0, 0][plume] * humidity_factor
                entrainment[0, 0, 0][plume] = max(entrainment[0, 0, 0][plume], MIN_ENTR_RATE)
                pressure_weight = 0.5 * (1.0 - tanh((forced_pressure_cloud - 375.0) / 125.0))
                pressure_scale = 1.1 + (2.2 - 1.1) * pressure_weight
                detrainment = min(plume_entrainment * (2.5 - relative_humidity) * pressure_scale, 1.0e-2)


def _cloud_limits(
    plume: Int,
    error_code: IntFieldIJPlume,
    origin_level: IntFieldIJPlume,
    lcl_level: IntFieldIJPlume,
    max_origin_level: IntFieldIJ,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    start_level: IntFieldIJ,
    cap_max: FloatFieldIJ,
    cap_increment: FloatFieldIJ,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    cloud_pressure: FloatField,
    cloud_height: FloatField,
    forced_energy: FloatField,
    forced_energy_cloud: FloatField,
    forced_saturation_energy_cloud: FloatField,
    forced_vapor: FloatField,
    saturation_vapor: FloatField,
    temperature_perturbation: FloatField,
    entrainment: FloatFieldPlume,
    vapor_excess: FloatFieldIJ,
    temperature_excess: FloatFieldIJ,
    additive_buoyancy: FloatFieldIJ,
    forced_source_energy: FloatFieldIJ,
    negative_buoyancy_depth: FloatFieldIJ,
    base_relative_humidity: FloatFieldIJ,
) -> None:
    """Find cloud base and the first neutral-buoyancy top.

    The source is retried at successive levels if the negative-buoyancy layer
    exceeds the permitted pressure depth. Indices are zero-based; the final
    allocated level lies above Fortran ``ktf``.

    Args:
        plume: Plume index.
        error_code: Input/output column error codes by plume.
        origin_level: Input/output zero-based source level by plume.
        lcl_level: Input zero-based LCL by plume.
        max_origin_level: Input zero-based maximum source level.
        cloud_base: Output zero-based convective cloud base by plume.
        cloud_top: Output zero-based first neutral-buoyancy top by plume.
        start_level: Output initial zero-based LCL.
        cap_max: Input maximum negative-buoyancy pressure depth [hPa].
        cap_increment: Input humidity-dependent cap adjustment [hPa].
        ocean_fraction: Input ocean fraction.
        pressure: Input model-level pressure [hPa].
        cloud_pressure: Input forced cloud-level pressure [hPa].
        cloud_height: Input forced cloud-level height [m].
        forced_energy: Input forced model-level moist static energy [J kg-1].
        forced_energy_cloud: Input forced cloud-level moist static energy [J kg-1].
        forced_saturation_energy_cloud: Input forced cloud-level saturation energy [J kg-1].
        forced_vapor: Input forced model-level vapor [kg kg-1].
        saturation_vapor: Input forced model-level saturation mixing ratio [kg kg-1].
        temperature_perturbation: Input temperature perturbation [K].
        entrainment: Input entrainment profile by plume [m-1].
        vapor_excess: Input source-parcel vapor excess [kg kg-1].
        temperature_excess: Input source-parcel temperature excess [K].
        additive_buoyancy: Input cold-pool buoyancy [J kg-1].
        forced_source_energy: Input/output forced source energy [J kg-1].
        negative_buoyancy_depth: Output negative-buoyancy layer depth [hPa].
        base_relative_humidity: Output height-weighted humidity for the moisture trigger.
    """
    from __externals__ import AVE_LAYER_DP, AVE_LAYER_MD, AVE_LAYER_SH, BC_METH, CP, MOIST_TRIGGER, OVERSHOOT, XLV, k_end

    with computation(FORWARD), interval(0, 1):
        layer_depth = AVE_LAYER_DP
        if plume == constants.SHALLOW:
            layer_depth = AVE_LAYER_SH
        elif plume == constants.MID:
            layer_depth = AVE_LAYER_MD
        start_level = lcl_level[0, 0][plume]
        cloud_base[0, 0][plume] = max_origin_level + 3
        cloud_top[0, 0][plume] = k_end - 2
        negative_buoyancy_depth = 0.0
        base_relative_humidity = 0.0
        if error_code[0, 0][plume] == 0:
            search_start = start_level
            additive = (XLV * vapor_excess + CP * temperature_excess) + additive_buoyancy
            searching_source = True
            while searching_source and error_code[0, 0][plume] == 0:
                base = search_start
                parcel_energy = forced_source_energy
                searching_base = True
                while searching_base:
                    if parcel_energy < forced_saturation_energy_cloud.at(K=base):
                        base = base + 1
                        if base > max_origin_level + 2:
                            error_code[0, 0][plume] = 3
                            searching_base = False
                        else:
                            dz = cloud_height.at(K=base) - cloud_height.at(K=base - 1)
                            mixing = entrainment.at(K=base - 1, ddim=[plume]) * dz
                            parcel_energy = ((1.0 - 0.5 * mixing) * parcel_energy + mixing * forced_energy.at(K=base - 1)) / (1.0 + 0.5 * mixing)
                            if base == search_start + 1:
                                parcel_energy = parcel_energy + additive
                    else:
                        searching_base = False
                cloud_base[0, 0][plume] = base
                if error_code[0, 0][plume] == 0:
                    negative_buoyancy_depth = -(cloud_pressure.at(K=base) - cloud_pressure.at(K=search_start))
                    permitted_depth = cap_max
                    if MOIST_TRIGGER == 1:
                        total_height = 0.0
                        weighted_humidity = 0.0
                        level = origin_level[0, 0][plume]
                        while level <= base:
                            dz = cloud_height.at(K=level) - cloud_height.at(K=max(level - 1, 0))
                            weighted_humidity = weighted_humidity + dz * (forced_vapor.at(K=level) / saturation_vapor.at(K=level))
                            total_height = total_height + dz
                            level = level + 1
                        base_relative_humidity = weighted_humidity / (total_height + 1.0e-16)
                        critical_humidity = 0.7 * ocean_fraction + 0.7 * (1.0 - ocean_fraction)
                        humidity_difference = base_relative_humidity - critical_humidity
                        adjustment = (2.0 / 0.78) * exp(-(humidity_difference**2)) * humidity_difference
                        adjustment = max(-1.0, min(1.0, adjustment))
                        permitted_depth = min(max(cap_max + adjustment * cap_increment, 10.0), 150.0)
                    if permitted_depth > negative_buoyancy_depth:
                        searching_source = False
                    else:
                        origin_level[0, 0][plume] = origin_level[0, 0][plume] + 1
                        forced_source_energy = get_cloud_bc(
                            forced_energy_cloud,
                            pressure,
                            temperature_perturbation,
                            origin_level[0, 0][plume],
                            ocean_fraction,
                            BC_METH,
                            layer_depth,
                            k_end,
                            additive,
                            True,
                        )
                        search_start = search_start + 1
            if error_code[0, 0][plume] == 0:
                top = k_end - 2
                level = cloud_base[0, 0][plume] + 1
                searching_top = True
                while level <= k_end - 2 and searching_top:
                    dz = cloud_height.at(K=level) - cloud_height.at(K=level - 1)
                    mixing = entrainment.at(K=level - 1, ddim=[plume]) * dz
                    denominator = 1.0 + 0.5 * mixing
                    if denominator != 0.0:
                        parcel_energy = ((1.0 - 0.5 * mixing) * parcel_energy + mixing * forced_energy.at(K=level - 1)) / denominator
                    if parcel_energy < forced_saturation_energy_cloud.at(K=level):
                        top = level - 1
                        searching_top = False
                    level = level + 1
                if top <= cloud_base[0, 0][plume] + 1:
                    error_code[0, 0][plume] = 41
                if OVERSHOOT > 1.0e-6 and error_code[0, 0][plume] == 0:
                    overshoot_height = (1.0 + OVERSHOOT) * cloud_height.at(K=top)
                    level = top
                    searching_top = True
                    while level <= k_end - 3 and searching_top:
                        if overshoot_height < cloud_height.at(K=level):
                            top = min(level - 1, k_end - 3)
                            searching_top = False
                        level = level + 1
                cloud_top[0, 0][plume] = top


def _downdraft_profile(
    plume: Int,
    error_code: IntFieldIJPlume,
    scale_dependence: FloatFieldIJPlume,
    downdraft_rate: FloatField,
    downdraft_detrainment: FloatField,
    downdraft_scale: FloatFieldIJ,
) -> None:
    """Initialize downdraft mixing and its scale-dependent multiplier.

    Args:
        plume: Plume index.
        error_code: Input error code by plume.
        scale_dependence: Input scale factor by plume.
        downdraft_rate: Input/output downdraft entrainment [m-1].
        downdraft_detrainment: Input/output downdraft detrainment [m-1].
        downdraft_scale: Output downdraft scale factor.
    """
    from __externals__ import DOWNDRAFT, ENTR_DP, ENTR_MD, ENTR_SH, ZERO_DIFF_ENTR

    with computation(PARALLEL), interval(...):
        plume_entrainment = 0.0
        if plume == constants.DEEP:
            plume_entrainment = ENTR_DP
        elif plume == constants.SHALLOW:
            plume_entrainment = ENTR_SH
        elif plume == constants.MID:
            plume_entrainment = ENTR_MD
        if ZERO_DIFF_ENTR == 1:
            downdraft_rate = plume_entrainment
            downdraft_detrainment = plume_entrainment
        elif error_code[0, 0][plume] == 0:
            downdraft_rate = plume_entrainment * max(0.5, scale_dependence[0, 0][plume])
            downdraft_detrainment = downdraft_rate

    with computation(FORWARD), interval(0, 1):
        if DOWNDRAFT:
            if ZERO_DIFF_ENTR == 1:
                downdraft_scale = 1.0
            else:
                downdraft_scale = scale_dependence[0, 0][plume]
        else:
            downdraft_scale = 0.0


def _stable_layer(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    stable_level_limit: IntFieldIJPlume,
    saturated_energy: FloatField,
    stable_level: IntFieldIJPlume,
) -> None:
    """Locate the minimum saturated energy between cloud base and the limit.

    Args:
        plume: Plume index.
        error_code: Input per-plume column error codes.
        cloud_base: Input zero-based convective cloud base.
        stable_level_limit: Input zero-based upper search limit.
        saturated_energy: Input forced cloud-level saturation energy [J kg-1].
        stable_level: Output zero-based minimum-energy level by plume.
    """
    with computation(FORWARD), interval(0, 1):
        base = cloud_base[0, 0][plume]
        stable_level[0, 0][plume] = base
        if error_code[0, 0][plume] == 0:
            minimum = saturated_energy.at(K=base)
            level = base + 1
            limit = max(base + 1, stable_level_limit[0, 0][plume])
            while level <= limit:
                if saturated_energy.at(K=level) < minimum:
                    minimum = saturated_energy.at(K=level)
                    stable_level[0, 0][plume] = level
                level = level + 1


def _rates_up_profile(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    forced_source_energy: FloatFieldIJ,
    cloud_height: FloatField,
    forced_energy: FloatField,
    entrainment: FloatFieldPlume,
    energy_profile: FloatField,
) -> None:
    """Calculate the profile recomputed by ``rates_up_pdf``.

    Args:
        plume: Plume index.
        error_code: Input per-plume column error codes.
        cloud_base: Input zero-based convective cloud base.
        forced_source_energy: Input updated forced source energy [J kg-1].
        cloud_height: Input forced cloud-level height [m].
        forced_energy: Input forced model-level energy [J kg-1].
        entrainment: Input entrainment profile by plume [m-1].
        energy_profile: Output cloud energy work profile [J kg-1].
    """
    from __externals__ import k_end

    with computation(FORWARD), interval(0, 1):
        energy_profile = 0.0
        if plume != constants.SHALLOW and error_code[0, 0][plume] == 0:
            energy_profile = forced_source_energy

    with computation(FORWARD), interval(1, None):
        energy_profile = 0.0
        if plume != constants.SHALLOW and error_code[0, 0][plume] == 0:
            if K <= cloud_base[0, 0][plume]:
                energy_profile = forced_source_energy
            elif K <= k_end - 3:
                dz = cloud_height - cloud_height[0, 0, -1]
                mixing = entrainment[0, 0, -1][plume] * dz
                energy_profile = ((1.0 - 0.5 * mixing) * energy_profile[0, 0, -1] + mixing * forced_energy[0, 0, -1]) / (1.0 + 0.5 * mixing)


def _rates_up_top(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    cloud_height: FloatField,
    saturated_energy: FloatField,
    energy_profile: FloatField,
) -> None:
    """Update non-shallow cloud tops using the ``rates_up_pdf`` profile.

    Args:
        plume: Plume index.
        error_code: Input/output per-plume column error codes.
        cloud_base: Input zero-based cloud base.
        cloud_top: Input/output zero-based cloud top by plume.
        cloud_height: Input forced cloud-level height [m].
        saturated_energy: Input forced cloud-level saturation energy [J kg-1].
        energy_profile: Input recomputed cloud energy profile [J kg-1].
    """
    from __externals__ import OVERSHOOT, k_end

    with computation(FORWARD), interval(0, 1):
        if plume != constants.SHALLOW:
            top = k_end - 3
            if error_code[0, 0][plume] == 0:
                level = cloud_base[0, 0][plume] + 1
                searching = True
                while level <= k_end - 3 and searching:
                    if energy_profile.at(K=level) < saturated_energy.at(K=level):
                        top = level - 1
                        searching = False
                    level = level + 1
                if top <= cloud_base[0, 0][plume] + 1:
                    error_code[0, 0][plume] = 41
                if OVERSHOOT > 0.0 and error_code[0, 0][plume] == 0:
                    overshoot_height = (1.0 + OVERSHOOT) * cloud_height.at(K=top)
                    level = top
                    searching = True
                    while level <= k_end - 3 and searching:
                        if overshoot_height < cloud_height.at(K=level):
                            top = min(level - 1, k_end - 3)
                            searching = False
                        level = level + 1
            cloud_top[0, 0][plume] = top


def _physical_bounds(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    cloud_height: FloatField,
    min_top_height: FloatFieldIJ,
    max_top_height: FloatFieldIJ,
    min_depth: FloatFieldIJ,
) -> None:
    """Apply the plume-specific cloud-top and cloud-depth checks.

    Args:
        plume: Plume index.
        error_code: Input/output error code by plume.
        cloud_base: Input zero-based convective cloud base.
        cloud_top: Input/output zero-based cloud top by plume.
        cloud_height: Input forced cloud-level height [m].
        min_top_height: Input minimum cloud-top height [m].
        max_top_height: Input maximum cloud-top height [m].
        min_depth: Input minimum cloud depth [m].
    """
    with computation(FORWARD), interval(0, 1):
        if error_code[0, 0][plume] == 0:
            top = cloud_top[0, 0][plume]
            base = cloud_base[0, 0][plume]
            if plume == constants.DEEP:
                if cloud_height.at(K=top) < min_top_height:
                    error_code[0, 0][plume] = 12
                if cloud_height.at(K=top) - cloud_height.at(K=base) < min_depth:
                    error_code[0, 0][plume] = 15
            elif plume == constants.MID:
                while cloud_height.at(K=top) > max_top_height and top > base + 1:
                    top = top - 1
                cloud_top[0, 0][plume] = top
                if cloud_height.at(K=top) < min_top_height:
                    error_code[0, 0][plume] = 22
                if cloud_height.at(K=top) - cloud_height.at(K=base) < min_depth:
                    error_code[0, 0][plume] = 25
            else:
                if cloud_height.at(K=top) > max_top_height:
                    error_code[0, 0][plume] = 31
                if cloud_height.at(K=top) - cloud_height.at(K=base) < min_depth:
                    error_code[0, 0][plume] = 35


def _mass_flux_parameters(
    plume: Int,
    error_code: IntFieldIJPlume,
    origin_level: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    pbl_level: IntFieldIJ,
    ocean_fraction: FloatFieldIJ,
    surface_pressure: FloatFieldIJ,
    cloud_pressure: FloatField,
    random: FloatFieldIJ,
    alpha: FloatFieldIJ,
    beta: FloatFieldIJ,
    was_valid: IntFieldIJ,
) -> None:
    """Find the beta-PDF parameters and preserve the incoming error mask.

    Args:
        plume: Plume index.
        error_code: Input error code by plume.
        origin_level: Input zero-based source level by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_top: Input zero-based cloud top by plume.
        pbl_level: Input zero-based boundary-layer top.
        ocean_fraction: Input ocean fraction.
        surface_pressure: Input surface pressure [hPa].
        cloud_pressure: Input forced cloud-level pressure [hPa].
        random: Input PDF height perturbation.
        alpha: Output first beta-PDF parameter.
        beta: Output second beta-PDF parameter.
        was_valid: Output incoming valid-column mask.
    """
    from __externals__ import (
        BETA_SH,
        CUM_HEI_UPDF_LAND_DP,
        CUM_HEI_UPDF_LAND_MD,
        CUM_HEI_UPDF_LAND_SH,
        CUM_HEI_UPDF_OCEAN_DP,
        CUM_HEI_UPDF_OCEAN_MD,
        CUM_HEI_UPDF_OCEAN_SH,
    )

    with computation(FORWARD), interval(0, 1):
        height_land = 0.0
        height_ocean = 0.0
        if plume == constants.DEEP:
            height_land = CUM_HEI_UPDF_LAND_DP
            height_ocean = CUM_HEI_UPDF_OCEAN_DP
        elif plume == constants.SHALLOW:
            height_land = CUM_HEI_UPDF_LAND_SH
            height_ocean = CUM_HEI_UPDF_OCEAN_SH
        elif plume == constants.MID:
            height_land = CUM_HEI_UPDF_LAND_MD
            height_ocean = CUM_HEI_UPDF_OCEAN_MD
        was_valid = 0
        alpha = 1.0
        beta = 1.0
        if error_code[0, 0][plume] == 0:
            was_valid = 1
            top = cloud_top[0, 0][plume]
            height = (1.0 - ocean_fraction) * height_land + ocean_fraction * height_ocean
            if plume == constants.SHALLOW:
                pbl = pbl_level
                if pbl < 0 or pbl >= top:
                    pbl = 1
                level = max(cloud_base[0, 0][plume], pbl)
                target = cloud_pressure.at(K=level) - height * (cloud_pressure.at(K=level) - cloud_pressure.at(K=top))
                last = top + 1
                beta = BETA_SH
            else:
                height = height + random
                target = (surface_pressure - 100.0) * (1.0 - 0.5 * height) + 0.6 * cloud_pressure.at(K=top) * 0.5 * height
                last = top
                beta = max(1.1, 2.1 - 0.5 * height)
            level = 1
            closest = 0
            distance = abs(cloud_pressure.at(K=0) - target)
            while level <= last:
                current = abs(cloud_pressure.at(K=level) - target)
                if current < distance:
                    distance = current
                    closest = level
                level = level + 1
            if plume == constants.SHALLOW:
                closest = max(min(closest, top - 1), 1)
                ratio = min(float(closest + 1) / float(top + 2), 0.99)
                alpha = 1.0 + ratio * (beta - 1.0) / (1.0 - ratio)
            else:
                closest = min(max(origin_level[0, 0][plume], closest), top)
                ratio = float(closest + 1) / float(top + 2)
                alpha = 1.0 + (beta - 1.0) * ratio / (1.0 - ratio)


def _mass_flux_initial(
    plume: Int,
    error_code: IntFieldIJPlume,
    lcl: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    alpha: FloatFieldIJ,
    beta: FloatFieldIJ,
    mass_flux: FloatField,
) -> None:
    """Construct the unnormalized updraft PDF and extend it below the LCL.

    Args:
        plume: Plume index.
        error_code: Input column error codes by plume.
        lcl: Input zero-based lifting-condensation level by plume.
        cloud_top: Input zero-based cloud top by plume.
        alpha: Input first beta-PDF parameter.
        beta: Input second beta-PDF parameter.
        mass_flux: Output unnormalized mass-flux profile.
    """
    with computation(PARALLEL), interval(...):
        mass_flux = 0.0
        if error_code[0, 0][plume] == 0:
            if (plume == constants.SHALLOW and K >= 1 or plume != constants.SHALLOW and K >= lcl[0, 0][plume] - 1) and K <= cloud_top[0, 0][plume]:
                ratio = float(K + 1) / float(cloud_top[0, 0][plume] + 2)
                mass_flux = ratio ** (alpha - 1.0) * (1.0 - ratio) ** (beta - 1.0)

    with computation(BACKWARD), interval(1, -1):
        if plume != constants.SHALLOW and error_code[0, 0][plume] == 0 and K <= lcl[0, 0][plume]:
            mass_flux = 0.5 * mass_flux[0, 0, 1]

    with computation(FORWARD), interval(0, 1):
        mass_flux = 0.0


def _shallow_subcloud_profile(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_pressure: FloatField,
    mass_flux: FloatField,
) -> None:
    """Apply the optional pressure-linear shallow subcloud profile.

    Args:
        plume: Plume index.
        error_code: Input column error codes by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_pressure: Input cloud-level pressure [hPa].
        mass_flux: Input/output unnormalized mass-flux profile.
    """
    from __externals__ import USE_LINEAR_SUBCL_MF

    with computation(FORWARD), interval(0, 1):
        base_flux: FloatFieldIJ = 0.0
        if plume == constants.SHALLOW and USE_LINEAR_SUBCL_MF == 1 and error_code[0, 0][plume] == 0:
            base_flux = mass_flux.at(K=cloud_base[0, 0][plume])

    with computation(PARALLEL), interval(1, None):
        if plume == constants.SHALLOW and USE_LINEAR_SUBCL_MF == 1 and error_code[0, 0][plume] == 0 and K < cloud_base[0, 0][plume]:
            base = cloud_base[0, 0][plume]
            slope = base_flux / (cloud_pressure.at(K=base) - cloud_pressure.at(K=0))
            mass_flux = base_flux - slope * (cloud_pressure.at(K=base) - cloud_pressure)


def _smooth_mass_flux_bottom(
    plume: Int,
    error_code: IntFieldIJPlume,
    peak: IntFieldIJ,
    mass_flux: FloatField,
    smooth: FloatField,
) -> None:
    """Smooth the rising portion of the deep and midlevel PDF.

    Args:
        plume: Plume index.
        error_code: Input column error codes by plume.
        peak: Input zero-based first maximum index.
        mass_flux: Input/output unnormalized mass-flux profile.
        smooth: Output temporary smoothing profile.
    """
    with computation(PARALLEL), interval(...):
        smooth = 0.0
    with computation(PARALLEL), interval(1, None):
        if plume != constants.SHALLOW and error_code[0, 0][plume] == 0:
            if K == 1:
                smooth = 0.25 * mass_flux
            elif K <= peak:
                smooth = 0.5 * (mass_flux[0, 0, -1] + mass_flux)
    with computation(PARALLEL), interval(1, None):
        if plume != constants.SHALLOW and error_code[0, 0][plume] == 0 and K <= peak:
            mass_flux = 0.5 * (smooth + mass_flux)


def _smooth_mass_flux_top_work(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    peak: IntFieldIJ,
    mass_flux: FloatField,
    smooth: FloatField,
    prefix_value: FloatField,
    prefix_index: IntField,
) -> None:
    """Prepare descending smoothing and first-maximum prefix scans.

    Args:
        plume: Plume index.
        error_code: Input column error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        peak: Input zero-based first maximum before top smoothing.
        mass_flux: Input unnormalized mass-flux profile.
        smooth: Output backward-smoothed profile.
        prefix_value: Output prefix maximum values.
        prefix_index: Output zero-based first prefix maximum indices.
    """
    with computation(FORWARD), interval(0, 1):
        prefix_value = mass_flux
        prefix_index = 0
    with computation(FORWARD), interval(1, None):
        prefix_value = prefix_value[0, 0, -1]
        prefix_index = prefix_index[0, 0, -1]
        if mass_flux > prefix_value:
            prefix_value = mass_flux
            prefix_index = K

    with computation(BACKWARD), interval(-1, None):
        smooth = 0.0
    with computation(BACKWARD), interval(0, -1):
        smooth = 0.0
        if plume != constants.SHALLOW and error_code[0, 0][plume] == 0:
            top = cloud_top[0, 0][plume]
            lower = max(top - min(peak + 1, 5), 0)
            if K == top:
                smooth = 0.1 * mass_flux
            elif K < top and K >= lower:
                smooth = 0.5 * (smooth[0, 0, 1] + mass_flux)


def _smooth_mass_flux_top(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    peak: IntFieldIJ,
    smooth: FloatField,
    prefix_value: FloatField,
    prefix_index: IntField,
    suffix_value: FloatField,
    suffix_index: IntField,
    weight: FloatField,
    mass_flux: FloatField,
) -> None:
    """Blend top smoothing while tracking the changing first maximum.

    Args:
        plume: Plume index.
        error_code: Input column error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        peak: Input zero-based first maximum before top smoothing.
        smooth: Input backward-smoothed profile.
        prefix_value: Input original prefix maximum values.
        prefix_index: Input original zero-based first prefix maximum indices.
        suffix_value: Output updated suffix maximum values.
        suffix_index: Output updated zero-based first suffix maximum indices.
        weight: Output accumulated smoothing weights.
        mass_flux: Input/output unnormalized mass-flux profile.
    """
    with computation(BACKWARD), interval(-1, None):
        suffix_value = mass_flux
        suffix_index = K
        weight = 0.0
    with computation(BACKWARD), interval(0, -1):
        weight = 0.0
        if plume != constants.SHALLOW and error_code[0, 0][plume] == 0:
            top = cloud_top[0, 0][plume]
            lower = max(top - min(peak + 1, 5), 0)
            if K <= top and K >= lower:
                current_peak = prefix_index
                if suffix_value[0, 0, 1] > prefix_value:
                    current_peak = suffix_index[0, 0, 1]
                weight = 1.0 / float(min(current_peak + 1, 5) + 1)
                if K < top:
                    weight = weight + weight[0, 0, 1]
                mass_flux = smooth * (1.0 - weight) + mass_flux * weight
        suffix_value = suffix_value[0, 0, 1]
        suffix_index = suffix_index[0, 0, 1]
        if mass_flux >= suffix_value:
            suffix_value = mass_flux
            suffix_index = K

    with computation(FORWARD), interval(0, 1):
        if plume != constants.SHALLOW and error_code[0, 0][plume] == 0:
            mass_flux = 0.0


def _normalize_mass_flux(
    plume: Int,
    cloud_top: IntFieldIJPlume,
    was_valid: IntFieldIJ,
    maximum: FloatFieldIJ,
    error_code: IntFieldIJPlume,
    mass_flux: FloatField,
    current_flux: FloatField,
    modified_flux: FloatField,
) -> None:
    """Normalize the profile and propagate the Fortran PDF error.

    Args:
        plume: Plume index.
        cloud_top: Input zero-based cloud top by plume.
        was_valid: Input incoming valid-column mask.
        maximum: Input maximum mass flux.
        error_code: Input/output column error codes by plume.
        mass_flux: Input/output normalized mass flux.
        current_flux: Input/output current updraft mass flux.
        modified_flux: Input/output modified updraft mass flux.
    """
    with computation(PARALLEL), interval(...):
        if was_valid == 1:
            if maximum <= 0.0:
                mass_flux = 0.0
            elif K <= cloud_top[0, 0][plume] + 1:
                mass_flux = mass_flux / (1.0e-9 + maximum)
            current_flux = mass_flux
            modified_flux = mass_flux
    with computation(FORWARD), interval(0, 1):
        if was_valid == 1 and maximum <= 0.0:
            error_code[0, 0][plume] = 51


def _lateral_mass_flux(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    peak: IntFieldIJ,
    momentum_factor: FloatFieldIJ,
    height: FloatField,
    mass_flux: FloatField,
    entrainment: FloatFieldPlume,
    detrainment: FloatField,
    forced_entrainment: FloatField,
    forced_detrainment: FloatField,
    mass_entrainment: FloatField,
    mass_detrainment: FloatField,
    momentum_entrainment: FloatField,
    momentum_detrainment: FloatField,
) -> None:
    """Reconcile lateral mixing with the normalized updraft mass flux.

    Args:
        plume: Plume index.
        error_code: Input error code by plume.
        cloud_top: Input zero-based cloud top by plume.
        peak: Input zero-based first maximum of mass flux.
        momentum_factor: Input momentum mixing coefficient.
        height: Input cloud-level height [m].
        mass_flux: Input normalized updraft mass flux.
        entrainment: Input/output entrainment rate by plume [m-1].
        detrainment: Input/output detrainment rate [m-1].
        forced_entrainment: Output forced lateral entrainment.
        forced_detrainment: Output forced lateral detrainment.
        mass_entrainment: Input/output lateral entrainment; unchanged in error columns.
        mass_detrainment: Input/output lateral detrainment; unchanged in error columns.
        momentum_entrainment: Output momentum entrainment.
        momentum_detrainment: Output momentum detrainment.
    """
    with computation(PARALLEL), interval(...):
        forced_entrainment = 0.0
        forced_detrainment = 0.0
        momentum_entrainment = 0.0
        momentum_detrainment = 0.0
        if error_code[0, 0][plume] == 0:
            if (plume == constants.DEEP and K <= peak + 1) or (plume != constants.DEEP and K <= peak - 2):
                detrainment = 0.0
            if K > cloud_top[0, 0][plume]:
                detrainment = 0.0
                entrainment[0, 0, 0][plume] = 0.0

    with computation(PARALLEL), interval(0, -1):
        if error_code[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            dz_flux = (height[0, 0, 1] - height) * mass_flux
            if K < peak:
                det = detrainment * dz_flux
                ent = max(mass_flux[0, 0, 1] - mass_flux + det, 0.0)
                det = mass_flux - mass_flux[0, 0, 1] + ent
            else:
                ent = entrainment[0, 0, 0][plume] * dz_flux
                det = max(mass_flux - mass_flux[0, 0, 1] + ent, 0.0)
                ent = mass_flux[0, 0, 1] - mass_flux + det
            forced_entrainment = ent
            forced_detrainment = det
            if dz_flux > 0.0:
                detrainment = det / dz_flux
                entrainment[0, 0, 0][plume] = ent / dz_flux

    with computation(PARALLEL), interval(...):
        if error_code[0, 0][plume] == 0:
            mass_entrainment = forced_entrainment
            mass_detrainment = forced_detrainment
    with computation(PARALLEL), interval(0, -1):
        if error_code[0, 0][plume] == 0:
            momentum_entrainment = forced_entrainment + momentum_factor * forced_detrainment
            momentum_detrainment = forced_detrainment + momentum_factor * forced_detrainment


def _first_guess_thermodynamics(
    plume: Int,
    error_code: IntFieldIJPlume,
    origin_level: IntFieldIJPlume,
    start_level: IntFieldIJ,
    cloud_top: IntFieldIJPlume,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    cloud_u: FloatField,
    cloud_v: FloatField,
    source_energy: FloatFieldIJ,
    forced_source_energy: FloatFieldIJ,
    forced_energy: FloatField,
    saturated_energy_cloud: FloatField,
    mass_flux: FloatField,
    current_flux: FloatField,
    forced_entrainment: FloatField,
    forced_detrainment: FloatField,
    energy: FloatField,
    forced_cloud_energy: FloatField,
    updraft_u: FloatField,
    updraft_v: FloatField,
) -> None:
    """Initialize updraft momentum and propagate forced moist static energy.

    Args:
        plume: Plume index.
        error_code: Input error code by plume.
        origin_level: Input zero-based source level by plume.
        start_level: Input zero-based original LCL.
        cloud_top: Input zero-based cloud top by plume.
        ocean_fraction: Input ocean fraction.
        pressure: Input model-level pressure [hPa].
        cloud_u: Input cloud-level zonal wind [m s-1].
        cloud_v: Input cloud-level meridional wind [m s-1].
        source_energy: Input current source energy [J kg-1].
        forced_source_energy: Input forced source energy [J kg-1].
        forced_energy: Input forced environmental energy [J kg-1].
        saturated_energy_cloud: Input forced cloud-level saturated energy [J kg-1].
        mass_flux: Input forced updraft mass flux.
        current_flux: Input current updraft mass flux.
        forced_entrainment: Input forced mass entrainment.
        forced_detrainment: Input forced mass detrainment.
        energy: Output initial updraft energy [J kg-1].
        forced_cloud_energy: Output forced updraft energy [J kg-1].
        updraft_u: Output initial updraft zonal wind [m s-1].
        updraft_v: Output initial updraft meridional wind [m s-1].
    """
    from __externals__ import AVE_LAYER_DP, AVE_LAYER_MD, AVE_LAYER_SH, BC_METH, k_end

    with computation(FORWARD), interval(0, 1):
        layer_depth = AVE_LAYER_DP
        if plume == constants.SHALLOW:
            layer_depth = AVE_LAYER_SH
        elif plume == constants.MID:
            layer_depth = AVE_LAYER_MD
        energy = 0.0
        forced_cloud_energy = 0.0
        updraft_u = 0.0
        updraft_v = 0.0
        if error_code[0, 0][plume] == 0:
            source = origin_level[0, 0][plume]
            energy = source_energy
            forced_cloud_energy = forced_source_energy
            updraft_u = get_cloud_bc(cloud_u, pressure, forced_energy, source, ocean_fraction, BC_METH, layer_depth, k_end, 0.0, False)
            updraft_v = get_cloud_bc(cloud_v, pressure, forced_energy, source, ocean_fraction, BC_METH, layer_depth, k_end, 0.0, False)

    with computation(FORWARD), interval(1, None):
        layer_depth = AVE_LAYER_DP
        if plume == constants.SHALLOW:
            layer_depth = AVE_LAYER_SH
        elif plume == constants.MID:
            layer_depth = AVE_LAYER_MD
        energy = 0.0
        forced_cloud_energy = 0.0
        updraft_u = 0.0
        updraft_v = 0.0
        if error_code[0, 0][plume] == 0:
            if K <= start_level:
                source = origin_level[0, 0][plume]
                energy = source_energy
                forced_cloud_energy = forced_source_energy
                updraft_u = get_cloud_bc(cloud_u, pressure, forced_energy, source, ocean_fraction, BC_METH, layer_depth, k_end, 0.0, False)
                updraft_v = get_cloud_bc(cloud_v, pressure, forced_energy, source, ocean_fraction, BC_METH, layer_depth, k_end, 0.0, False)
            elif K <= cloud_top[0, 0][plume] + 1:
                denominator = current_flux[0, 0, -1] - 0.5 * forced_detrainment[0, 0, -1] + forced_entrainment[0, 0, -1]
                if denominator > 0.0:
                    forced_cloud_energy = (
                        forced_cloud_energy[0, 0, -1] * mass_flux[0, 0, -1]
                        - 0.5 * forced_detrainment[0, 0, -1] * forced_cloud_energy[0, 0, -1]
                        + forced_entrainment[0, 0, -1] * forced_energy[0, 0, -1]
                    ) / denominator
                else:
                    forced_cloud_energy = forced_cloud_energy[0, 0, -1]
            elif K <= k_end - 1:
                forced_cloud_energy = saturated_energy_cloud


def _updraft_buoyancy(
    plume: Int,
    error_code: IntFieldIJPlume,
    lcl: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    forced_cloud_energy: FloatField,
    forced_environment_energy: FloatField,
    forced_saturated_energy: FloatField,
    buoyancy: FloatField,
) -> None:
    """Compute forced updraft buoyancy through the cloud-top interface.

    Args:
        plume: Plume index.
        error_code: Input error code by plume.
        lcl: Input zero-based lifting-condensation level by plume.
        cloud_top: Input zero-based cloud top by plume.
        forced_cloud_energy: Input forced updraft energy [J kg-1].
        forced_environment_energy: Input forced cloud-level environmental energy [J kg-1].
        forced_saturated_energy: Input forced cloud-level saturation energy [J kg-1].
        buoyancy: Output energy difference [J kg-1].
    """
    with computation(PARALLEL), interval(...):
        buoyancy = 0.0
        if error_code[0, 0][plume] == 0:
            if K <= lcl[0, 0][plume]:
                buoyancy = forced_cloud_energy - forced_environment_energy
            elif K <= cloud_top[0, 0][plume] + 1:
                buoyancy = forced_cloud_energy - forced_saturated_energy


def _store_updraft_profiles(
    plume: Int,
    mass_flux: FloatField,
    forced_entrainment: FloatField,
    forced_detrainment: FloatField,
    plume_mass_flux: FloatFieldPlume,
    plume_entrainment: FloatFieldPlume,
    plume_detrainment: FloatFieldPlume,
) -> None:
    """Save the current plume's externally retained updraft profiles.

    Args:
        plume: Plume index.
        mass_flux: Input normalized forced updraft mass flux.
        forced_entrainment: Input forced lateral entrainment.
        forced_detrainment: Input forced lateral detrainment.
        plume_mass_flux: Input/output forced mass flux by plume.
        plume_entrainment: Input/output forced entrainment by plume.
        plume_detrainment: Input/output forced detrainment by plume.
    """
    with computation(PARALLEL), interval(...):
        plume_mass_flux[0, 0, 0][plume] = mass_flux
        plume_entrainment[0, 0, 0][plume] = forced_entrainment
        plume_detrainment[0, 0, 0][plume] = forced_detrainment


def _updraft_microphysics_detrainment(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    c1d: FloatField,
) -> None:
    """Set the cloud-interior lateral detrainment coefficient.

    Args:
        plume: Plume index.
        error_code: Input error code by column and plume.
        cloud_base: Input zero-based cloud base by column and plume.
        cloud_top: Input zero-based cloud top by column and plume.
        c1d: Input/output detrainment profile [m-1].
    """
    from __externals__ import C1_DEEP, C1_MID, C1_SHAL

    with computation(PARALLEL), interval(...):
        detrainment_coefficient = 0.0
        if plume == constants.DEEP:
            detrainment_coefficient = C1_DEEP
        elif plume == constants.SHALLOW:
            detrainment_coefficient = C1_SHAL
        elif plume == constants.MID:
            detrainment_coefficient = C1_MID
        if error_code[0, 0][plume] == 0:
            if K > cloud_base[0, 0][plume] and K < cloud_top[0, 0][plume]:
                c1d = abs(detrainment_coefficient)


def _effective_cloud_phase(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    liquid_fraction: FloatField,
    condensate: FloatFieldPlume,
    effective_liquid_fraction: FloatField,
    effective_ice_fraction: FloatField,
    convective_cloud_water: FloatField,
    melting: FloatField,
) -> None:
    """Set effective condensate phase and the supported one-moment cloud outputs.

    Args:
        plume: Plume index.
        error_code: Input plume error code.
        cloud_top: Input zero-based plume cloud top.
        liquid_fraction: Input environmental liquid fraction.
        condensate: Input retained plume condensate [kg kg-1].
        effective_liquid_fraction: Output bounded liquid fraction.
        effective_ice_fraction: Output bounded ice fraction.
        convective_cloud_water: Input/output cloud-water profile [kg kg-1].
        melting: Output melting profile; melting is disabled by the supported
            GF2020 configuration.
    """
    with computation(PARALLEL), interval(...):
        effective_liquid_fraction = max(0.0, min(1.0, liquid_fraction))
        effective_ice_fraction = max(0.0, min(1.0, 1.0 - effective_liquid_fraction))
        melting = 0.0
        if error_code[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume] + 1:
            convective_cloud_water = condensate[0, 0, 0][plume]


def _subcloud_energy_offset(
    plume: Int,
    error_code: IntFieldIJPlume,
    start_level: IntFieldIJ,
    pressure: FloatField,
    cloud_energy: FloatField,
    updraft_energy: FloatField,
    energy_offset: FloatFieldIJ,
) -> None:
    """Calculate the shallow-plume subcloud moist-static-energy offset.

    Args:
        plume: Plume index.
        error_code: Input plume error code.
        start_level: Input zero-based subcloud upper level.
        pressure: Input model-level pressure [hPa].
        cloud_energy: Input environmental cloud-level moist static energy
            [J kg-1].
        updraft_energy: Input/output updraft moist static energy [J kg-1].
        energy_offset: Output column energy offset [J kg-1].
    """
    from __externals__ import USE_LINEAR_SUBCL_MF

    with computation(FORWARD), interval(0, 1):
        energy_offset = 0.0
        if plume == constants.SHALLOW and USE_LINEAR_SUBCL_MF == 1 and error_code[0, 0][plume] == 0:
            initial_energy = updraft_energy.at(K=0)
            pressure_sum = 0.0
            energy_sum = 0.0
            level = 0
            while level <= start_level:
                pressure_depth = pressure.at(K=level + 1) - pressure.at(K=level)
                pressure_sum = pressure_sum + pressure_depth
                energy_sum = energy_sum + pressure_depth * cloud_energy.at(K=level)
                level += 1
            energy_offset = abs(initial_energy - energy_sum / (pressure_sum + 1.0e-12))


def _apply_subcloud_energy_offset(
    plume: Int,
    error_code: IntFieldIJPlume,
    start_level: IntFieldIJ,
    cloud_energy: FloatField,
    energy_offset: FloatFieldIJ,
    updraft_energy: FloatField,
) -> None:
    """Apply the shallow subcloud energy offset through the start level.

    Args:
        plume: Plume index.
        error_code: Input plume error code.
        start_level: Input zero-based subcloud upper level.
        cloud_energy: Input environmental cloud-level moist static energy
            [J kg-1].
        energy_offset: Input column energy offset [J kg-1].
        updraft_energy: Input/output updraft moist static energy [J kg-1].
    """
    from __externals__ import USE_LINEAR_SUBCL_MF

    with computation(PARALLEL), interval(...):
        if plume == constants.SHALLOW and USE_LINEAR_SUBCL_MF == 1 and error_code[0, 0][plume] == 0 and K <= start_level:
            updraft_energy = cloud_energy + energy_offset


def _final_updraft_moist_static_energy_and_momentum(
    plume: Int,
    error_code: IntFieldIJPlume,
    start_level: IntFieldIJ,
    cloud_top: IntFieldIJPlume,
    current_mass_flux: FloatField,
    forced_mass_flux: FloatField,
    mass_entrainment: FloatField,
    mass_detrainment: FloatField,
    forced_entrainment: FloatField,
    forced_detrainment: FloatField,
    momentum_entrainment: FloatField,
    momentum_detrainment: FloatField,
    environment_energy: FloatField,
    forced_environment_energy: FloatField,
    saturated_energy_cloud: FloatField,
    forced_saturated_energy_cloud: FloatField,
    cloud_u: FloatField,
    cloud_v: FloatField,
    environment_u: FloatField,
    environment_v: FloatField,
    pice_cloud_eff: FloatField,
    condensate: FloatFieldPlume,
    energy: FloatField,
    forced_cloud_energy: FloatField,
    updraft_u: FloatField,
    updraft_v: FloatField,
) -> None:
    """Finish plume energy and momentum budgets through the cloud-top level.

    Args:
        plume: Plume index.
        error_code: Input plume error code.
        start_level: Input zero-based updraft start level.
        cloud_top: Input zero-based plume cloud top.
        current_mass_flux: Input/output current updraft mass-flux profile.
        forced_mass_flux: Input/output forced updraft mass-flux profile.
        mass_entrainment: Input current lateral mass entrainment.
        mass_detrainment: Input current lateral mass detrainment.
        forced_entrainment: Input forced lateral mass entrainment.
        forced_detrainment: Input forced lateral mass detrainment.
        momentum_entrainment: Input momentum entrainment.
        momentum_detrainment: Input momentum detrainment.
        environment_energy: Input environmental moist static energy [J kg-1].
        forced_environment_energy: Input forced environmental moist static
            energy [J kg-1].
        saturated_energy_cloud: Input saturated environmental cloud energy
            [J kg-1].
        forced_saturated_energy_cloud: Input forced saturated cloud energy
            [J kg-1].
        cloud_u: Input cloud-level environmental zonal wind [m s-1].
        cloud_v: Input cloud-level environmental meridional wind [m s-1].
        environment_u: Input model-level environmental zonal wind [m s-1].
        environment_v: Input model-level environmental meridional wind [m s-1].
        pice_cloud_eff: Input effective cloud ice fraction.
        condensate: Input retained condensate by plume [kg kg-1].
        energy: Input/output updraft moist static energy [J kg-1].
        forced_cloud_energy: Input/output forced updraft moist static energy
            [J kg-1].
        updraft_u: Input/output updraft zonal wind [m s-1].
        updraft_v: Input/output updraft meridional wind [m s-1].
    """
    from __externals__ import PGCON, XLF

    with computation(FORWARD), interval(1, None):
        if error_code[0, 0][plume] == 0 and K > start_level and K <= cloud_top[0, 0][plume] + 1:
            denominator = current_mass_flux[0, 0, -1] - 0.5 * mass_detrainment[0, 0, -1] + mass_entrainment[0, 0, -1]
            momentum_denominator = current_mass_flux[0, 0, -1] - 0.5 * momentum_detrainment[0, 0, -1] + momentum_entrainment[0, 0, -1]
            if denominator > 0.0 and momentum_denominator > 0.0:
                energy = (
                    energy[0, 0, -1] * current_mass_flux[0, 0, -1]
                    - 0.5 * mass_detrainment[0, 0, -1] * energy[0, 0, -1]
                    + mass_entrainment[0, 0, -1] * environment_energy[0, 0, -1]
                ) / denominator
                forced_cloud_energy = (
                    forced_cloud_energy[0, 0, -1] * forced_mass_flux[0, 0, -1]
                    - 0.5 * forced_detrainment[0, 0, -1] * forced_cloud_energy[0, 0, -1]
                    + forced_entrainment[0, 0, -1] * forced_environment_energy[0, 0, -1]
                ) / denominator
                updraft_u = (
                    updraft_u[0, 0, -1] * current_mass_flux[0, 0, -1]
                    - 0.5 * momentum_detrainment[0, 0, -1] * updraft_u[0, 0, -1]
                    + momentum_entrainment[0, 0, -1] * environment_u[0, 0, -1]
                    - PGCON * 0.5 * (current_mass_flux + current_mass_flux[0, 0, -1]) * (cloud_u - cloud_u[0, 0, -1])
                ) / momentum_denominator
                updraft_v = (
                    updraft_v[0, 0, -1] * current_mass_flux[0, 0, -1]
                    - 0.5 * momentum_detrainment[0, 0, -1] * updraft_v[0, 0, -1]
                    + momentum_entrainment[0, 0, -1] * environment_v[0, 0, -1]
                    - PGCON * 0.5 * (current_mass_flux + current_mass_flux[0, 0, -1]) * (cloud_v - cloud_v[0, 0, -1])
                ) / momentum_denominator
            else:
                energy = energy[0, 0, -1]
                forced_cloud_energy = forced_cloud_energy[0, 0, -1]
                updraft_u = updraft_u[0, 0, -1]
                updraft_v = updraft_v[0, 0, -1]
            latent_heating = pice_cloud_eff * condensate[0, 0, 0][plume] * XLF
            energy = energy + latent_heating
            forced_cloud_energy = forced_cloud_energy + latent_heating

    with computation(PARALLEL), interval(...):
        if error_code[0, 0][plume] == 0 and K > cloud_top[0, 0][plume] + 1:
            energy = saturated_energy_cloud
            forced_cloud_energy = forced_saturated_energy_cloud
            updraft_u = cloud_u
            updraft_v = cloud_v
            current_mass_flux = 0.0
            forced_mass_flux = 0.0


class UpdraftPlumeModelAndBoundaryDetermination(NDSLRuntime):
    """Run the updraft and cloud-boundary calculations through section 4."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        scheme_config: GF2020CumulusParameterizationConfig,
    ) -> None:
        """Construct the implemented updraft stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate PDF scratch.
            config: GF interface and shared-physics settings.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)
        self._config = config
        self._scheme_config = scheme_config
        self._locals = UpdraftLocals.make_locals(quantity_factory)

        self._updraft_entrainment_and_detrainment = stencil_factory.from_dims_halo(
            func=_updraft_entrainment_and_detrainment,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "ENTR_DP": Float(config.ENTR_DP),
                "ENTR_MD": Float(config.ENTR_MD),
                "ENTR_SH": Float(config.ENTR_SH),
                "MIN_ENTR_RATE": scheme_config.physics.MIN_ENTR_RATE,
                "SMALLER_QV": scheme_config.internal.SMALLER_QV,
                "ZERO_DIFF_ENTR": scheme_config.triggers.ZERO_DIFF_ENTR,
            },
        )

        self._cloud_limits = stencil_factory.from_dims_halo(
            func=_cloud_limits,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "AVE_LAYER_DP": Float(config.AVE_LAYER_DP),
                "AVE_LAYER_MD": Float(config.AVE_LAYER_MD),
                "AVE_LAYER_SH": Float(config.AVE_LAYER_SH),
                "BC_METH": config.BC_METH,
                "CP": constants.CP,
                "MOIST_TRIGGER": scheme_config.triggers.MOIST_TRIGGER,
                "OVERSHOOT": scheme_config.triggers.OVERSHOOT,
                "XLV": constants.XLV,
            },
        )

        self._downdraft_profile = stencil_factory.from_dims_halo(
            func=_downdraft_profile,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "DOWNDRAFT": scheme_config.general.DOWNDRAFT,
                "ENTR_DP": Float(config.ENTR_DP),
                "ENTR_MD": Float(config.ENTR_MD),
                "ENTR_SH": Float(config.ENTR_SH),
                "ZERO_DIFF_ENTR": scheme_config.triggers.ZERO_DIFF_ENTR,
            },
        )

        self._source_moist_static_energy = stencil_factory.from_dims_halo(
            func=source_moist_static_energy,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "AVE_LAYER_DP": Float(config.AVE_LAYER_DP),
                "AVE_LAYER_MD": Float(config.AVE_LAYER_MD),
                "AVE_LAYER_SH": Float(config.AVE_LAYER_SH),
                "BC_METH": config.BC_METH,
                "CP": constants.CP,
                "XLV": constants.XLV,
            },
        )

        self._stable_layer = stencil_factory.from_dims_halo(
            func=_stable_layer,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._rates_up_profile = stencil_factory.from_dims_halo(
            func=_rates_up_profile,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._rates_up_top = stencil_factory.from_dims_halo(
            func=_rates_up_top,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"OVERSHOOT": scheme_config.triggers.OVERSHOOT},
        )

        self._physical_bounds = stencil_factory.from_dims_halo(
            func=_physical_bounds,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._mass_flux_parameters = stencil_factory.from_dims_halo(
            func=_mass_flux_parameters,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "BETA_SH": scheme_config.triggers.BETA_SH,
                "CUM_HEI_UPDF_LAND_DP": Float(scheme_config.physics.CUM_HEI_UPDF_LAND[0]),
                "CUM_HEI_UPDF_LAND_MD": Float(scheme_config.physics.CUM_HEI_UPDF_LAND[2]),
                "CUM_HEI_UPDF_LAND_SH": Float(scheme_config.physics.CUM_HEI_UPDF_LAND[1]),
                "CUM_HEI_UPDF_OCEAN_DP": Float(scheme_config.physics.CUM_HEI_UPDF_OCEAN[0]),
                "CUM_HEI_UPDF_OCEAN_MD": Float(scheme_config.physics.CUM_HEI_UPDF_OCEAN[2]),
                "CUM_HEI_UPDF_OCEAN_SH": Float(scheme_config.physics.CUM_HEI_UPDF_OCEAN[1]),
            },
        )

        self._mass_flux_initial = stencil_factory.from_dims_halo(
            func=_mass_flux_initial,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._shallow_subcloud_profile = stencil_factory.from_dims_halo(
            func=_shallow_subcloud_profile,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"USE_LINEAR_SUBCL_MF": scheme_config.triggers.USE_LINEAR_SUBCL_MF},
        )

        self._mass_flux_peak = stencil_factory.from_dims_halo(
            func=mass_flux_peak,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._smooth_mass_flux_bottom = stencil_factory.from_dims_halo(
            func=_smooth_mass_flux_bottom,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._smooth_mass_flux_top_work = stencil_factory.from_dims_halo(
            func=_smooth_mass_flux_top_work,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._smooth_mass_flux_top = stencil_factory.from_dims_halo(
            func=_smooth_mass_flux_top,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._normalize_mass_flux = stencil_factory.from_dims_halo(
            func=_normalize_mass_flux,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._lateral_mass_flux = stencil_factory.from_dims_halo(
            func=_lateral_mass_flux,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._first_guess_thermodynamics = stencil_factory.from_dims_halo(
            func=_first_guess_thermodynamics,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "AVE_LAYER_DP": Float(config.AVE_LAYER_DP),
                "AVE_LAYER_MD": Float(config.AVE_LAYER_MD),
                "AVE_LAYER_SH": Float(config.AVE_LAYER_SH),
                "BC_METH": config.BC_METH,
            },
        )

        self._updraft_buoyancy = stencil_factory.from_dims_halo(
            func=_updraft_buoyancy,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._store_updraft_profiles = stencil_factory.from_dims_halo(
            func=_store_updraft_profiles,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._updraft_microphysics_detrainment = stencil_factory.from_dims_halo(
            func=_updraft_microphysics_detrainment,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"C1_DEEP": Float(config.C1_DEEP), "C1_MID": Float(config.C1_MID), "C1_SHAL": Float(config.C1_SHAL)},
        )

        self._initialize_updraft_moisture = stencil_factory.from_dims_halo(
            func=initialize_updraft_moisture,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "AVE_LAYER_DP": Float(config.AVE_LAYER_DP),
                "AVE_LAYER_MD": Float(config.AVE_LAYER_MD),
                "AVE_LAYER_SH": Float(config.AVE_LAYER_SH),
                "BC_METH": config.BC_METH,
                "LIGHT": False,
                "USE_LINEAR_SUBCL_MF": scheme_config.triggers.USE_LINEAR_SUBCL_MF,
                "XLV": constants.XLV,
            },
        )

        self._initialize_updraft_moisture_light = stencil_factory.from_dims_halo(
            func=initialize_updraft_moisture,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "AVE_LAYER_DP": Float(config.AVE_LAYER_DP),
                "AVE_LAYER_MD": Float(config.AVE_LAYER_MD),
                "AVE_LAYER_SH": Float(config.AVE_LAYER_SH),
                "BC_METH": config.BC_METH,
                "LIGHT": True,
                "USE_LINEAR_SUBCL_MF": scheme_config.triggers.USE_LINEAR_SUBCL_MF,
                "XLV": constants.XLV,
            },
        )

        moisture_externals = {
            "AUTOCONV": scheme_config.triggers.AUTOCONV,
            "C0_DEEP": Float(config.C0_DEEP),
            "C0_ICE_EFF": config.C0_ICE_EFF,
            "C0_MID": Float(config.C0_MID),
            "C0_SHAL": Float(config.C0_SHAL),
            "CP": constants.CP,
            "FRAC_MODIS": scheme_config.triggers.FRAC_MODIS,
            "GRAV": MAPL_GRAV,
            "ICE_POLYNOMIAL": config.ICE_FRACTION_POLYNOMIAL,
            "QRC_CRIT": Float(config.QRC_CRIT),
            "QRC_CRIT_LND_DP": Float(config.QRC_CRIT_LND_DP),
            "QRC_CRIT_LND_MD": Float(config.QRC_CRIT_LND_MD),
            "QRC_CRIT_OCN_DP": Float(config.QRC_CRIT_OCN_DP),
            "QRC_CRIT_OCN_MD": Float(config.QRC_CRIT_OCN_MD),
            "XLV": constants.XLV,
        }
        self._integrate_updraft_moisture = stencil_factory.from_dims_halo(
            func=integrate_updraft_moisture,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={**moisture_externals, "LIGHT": False},
        )

        self._integrate_updraft_moisture_light = stencil_factory.from_dims_halo(
            func=integrate_updraft_moisture,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={**moisture_externals, "LIGHT": True},
        )

        self._finalize_updraft_moisture = stencil_factory.from_dims_halo(
            func=finalize_updraft_moisture,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"LIGHT": False},
        )

        self._finalize_updraft_moisture_light = stencil_factory.from_dims_halo(
            func=finalize_updraft_moisture,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"LIGHT": True},
        )

        self._first_guess_velocity = stencil_factory.from_dims_halo(
            func=first_guess_velocity,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"GRAV": MAPL_GRAV, "ZERO_DIFF_VVEL": scheme_config.triggers.ZERO_DIFF_VVEL},
        )

        self._store_first_guess_velocity = stencil_factory.from_dims_halo(
            func=store_first_guess_velocity,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        self._effective_cloud_phase = stencil_factory.from_dims_halo(
            func=_effective_cloud_phase,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

        subcloud_externals = {"USE_LINEAR_SUBCL_MF": scheme_config.triggers.USE_LINEAR_SUBCL_MF}
        self._subcloud_energy_offset = stencil_factory.from_dims_halo(
            func=_subcloud_energy_offset,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals=subcloud_externals,
        )

        self._apply_subcloud_energy_offset = stencil_factory.from_dims_halo(
            func=_apply_subcloud_energy_offset,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals=subcloud_externals,
        )

        self._final_updraft_moist_static_energy_and_momentum = stencil_factory.from_dims_halo(
            func=_final_updraft_moist_static_energy_and_momentum,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"PGCON": scheme_config.internal.PGCON, "XLF": constants.XLF},
        )

    def __call__(
        self,
        plume: Int,
        error_code: Local,
        lcl_level: Local,
        forced_vapor_cloud: Local,
        forced_saturation_vapor_cloud: Local,
        forced_pressure_cloud: Local,
        entrainment: Local,
        detrainment: Local,
        origin_level: Local,
        max_origin_level: Local,
        cloud_base: Local,
        cloud_top: Local,
        start_level: Local,
        cap_max: Local,
        cap_increment: Local,
        ocean_fraction: Local,
        pressure: Local,
        cloud_height: Local,
        energy_cloud: Local,
        environment_energy: Local,
        saturated_energy_cloud: Local,
        forced_energy: Local,
        forced_energy_cloud: Local,
        forced_saturation_energy_cloud: Local,
        forced_vapor: Local,
        saturation_vapor: Local,
        temperature_perturbation: Local,
        vapor_excess: Local,
        temperature_excess: Local,
        additive_buoyancy: Local,
        source_energy: Local,
        forced_source_energy: Local,
        negative_buoyancy_depth: Local,
        base_relative_humidity: Local,
        scale_dependence: Local,
        downdraft_rate: Local,
        downdraft_detrainment: Local,
        downdraft_scale: Local,
        stable_level_limit: Local,
        stable_level: Local,
        energy_profile: Local,
        min_top_height: Local,
        max_top_height: Local,
        min_depth: Local,
        pbl_level: Local,
        surface_pressure: Local,
        cloud_u: Local,
        cloud_v: Local,
        environment_u: Local,
        environment_v: Local,
        random: Local,
        momentum_factor: Local,
        mass_flux: Local,
        current_flux: Local,
        modified_flux: Local,
        forced_entrainment: Local,
        forced_detrainment: Local,
        mass_entrainment: Local,
        mass_detrainment: Local,
        momentum_entrainment: Local,
        momentum_detrainment: Local,
        energy: Local,
        forced_cloud_energy: Local,
        updraft_u: Local,
        updraft_v: Local,
        buoyancy: Local,
        current_buoyancy: Local,
        stored_mass_flux: Local,
        stored_entrainment: Local,
        stored_detrainment: Local,
        c1d: Local,
        ccn: Local,
        convection_fraction: Local,
        surface_type: Local,
        velocity_scale: Local,
        forced_temperature_cloud: Local,
        temperature_cloud: Local,
        gamma_cloud: Local,
        updraft_vapor: Local,
        updraft_condensate: Local,
        updraft_precipitation: Local,
        integrated_precipitation: Local,
        condensate_before_rain: Local,
        updraft_temperature: Local,
        condensate_integral: Local,
        condensate_integral_h: Local,
        mean_velocity: Local,
        deep_velocity: Local,
        shallow_velocity: Local,
        mid_velocity: Local,
        liquid_fraction: Local,
        effective_liquid_fraction: Local,
        effective_ice_fraction: Local,
        melting: Local,
        convective_cloud_water: Local,
    ) -> None:
        """Calculate the updraft plume through final moisture, energy, and velocity.

        Args:
            plume: Plume index in deep, shallow, mid order.
            error_code: Input/output error code by column and plume.
            lcl_level: Input zero-based LCL index by column and plume.
            forced_vapor_cloud: Input forced cloud-level vapor mixing ratio [kg kg-1].
            forced_saturation_vapor_cloud: Input forced cloud-level saturation mixing ratio [kg kg-1].
            forced_pressure_cloud: Input forced cloud-level pressure [hPa].
            entrainment: Input/output entrainment rate by plume [m-1].
            detrainment: Input/output detrainment rate [m-1]; unchanged in error columns.
            origin_level: Input/output zero-based source level by plume.
            max_origin_level: Input zero-based maximum source level.
            cloud_base: Output zero-based convective cloud base by plume.
            cloud_top: Output zero-based cloud top by plume.
            start_level: Output zero-based starting LCL.
            cap_max: Input maximum negative-buoyancy pressure depth [hPa].
            cap_increment: Input humidity-dependent cap adjustment [hPa].
            ocean_fraction: Input ocean fraction.
            pressure: Input model-level pressure [hPa].
            cloud_height: Input forced cloud-level height [m].
            energy_cloud: Input current cloud-level moist static energy [J kg-1].
            environment_energy: Input current model-level moist static energy
                [J kg-1].
            saturated_energy_cloud: Input current saturated cloud-level energy
                [J kg-1].
            forced_energy: Input forced model-level moist static energy [J kg-1].
            forced_energy_cloud: Input forced cloud-level moist static energy [J kg-1].
            forced_saturation_energy_cloud: Input forced cloud-level saturation energy [J kg-1].
            forced_vapor: Input forced model-level vapor mixing ratio [kg kg-1].
            saturation_vapor: Input forced model-level saturation mixing ratio [kg kg-1].
            temperature_perturbation: Input temperature perturbation [K].
            vapor_excess: Input source-parcel vapor excess [kg kg-1].
            temperature_excess: Input source-parcel temperature excess [K].
            additive_buoyancy: Input cold-pool buoyancy [J kg-1].
            source_energy: Input/output current source energy [J kg-1].
            forced_source_energy: Input/output forced source energy [J kg-1].
            negative_buoyancy_depth: Output negative-buoyancy layer depth [hPa].
            base_relative_humidity: Output height-weighted humidity for the moisture trigger.
            scale_dependence: Input scale factor by plume.
            downdraft_rate: Input/output downdraft entrainment [m-1].
            downdraft_detrainment: Input/output downdraft detrainment [m-1].
            downdraft_scale: Output downdraft scale factor.
            stable_level_limit: Input zero-based upper limit by plume.
            stable_level: Output zero-based minimum-energy level by plume.
            energy_profile: Output cloud energy work profile [J kg-1].
            min_top_height: Input minimum cloud-top height [m].
            max_top_height: Input maximum cloud-top height [m].
            min_depth: Input minimum cloud depth [m].
            pbl_level: Input zero-based boundary-layer top.
            surface_pressure: Input surface pressure [hPa].
            cloud_u: Input cloud-level zonal wind [m s-1].
            cloud_v: Input cloud-level meridional wind [m s-1].
            environment_u: Input model-level zonal wind [m s-1].
            environment_v: Input model-level meridional wind [m s-1].
            random: Input PDF height perturbation.
            momentum_factor: Input momentum mixing coefficient.
            mass_flux: Output normalized forced updraft mass flux.
            current_flux: Input/output current updraft mass flux.
            modified_flux: Input/output modified updraft mass flux.
            forced_entrainment: Output forced lateral entrainment.
            forced_detrainment: Output forced lateral detrainment.
            mass_entrainment: Input/output lateral entrainment.
            mass_detrainment: Input/output lateral detrainment.
            momentum_entrainment: Output momentum entrainment.
            momentum_detrainment: Output momentum detrainment.
            energy: Output initial updraft energy [J kg-1].
            forced_cloud_energy: Output forced updraft energy [J kg-1].
            updraft_u: Output initial updraft zonal wind [m s-1].
            updraft_v: Output initial updraft meridional wind [m s-1].
            buoyancy: Output forced updraft buoyancy [J kg-1].
            current_buoyancy: Output current updraft buoyancy [J kg-1].
            stored_mass_flux: Input/output forced mass flux by plume.
            stored_entrainment: Input/output forced entrainment by plume.
            stored_detrainment: Input/output forced detrainment by plume.
            c1d: Input/output lateral detrainment profile [m-1].
            ccn: Input cloud condensation nuclei concentration [cm-3].
            convection_fraction: Input convective fraction.
            surface_type: Input surface category.
            velocity_scale: Input boundary-layer velocity scale [m s-1].
            forced_temperature_cloud: Input forced cloud-level temperature [K].
            temperature_cloud: Input current cloud-level temperature [K].
            gamma_cloud: Input forced cloud-level saturation derivative.
            updraft_vapor: Output updraft vapor [kg kg-1].
            updraft_condensate: Input/output retained condensate by plume [kg kg-1].
            updraft_precipitation: Input/output normalized precipitation by plume.
            integrated_precipitation: Input/output integrated precipitation by plume.
            condensate_before_rain: Output cloud condensate before rainout [kg kg-1].
            updraft_temperature: Output updraft temperature [K].
            condensate_integral: Output height-integrated condensate.
            condensate_integral_h: Output secondary condensate integral.
            mean_velocity: Output height-weighted velocity when first guess is calculated.
            deep_velocity: Input/output deep-plume velocity [m s-1].
            shallow_velocity: Input/output shallow-plume velocity [m s-1].
            mid_velocity: Input/output mid-plume velocity [m s-1].
            liquid_fraction: Input environmental liquid fraction.
            effective_liquid_fraction: Output bounded effective liquid fraction.
            effective_ice_fraction: Output bounded effective ice fraction.
            melting: Output melting profile; zero for supported configuration.
            convective_cloud_water: Input/output convective cloud-water profile
                [kg kg-1].
        """
        # 4.1 Updraft entrainment and detrainment profiles.
        self._updraft_entrainment_and_detrainment(
            plume=plume,
            error_code=error_code,
            lcl_level=lcl_level,
            forced_vapor_cloud=forced_vapor_cloud,
            forced_saturation_vapor_cloud=forced_saturation_vapor_cloud,
            forced_pressure_cloud=forced_pressure_cloud,
            entrainment=entrainment,
            detrainment=detrainment,
        )

        # 4.2 Determine convective cloud base and top limits.
        self._cloud_limits(
            plume=plume,
            error_code=error_code,
            origin_level=origin_level,
            lcl_level=lcl_level,
            max_origin_level=max_origin_level,
            cloud_base=cloud_base,
            cloud_top=cloud_top,
            start_level=start_level,
            cap_max=cap_max,
            cap_increment=cap_increment,
            ocean_fraction=ocean_fraction,
            pressure=pressure,
            cloud_pressure=forced_pressure_cloud,
            cloud_height=cloud_height,
            forced_energy=forced_energy,
            forced_energy_cloud=forced_energy_cloud,
            forced_saturation_energy_cloud=forced_saturation_energy_cloud,
            forced_vapor=forced_vapor,
            saturation_vapor=saturation_vapor,
            temperature_perturbation=temperature_perturbation,
            entrainment=entrainment,
            vapor_excess=vapor_excess,
            temperature_excess=temperature_excess,
            additive_buoyancy=additive_buoyancy,
            forced_source_energy=forced_source_energy,
            negative_buoyancy_depth=negative_buoyancy_depth,
            base_relative_humidity=base_relative_humidity,
        )

        # Setup initial downdraft profile parameters.
        self._downdraft_profile(
            plume=plume,
            error_code=error_code,
            scale_dependence=scale_dependence,
            downdraft_rate=downdraft_rate,
            downdraft_detrainment=downdraft_detrainment,
            downdraft_scale=downdraft_scale,
        )

        # Update source parcels.
        self._source_moist_static_energy(
            plume=plume,
            error_code=error_code,
            origin_level=origin_level,
            ocean_fraction=ocean_fraction,
            pressure=pressure,
            moist_static_energy=energy_cloud,
            forced_moist_static_energy=forced_energy_cloud,
            temperature_perturbation=temperature_perturbation,
            vapor_excess=vapor_excess,
            temperature_excess=temperature_excess,
            additive_buoyancy=additive_buoyancy,
            hkb=source_energy,
            hkbo=forced_source_energy,
        )

        # Identify stable layers to increase detrainment.
        self._stable_layer(
            plume=plume,
            error_code=error_code,
            cloud_base=cloud_base,
            stable_level_limit=stable_level_limit,
            saturated_energy=forced_saturation_energy_cloud,
            stable_level=stable_level,
        )

        # Calculate the normalized updraft mass flux profile.
        # rates_up_pdf updates the energy profile and cloud top.
        self._rates_up_profile(
            plume=plume,
            error_code=error_code,
            cloud_base=cloud_base,
            forced_source_energy=forced_source_energy,
            cloud_height=cloud_height,
            forced_energy=forced_energy,
            entrainment=entrainment,
            energy_profile=energy_profile,
        )

        self._rates_up_top(
            plume=plume,
            error_code=error_code,
            cloud_base=cloud_base,
            cloud_top=cloud_top,
            cloud_height=cloud_height,
            saturated_energy=forced_saturation_energy_cloud,
            energy_profile=energy_profile,
        )

        # 4.3 Apply physical bounds checks.
        self._physical_bounds(
            plume=plume,
            error_code=error_code,
            cloud_base=cloud_base,
            cloud_top=cloud_top,
            cloud_height=cloud_height,
            min_top_height=min_top_height,
            max_top_height=max_top_height,
            min_depth=min_depth,
        )

        # 4.4 Updraft initiation and first guess thermodynamics.
        self._mass_flux_parameters(
            plume=plume,
            error_code=error_code,
            origin_level=origin_level,
            cloud_base=cloud_base,
            cloud_top=cloud_top,
            pbl_level=pbl_level,
            ocean_fraction=ocean_fraction,
            surface_pressure=surface_pressure,
            cloud_pressure=forced_pressure_cloud,
            random=random,
            alpha=self._locals.alpha,
            beta=self._locals.beta,
            was_valid=self._locals.was_valid,
        )

        self._mass_flux_initial(
            plume=plume,
            error_code=error_code,
            lcl=lcl_level,
            cloud_top=cloud_top,
            alpha=self._locals.alpha,
            beta=self._locals.beta,
            mass_flux=mass_flux,
        )

        self._shallow_subcloud_profile(
            plume=plume,
            error_code=error_code,
            cloud_base=cloud_base,
            cloud_pressure=forced_pressure_cloud,
            mass_flux=mass_flux,
        )

        self._mass_flux_peak(
            mass_flux=mass_flux,
            peak=self._locals.peak,
            maximum=self._locals.maximum,
        )

        self._smooth_mass_flux_bottom(
            plume=plume,
            error_code=error_code,
            peak=self._locals.peak,
            mass_flux=mass_flux,
            smooth=self._locals.smooth,
        )

        self._mass_flux_peak(
            mass_flux=mass_flux,
            peak=self._locals.peak,
            maximum=self._locals.maximum,
        )

        self._smooth_mass_flux_top_work(
            plume=plume,
            error_code=error_code,
            cloud_top=cloud_top,
            peak=self._locals.peak,
            mass_flux=mass_flux,
            smooth=self._locals.smooth,
            prefix_value=self._locals.prefix_value,
            prefix_index=self._locals.prefix_index,
        )

        self._smooth_mass_flux_top(
            plume=plume,
            error_code=error_code,
            cloud_top=cloud_top,
            peak=self._locals.peak,
            smooth=self._locals.smooth,
            prefix_value=self._locals.prefix_value,
            prefix_index=self._locals.prefix_index,
            suffix_value=self._locals.suffix_value,
            suffix_index=self._locals.suffix_index,
            weight=self._locals.weight,
            mass_flux=mass_flux,
        )

        self._mass_flux_peak(
            mass_flux=mass_flux,
            peak=self._locals.peak,
            maximum=self._locals.maximum,
        )

        self._normalize_mass_flux(
            plume=plume,
            cloud_top=cloud_top,
            was_valid=self._locals.was_valid,
            maximum=self._locals.maximum,
            error_code=error_code,
            mass_flux=mass_flux,
            current_flux=current_flux,
            modified_flux=modified_flux,
        )

        self._mass_flux_peak(
            mass_flux=mass_flux,
            peak=self._locals.peak,
            maximum=self._locals.maximum,
        )

        self._lateral_mass_flux(
            plume=plume,
            error_code=error_code,
            cloud_top=cloud_top,
            peak=self._locals.peak,
            momentum_factor=momentum_factor,
            height=cloud_height,
            mass_flux=mass_flux,
            entrainment=entrainment,
            detrainment=detrainment,
            forced_entrainment=forced_entrainment,
            forced_detrainment=forced_detrainment,
            mass_entrainment=mass_entrainment,
            mass_detrainment=mass_detrainment,
            momentum_entrainment=momentum_entrainment,
            momentum_detrainment=momentum_detrainment,
        )

        self._first_guess_thermodynamics(
            plume=plume,
            error_code=error_code,
            origin_level=origin_level,
            start_level=start_level,
            cloud_top=cloud_top,
            ocean_fraction=ocean_fraction,
            pressure=pressure,
            cloud_u=cloud_u,
            cloud_v=cloud_v,
            source_energy=source_energy,
            forced_source_energy=forced_source_energy,
            forced_energy=forced_energy,
            saturated_energy_cloud=forced_saturation_energy_cloud,
            mass_flux=mass_flux,
            current_flux=current_flux,
            forced_entrainment=forced_entrainment,
            forced_detrainment=forced_detrainment,
            energy=energy,
            forced_cloud_energy=forced_cloud_energy,
            updraft_u=updraft_u,
            updraft_v=updraft_v,
        )

        self._updraft_buoyancy(
            plume=plume,
            error_code=error_code,
            lcl=lcl_level,
            cloud_top=cloud_top,
            forced_cloud_energy=forced_cloud_energy,
            forced_environment_energy=forced_energy_cloud,
            forced_saturated_energy=forced_saturation_energy_cloud,
            buoyancy=buoyancy,
        )

        self._store_updraft_profiles(
            plume=plume,
            mass_flux=mass_flux,
            forced_entrainment=forced_entrainment,
            forced_detrainment=forced_detrainment,
            plume_mass_flux=stored_mass_flux,
            plume_entrainment=stored_entrainment,
            plume_detrainment=stored_detrainment,
        )

        # 4.5 Updraft microphysics & vertical velocity.
        self._updraft_microphysics_detrainment(
            plume=plume,
            error_code=error_code,
            cloud_base=cloud_base,
            cloud_top=cloud_top,
            c1d=c1d,
        )

        if self._config.USE_CUP_2M_MOISTURE:
            ndsl_log.error("GF2020 two-moment plume microphysics is not implemented; configuration validation should have rejected it.")
        else:
            if self._scheme_config.internal.FIRST_GUESS_W or self._scheme_config.triggers.AUTOCONV == 4:
                self._initialize_updraft_moisture_light(
                    plume=plume,
                    error_code=error_code,
                    origin_level=origin_level,
                    start_level=start_level,
                    ocean_fraction=ocean_fraction,
                    pressure=pressure,
                    vapor_cloud=forced_vapor_cloud,
                    temperature_cloud=temperature_cloud,
                    vapor_excess=vapor_excess,
                    additive_buoyancy=additive_buoyancy,
                    source=self._locals.moisture_source,
                    subcloud_offset=self._locals.subcloud_offset,
                    vapor=updraft_vapor,
                    condensate=updraft_condensate,
                    precipitation=updraft_precipitation,
                    condensate_before_rain=condensate_before_rain,
                    temperature=updraft_temperature,
                    integrated_precipitation=integrated_precipitation,
                    condensate_integral=condensate_integral,
                    condensate_integral_h=condensate_integral_h,
                )

                self._integrate_updraft_moisture_light(
                    plume=plume,
                    error_code=error_code,
                    start_level=start_level,
                    cloud_top=cloud_top,
                    ocean_fraction=ocean_fraction,
                    convection_fraction=convection_fraction,
                    surface_type=surface_type,
                    vapor_excess=vapor_excess,
                    cloud_height=cloud_height,
                    cloud_energy=forced_cloud_energy,
                    saturation_vapor=forced_saturation_vapor_cloud,
                    gamma=gamma_cloud,
                    buoyancy=buoyancy,
                    environment_vapor=forced_vapor,
                    mass_flux=mass_flux,
                    entrainment=mass_entrainment,
                    detrainment=mass_detrainment,
                    ccn=ccn,
                    vertical_velocity=self._locals.velocity,
                    vapor=updraft_vapor,
                    condensate=updraft_condensate,
                    precipitation=updraft_precipitation,
                    condensate_before_rain=condensate_before_rain,
                    temperature=updraft_temperature,
                    integrated_precipitation=integrated_precipitation,
                    condensate_integral=condensate_integral,
                )

                self._finalize_updraft_moisture_light(
                    plume=plume,
                    error_code=error_code,
                    cloud_top=cloud_top,
                    integrated_precipitation=integrated_precipitation,
                    condensate=updraft_condensate,
                    vapor=updraft_vapor,
                )

                self._first_guess_velocity(
                    plume=plume,
                    error_code=error_code,
                    cloud_base=cloud_base,
                    cloud_top=cloud_top,
                    velocity_scale=velocity_scale,
                    cloud_height=cloud_height,
                    environment_temperature=forced_temperature_cloud,
                    environment_vapor=forced_vapor,
                    updraft_temperature=updraft_temperature,
                    updraft_vapor=updraft_vapor,
                    condensate=updraft_condensate,
                    entrainment=entrainment,
                    detrainment=detrainment,
                    velocity=self._locals.velocity,
                    mean_velocity=mean_velocity,
                )

                self._store_first_guess_velocity(
                    plume=plume,
                    velocity=self._locals.velocity,
                    deep_velocity=deep_velocity,
                    shallow_velocity=shallow_velocity,
                    mid_velocity=mid_velocity,
                )

            self._initialize_updraft_moisture(
                plume=plume,
                error_code=error_code,
                origin_level=origin_level,
                start_level=start_level,
                ocean_fraction=ocean_fraction,
                pressure=pressure,
                vapor_cloud=forced_vapor_cloud,
                temperature_cloud=temperature_cloud,
                vapor_excess=vapor_excess,
                additive_buoyancy=additive_buoyancy,
                source=self._locals.moisture_source,
                subcloud_offset=self._locals.subcloud_offset,
                vapor=updraft_vapor,
                condensate=updraft_condensate,
                precipitation=updraft_precipitation,
                condensate_before_rain=condensate_before_rain,
                temperature=updraft_temperature,
                integrated_precipitation=integrated_precipitation,
                condensate_integral=condensate_integral,
                condensate_integral_h=condensate_integral_h,
            )

            self._integrate_updraft_moisture(
                plume=plume,
                error_code=error_code,
                start_level=start_level,
                cloud_top=cloud_top,
                ocean_fraction=ocean_fraction,
                convection_fraction=convection_fraction,
                surface_type=surface_type,
                vapor_excess=vapor_excess,
                cloud_height=cloud_height,
                cloud_energy=forced_cloud_energy,
                saturation_vapor=forced_saturation_vapor_cloud,
                gamma=gamma_cloud,
                buoyancy=buoyancy,
                environment_vapor=forced_vapor,
                mass_flux=mass_flux,
                entrainment=mass_entrainment,
                detrainment=mass_detrainment,
                ccn=ccn,
                vertical_velocity=self._locals.velocity,
                vapor=updraft_vapor,
                condensate=updraft_condensate,
                precipitation=updraft_precipitation,
                condensate_before_rain=condensate_before_rain,
                temperature=updraft_temperature,
                integrated_precipitation=integrated_precipitation,
                condensate_integral=condensate_integral,
            )

            self._finalize_updraft_moisture(
                plume=plume,
                error_code=error_code,
                cloud_top=cloud_top,
                integrated_precipitation=integrated_precipitation,
                condensate=updraft_condensate,
                vapor=updraft_vapor,
            )

        self._effective_cloud_phase(
            plume=plume,
            error_code=error_code,
            cloud_top=cloud_top,
            liquid_fraction=liquid_fraction,
            condensate=updraft_condensate,
            effective_liquid_fraction=effective_liquid_fraction,
            effective_ice_fraction=effective_ice_fraction,
            convective_cloud_water=convective_cloud_water,
            melting=melting,
        )

        # 4.6 Final updraft moist static energy and momentum budget.
        self._subcloud_energy_offset(
            plume=plume,
            error_code=error_code,
            start_level=start_level,
            pressure=pressure,
            cloud_energy=energy_cloud,
            updraft_energy=energy,
            energy_offset=self._locals.energy_offset,
        )
        self._apply_subcloud_energy_offset(
            plume=plume,
            error_code=error_code,
            start_level=start_level,
            cloud_energy=energy_cloud,
            energy_offset=self._locals.energy_offset,
            updraft_energy=energy,
        )
        self._subcloud_energy_offset(
            plume=plume,
            error_code=error_code,
            start_level=start_level,
            pressure=pressure,
            cloud_energy=forced_energy_cloud,
            updraft_energy=forced_cloud_energy,
            energy_offset=self._locals.energy_offset,
        )
        self._apply_subcloud_energy_offset(
            plume=plume,
            error_code=error_code,
            start_level=start_level,
            cloud_energy=forced_energy_cloud,
            energy_offset=self._locals.energy_offset,
            updraft_energy=forced_cloud_energy,
        )
        self._final_updraft_moist_static_energy_and_momentum(
            plume=plume,
            error_code=error_code,
            start_level=start_level,
            cloud_top=cloud_top,
            current_mass_flux=current_flux,
            forced_mass_flux=mass_flux,
            mass_entrainment=mass_entrainment,
            mass_detrainment=mass_detrainment,
            forced_entrainment=forced_entrainment,
            forced_detrainment=forced_detrainment,
            momentum_entrainment=momentum_entrainment,
            momentum_detrainment=momentum_detrainment,
            environment_energy=environment_energy,
            forced_environment_energy=forced_energy,
            saturated_energy_cloud=saturated_energy_cloud,
            forced_saturated_energy_cloud=forced_saturation_energy_cloud,
            cloud_u=cloud_u,
            cloud_v=cloud_v,
            environment_u=environment_u,
            environment_v=environment_v,
            pice_cloud_eff=effective_ice_fraction,
            condensate=updraft_condensate,
            energy=energy,
            forced_cloud_energy=forced_cloud_energy,
            updraft_u=updraft_u,
            updraft_v=updraft_v,
        )
        self._updraft_buoyancy(
            plume=plume,
            error_code=error_code,
            lcl=lcl_level,
            cloud_top=cloud_top,
            forced_cloud_energy=energy,
            forced_environment_energy=energy_cloud,
            forced_saturated_energy=saturated_energy_cloud,
            buoyancy=current_buoyancy,
        )
        self._updraft_buoyancy(
            plume=plume,
            error_code=error_code,
            lcl=lcl_level,
            cloud_top=cloud_top,
            forced_cloud_energy=forced_cloud_energy,
            forced_environment_energy=forced_energy_cloud,
            forced_saturated_energy=forced_saturation_energy_cloud,
            buoyancy=buoyancy,
        )

        # 4.7 Final updraft vertical velocity.
        self._first_guess_velocity(
            plume=plume,
            error_code=error_code,
            cloud_base=cloud_base,
            cloud_top=cloud_top,
            velocity_scale=velocity_scale,
            cloud_height=cloud_height,
            environment_temperature=forced_temperature_cloud,
            environment_vapor=forced_vapor,
            updraft_temperature=updraft_temperature,
            updraft_vapor=updraft_vapor,
            condensate=updraft_condensate,
            entrainment=entrainment,
            detrainment=detrainment,
            velocity=self._locals.velocity,
            mean_velocity=mean_velocity,
        )
        self._store_first_guess_velocity(
            plume=plume,
            velocity=self._locals.velocity,
            deep_velocity=deep_velocity,
            shallow_velocity=shallow_velocity,
            mid_velocity=mid_velocity,
        )
