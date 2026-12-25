"""Single-moment updraft moisture and first-guess velocity calculations."""

from ndsl.dsl.gt4py import FORWARD, PARALLEL, K, computation, exp, interval, sqrt
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntFieldIJ

from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.core.shared import get_cloud_bc
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldIJPlume, FloatFieldPlume, IntFieldIJPlume
from pyMoist.shared.cloud_processes import ice_fraction


def initialize_updraft_moisture(
    plume: Int,
    error_code: IntFieldIJPlume,
    origin_level: IntFieldIJPlume,
    start_level: IntFieldIJ,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    vapor_cloud: FloatField,
    temperature_cloud: FloatField,
    vapor_excess: FloatFieldIJ,
    additive_buoyancy: FloatFieldIJ,
    source: FloatFieldIJ,
    subcloud_offset: FloatFieldIJ,
    vapor: FloatField,
    condensate: FloatFieldPlume,
    precipitation: FloatFieldPlume,
    condensate_before_rain: FloatField,
    temperature: FloatField,
    integrated_precipitation: FloatFieldIJPlume,
    condensate_integral: FloatFieldIJ,
    condensate_integral_h: FloatFieldIJ,
) -> None:
    """Initialize the Fortran light or full updraft-moisture calculation.

    Args:
        plume: Plume index.
        error_code: Input error code by column and plume.
        origin_level: Input zero-based source level by plume.
        start_level: Input zero-based initial cloud level.
        ocean_fraction: Input ocean fraction.
        pressure: Input model-level pressure [hPa].
        vapor_cloud: Input cloud-level environmental vapor [kg kg-1].
        temperature_cloud: Input current cloud-level temperature [K].
        vapor_excess: Input source vapor excess [kg kg-1].
        additive_buoyancy: Input source buoyancy [J kg-1].
        source: Output source-parcel water mixing ratio [kg kg-1].
        subcloud_offset: Output shallow subcloud mixing offset [kg kg-1].
        vapor: Output updraft total water before rainout [kg kg-1].
        condensate: Input/output retained condensate by plume [kg kg-1].
        precipitation: Input/output normalized precipitation by plume.
        condensate_before_rain: Output condensate before rainout [kg kg-1].
        temperature: Output updraft temperature [K].
        integrated_precipitation: Input/output integrated precipitation by plume.
        condensate_integral: Output height-integrated condensate.
        condensate_integral_h: Output secondary condensate integral.
    """
    from __externals__ import AVE_LAYER_DP, AVE_LAYER_MD, AVE_LAYER_SH, BC_METH, LIGHT, USE_LINEAR_SUBCL_MF, XLV, k_end

    with computation(FORWARD), interval(0, 1):
        layer_depth = AVE_LAYER_DP
        if plume == constants.SHALLOW:
            layer_depth = AVE_LAYER_SH
        elif plume == constants.MID:
            layer_depth = AVE_LAYER_MD
        integrated_precipitation[0, 0][plume] = 0.0
        condensate_integral = 0.0
        condensate_integral_h = 0.0
        source = 0.0
        subcloud_offset = 0.0
        if error_code[0, 0][plume] == 0:
            source = (
                get_cloud_bc(
                    vapor_cloud,
                    pressure,
                    vapor_cloud,
                    origin_level[0, 0][plume],
                    ocean_fraction,
                    BC_METH,
                    layer_depth,
                    k_end,
                    0.0,
                    False,
                )
                + vapor_excess
                + 0.5 * additive_buoyancy / XLV
            )
            if not LIGHT and plume == constants.SHALLOW and USE_LINEAR_SUBCL_MF == 1:
                sum_dp = 0.0
                sum_vapor = 0.0
                level = 0
                while level <= start_level:
                    dp = pressure.at(K=level + 1) - pressure.at(K=level)
                    sum_dp = sum_dp + dp
                    sum_vapor = sum_vapor + dp * vapor_cloud.at(K=level)
                    level += 1
                subcloud_offset = abs(source - sum_vapor / (sum_dp + 1.0e-12))

    with computation(PARALLEL), interval(0, -1):
        precipitation[0, 0, 0][plume] = 0.0
        condensate[0, 0, 0][plume] = 0.0
        condensate_before_rain = 0.0
        temperature = temperature_cloud
        vapor = vapor_cloud
        if error_code[0, 0][plume] == 0 and K <= start_level:
            vapor = source
            if not LIGHT and plume == constants.SHALLOW and USE_LINEAR_SUBCL_MF == 1:
                vapor = vapor_cloud + subcloud_offset


def integrate_updraft_moisture(
    plume: Int,
    error_code: IntFieldIJPlume,
    start_level: IntFieldIJ,
    cloud_top: IntFieldIJPlume,
    ocean_fraction: FloatFieldIJ,
    convection_fraction: FloatFieldIJ,
    surface_type: FloatFieldIJ,
    vapor_excess: FloatFieldIJ,
    cloud_height: FloatField,
    cloud_energy: FloatField,
    saturation_vapor: FloatField,
    gamma: FloatField,
    buoyancy: FloatField,
    environment_vapor: FloatField,
    mass_flux: FloatField,
    entrainment: FloatField,
    detrainment: FloatField,
    ccn: FloatField,
    vertical_velocity: FloatField,
    vapor: FloatField,
    condensate: FloatFieldPlume,
    precipitation: FloatFieldPlume,
    condensate_before_rain: FloatField,
    temperature: FloatField,
    integrated_precipitation: FloatFieldIJPlume,
    condensate_integral: FloatFieldIJ,
) -> None:
    """Integrate the light or full one-moment updraft moisture budget.

    Args:
        plume: Plume index.
        error_code: Input error codes by plume.
        start_level: Input zero-based initial cloud level.
        cloud_top: Input zero-based cloud top by plume.
        ocean_fraction: Input ocean fraction.
        convection_fraction: Input convective fraction.
        surface_type: Input surface category.
        vapor_excess: Input source vapor excess [kg kg-1].
        cloud_height: Input forced cloud-level height [m].
        cloud_energy: Input forced updraft moist static energy [J kg-1].
        saturation_vapor: Input forced cloud-level saturation mixing ratio [kg kg-1].
        gamma: Input forced cloud-level saturation derivative.
        buoyancy: Input forced buoyancy [J kg-1].
        environment_vapor: Input forced model-level vapor [kg kg-1].
        mass_flux: Input normalized forced updraft mass flux.
        entrainment: Input lateral updraft entrainment.
        detrainment: Input lateral updraft detrainment.
        ccn: Input cloud condensation nuclei concentration [cm-3].
        vertical_velocity: Input first-guess updraft velocity [m s-1].
        vapor: Input/output updraft total water [kg kg-1].
        condensate: Input/output retained condensate by plume [kg kg-1].
        precipitation: Input/output normalized precipitation by plume.
        condensate_before_rain: Input/output condensate before rainout [kg kg-1].
        temperature: Input/output updraft temperature [K].
        integrated_precipitation: Input/output integrated precipitation by plume.
        condensate_integral: Input/output height-integrated condensate.
    """
    from __externals__ import (
        AUTOCONV,
        C0_DEEP,
        C0_ICE_EFF,
        C0_MID,
        C0_SHAL,
        CP,
        FRAC_MODIS,
        GRAV,
        ICE_POLYNOMIAL,
        LIGHT,
        QRC_CRIT,
        QRC_CRIT_LND_DP,
        QRC_CRIT_LND_MD,
        QRC_CRIT_OCN_DP,
        QRC_CRIT_OCN_MD,
        XLV,
    )

    with computation(FORWARD), interval(1, None):
        conversion_rate = 0.0
        critical_land = 0.0
        critical_ocean = 0.0
        if plume == constants.DEEP:
            conversion_rate = C0_DEEP
            critical_land = QRC_CRIT_LND_DP
            critical_ocean = QRC_CRIT_OCN_DP
        elif plume == constants.SHALLOW:
            conversion_rate = C0_SHAL
            critical_land = QRC_CRIT
            critical_ocean = QRC_CRIT
        elif plume == constants.MID:
            conversion_rate = C0_MID
            critical_land = QRC_CRIT_LND_MD
            critical_ocean = QRC_CRIT_OCN_MD
        if error_code[0, 0][plume] == 0 and K > start_level and K <= cloud_top[0, 0][plume] + 1:
            dz = cloud_height - cloud_height[0, 0, -1]
            saturation = saturation_vapor + (1.0 / XLV) * (gamma / (1.0 + gamma)) * buoyancy
            denom = mass_flux[0, 0, -1] - 0.5 * detrainment[0, 0, -1] + entrainment[0, 0, -1]
            if denom > 0.0:
                vapor = (
                    vapor[0, 0, -1] * mass_flux[0, 0, -1] - 0.5 * detrainment[0, 0, -1] * vapor[0, 0, -1] + entrainment[0, 0, -1] * environment_vapor[0, 0, -1]
                ) / denom
                if K == start_level + 1:
                    vapor = vapor + vapor_excess * entrainment[0, 0, -1] / denom
                if not LIGHT:
                    condensate[0, 0, 0][plume] = (condensate[0, 0, -1][plume] * mass_flux[0, 0, -1] - 0.5 * detrainment[0, 0, -1] * condensate[0, 0, -1][plume]) / denom
            else:
                vapor = vapor[0, 0, -1]
                if not LIGHT:
                    condensate[0, 0, 0][plume] = condensate[0, 0, -1][plume]

            temperature = (1.0 / CP) * (cloud_energy - GRAV * cloud_height - XLV * saturation)
            condensate_before_rain = max(0.0, vapor - saturation)
            min_liquid = ocean_fraction * critical_ocean + (1.0 - ocean_fraction) * critical_land
            if LIGHT:
                cx0 = conversion_rate * dz
                if conversion_rate < 1.0e-6:
                    cx0 = 0.0
                condensate[0, 0, 0][plume] = condensate_before_rain / (1.0 + cx0)
                precipitation[0, 0, 0][plume] = cx0 * max(0.0, condensate[0, 0, 0][plume] - min_liquid) * mass_flux
            else:
                condensate[0, 0, 0][plume] = min(condensate_before_rain, condensate[0, 0, 0][plume])
                growth = max(0.0, vapor - saturation - condensate[0, 0, 0][plume]) / dz
                if conversion_rate < 1.0e-6:
                    condensate[0, 0, 0][plume] = condensate_before_rain
                    integrated_precipitation[0, 0][plume] = 0.0
                else:
                    if AUTOCONV == 2 or AUTOCONV == 3 or AUTOCONV == 4 or AUTOCONV == 5:
                        liquid_fraction = min(1.0, (max(0.0, temperature - 235.16) / (273.16 - 235.16)) ** 2)
                        if FRAC_MODIS == 1:
                            liquid_fraction = 1.0 - ice_fraction(temperature, convection_fraction, surface_type, ICE_POLYNOMIAL)
                    if AUTOCONV == 1:
                        cx0 = conversion_rate * dz
                        condensate[0, 0, 0][plume] = condensate_before_rain / (1.0 + cx0)
                        precipitation[0, 0, 0][plume] = cx0 * max(0.0, condensate[0, 0, 0][plume] - min_liquid) * mass_flux
                    elif AUTOCONV == 2:
                        cx0 = conversion_rate * (liquid_fraction + C0_ICE_EFF * (1.0 - liquid_fraction)) * dz
                        threshold = min_liquid * liquid_fraction + 3.0e-4 * (1.0 - liquid_fraction)
                        condensate[0, 0, 0][plume] = condensate_before_rain / (1.0 + cx0)
                        precipitation[0, 0, 0][plume] = cx0 * max(0.0, condensate[0, 0, 0][plume] - threshold) * mass_flux
                    elif AUTOCONV == 3:
                        ccn_eff = max(50.0, ccn)
                        threshold = min_liquid * max(0.5, min(4.0, (ccn_eff / 100.0) ** 0.4))
                        cx0 = conversion_rate * dz * liquid_fraction / (1.0 + 1.5 * (ccn_eff / 100.0))
                        condensate[0, 0, 0][plume] = condensate_before_rain / (1.0 + cx0)
                        precipitation[0, 0, 0][plume] = cx0 * max(0.0, condensate[0, 0, 0][plume] - threshold) * mass_flux
                    elif AUTOCONV == 4:
                        ccn_eff = max(50.0, ccn)
                        threshold = min_liquid * max(0.5, min(2.0, (ccn_eff / 100.0) ** 0.33))
                        threshold = min(max(threshold, 1.0e-5), 5.0e-3)
                        if condensate_before_rain <= threshold:
                            condensate[0, 0, 0][plume] = condensate_before_rain
                            precipitation[0, 0, 0][plume] = 0.0
                        else:
                            cbf = 1.0
                            if temperature < 268.16:
                                cbf = 1.0 + 0.5 * sqrt(min(max(268.16 - temperature, 0.0), 268.16 - 235.16))
                            velocity = min(max(vertical_velocity, 1.0), 15.0)
                            cx0 = conversion_rate * cbf * (liquid_fraction * 1.3 + (1.0 - liquid_fraction)) / (0.75 * velocity)
                            cx0 = cx0 * max(0.3, min(2.5, (ccn_eff / 100.0) ** (-0.5)))
                            cx0 = max(cx0 * (1.0 - exp(-((condensate_before_rain / threshold) ** 2))), 1.0e-6)
                            new_condensate = condensate_before_rain * exp(-cx0 * dz) + (growth / cx0) * (1.0 - exp(-cx0 * dz))
                            condensate[0, 0, 0][plume] = min(condensate_before_rain, new_condensate)
                            precipitation[0, 0, 0][plume] = (condensate_before_rain - condensate[0, 0, 0][plume]) * mass_flux
                    elif AUTOCONV == 5 or AUTOCONV == 6 or AUTOCONV == 7:
                        if condensate_before_rain <= min_liquid:
                            condensate[0, 0, 0][plume] = condensate_before_rain
                            precipitation[0, 0, 0][plume] = 0.0
                        elif AUTOCONV == 6:
                            cx0 = max(conversion_rate * dz, 1.0e-6)
                            condensate[0, 0, 0][plume] = condensate_before_rain * exp(-cx0)
                            precipitation[0, 0, 0][plume] = (condensate_before_rain - condensate[0, 0, 0][plume]) * mass_flux
                        else:
                            cx0 = conversion_rate
                            if AUTOCONV == 5:
                                cx0 = conversion_rate * (1.0 + 0.33 * liquid_fraction)
                            cx0 = max(cx0, 1.0e-6)
                            new_condensate = condensate_before_rain * exp(-cx0 * dz) + (growth / cx0) * (1.0 - exp(-cx0 * dz))
                            rain = max(0.0, condensate_before_rain - new_condensate)
                            condensate[0, 0, 0][plume] = condensate_before_rain - rain
                            precipitation[0, 0, 0][plume] = rain * mass_flux
                    integrated_precipitation[0, 0][plume] = integrated_precipitation[0, 0][plume] + precipitation[0, 0, 0][plume]
                condensate_integral = condensate_integral + condensate_before_rain * mass_flux * dz
            vapor = condensate[0, 0, 0][plume] + min(vapor, saturation)


def finalize_updraft_moisture(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    integrated_precipitation: FloatFieldIJPlume,
    condensate: FloatFieldPlume,
    vapor: FloatField,
) -> None:
    """Restore updraft vapor and report negative integrated precipitation.

    Args:
        plume: Plume index.
        error_code: Input/output plume error code.
        cloud_top: Input zero-based cloud top by plume.
        integrated_precipitation: Input normalized integrated precipitation.
        condensate: Input retained condensate [kg kg-1].
        vapor: Input total water; output vapor [kg kg-1].
    """
    from __externals__ import LIGHT

    with computation(FORWARD), interval(0, 1):
        if not LIGHT and error_code[0, 0][plume] == 0 and integrated_precipitation[0, 0][plume] < 0.0:
            error_code[0, 0][plume] = 66
    with computation(PARALLEL), interval(...):
        if error_code[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume] + 1:
            vapor = vapor - condensate[0, 0, 0][plume]


def first_guess_velocity(
    plume: Int,
    error_code: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    velocity_scale: FloatFieldIJ,
    cloud_height: FloatField,
    environment_temperature: FloatField,
    environment_vapor: FloatField,
    updraft_temperature: FloatField,
    updraft_vapor: FloatField,
    condensate: FloatFieldPlume,
    entrainment: FloatFieldPlume,
    detrainment: FloatField,
    velocity: FloatField,
    mean_velocity: FloatFieldIJ,
) -> None:
    """Calculate the light-moisture first-guess velocity from ``cup_up_vvel``.

    Args:
        plume: Plume index.
        error_code: Input plume error code.
        cloud_base: Input zero-based cloud base.
        cloud_top: Input zero-based cloud top.
        velocity_scale: Input boundary-layer velocity scale [m s-1].
        cloud_height: Input forced cloud-level height [m].
        environment_temperature: Input forced cloud-level temperature [K].
        environment_vapor: Input forced model-level vapor [kg kg-1].
        updraft_temperature: Input light updraft temperature [K].
        updraft_vapor: Input light updraft vapor [kg kg-1].
        condensate: Input light retained condensate [kg kg-1].
        entrainment: Input updraft entrainment rate [m-1].
        detrainment: Input updraft detrainment rate [m-1].
        velocity: Output first-guess velocity profile [m s-1].
        mean_velocity: Output height-weighted mean velocity [m s-1].
    """
    from __externals__ import GRAV, ZERO_DIFF_VVEL

    with computation(PARALLEL), interval(...):
        velocity = 0.0
        if ZERO_DIFF_VVEL == 1 and error_code[0, 0][plume] == 0 and K <= cloud_base[0, 0][plume]:
            velocity = max(1.0, velocity_scale**2)

    with computation(FORWARD), interval(1, None):
        if ZERO_DIFF_VVEL == 1 and error_code[0, 0][plume] == 0:
            if K > cloud_base[0, 0][plume] and K <= cloud_top[0, 0][plume] + 1:
                dz = cloud_height - cloud_height[0, 0, -1]
                env_virtual = 0.5 * (
                    environment_temperature[0, 0, -1] * (1.0 + (environment_vapor[0, 0, -1] / 0.622) / (1.0 + environment_vapor[0, 0, -1]))
                    + environment_temperature * (1.0 + (environment_vapor / 0.622) / (1.0 + environment_vapor))
                )
                plume_virtual = 0.5 * (
                    updraft_temperature[0, 0, -1] * (1.0 + (updraft_vapor[0, 0, -1] / 0.622) / (1.0 + updraft_vapor[0, 0, -1]))
                    + updraft_temperature * (1.0 + (updraft_vapor / 0.622) / (1.0 + updraft_vapor))
                )
                buoyancy = GRAV * ((plume_virtual - env_virtual) / env_virtual - 0.5 * 0.50 * (condensate[0, 0, 0][plume] + condensate[0, 0, -1][plume]))
                dw1 = (2.0 / (2.0 * (1.0 + 0.5))) * buoyancy * dz
                mixing = max(entrainment[0, 0, -1][plume], detrainment[0, 0, -1]) * dz
                dw2 = velocity[0, 0, -1] - 2.0 * mixing * velocity[0, 0, -1]
                velocity = (dw1 + dw2) / (1.0 + mixing)
                if velocity < 0.0:
                    velocity = 0.5 * velocity[0, 0, -1]

    with computation(FORWARD), interval(0, 1):
        if ZERO_DIFF_VVEL == 1 and error_code[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume] - 2:
            velocity = (velocity + velocity[0, 0, 1]) / (1.0e-16 + 2.0)
    with computation(FORWARD), interval(1, -1):
        if ZERO_DIFF_VVEL == 1 and error_code[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume] - 2:
            velocity = (velocity[0, 0, -1] + velocity + velocity[0, 0, 1]) / (1.0e-16 + 3.0)

    with computation(PARALLEL), interval(...):
        if ZERO_DIFF_VVEL == 1 and error_code[0, 0][plume] == 0:
            velocity = max(1.0, min(sqrt(max(0.1, velocity)), 20.0))
            if K > cloud_top[0, 0][plume]:
                velocity = 0.1

    with computation(FORWARD), interval(0, 1):
        mean_velocity = 0.0
    with computation(FORWARD), interval(0, -1):
        if error_code[0, 0][plume] == 0 and K >= cloud_base[0, 0][plume] and K <= cloud_top[0, 0][plume]:
            mean_velocity = mean_velocity + velocity * (cloud_height[0, 0, 1] - cloud_height)
    with computation(FORWARD), interval(0, 1):
        if error_code[0, 0][plume] == 0:
            mean_velocity = mean_velocity / (cloud_height.at(K=cloud_top[0, 0][plume] + 1) - cloud_height.at(K=cloud_base[0, 0][plume]) + 1.0e-16)
            if ZERO_DIFF_VVEL == 1:
                mean_velocity = max(1.0, mean_velocity)
            else:
                mean_velocity = max(0.3, mean_velocity)


def store_first_guess_velocity(
    plume: Int,
    velocity: FloatField,
    deep_velocity: FloatField,
    shallow_velocity: FloatField,
    mid_velocity: FloatField,
) -> None:
    """Store the velocity in the selected plume's output profile.

    Args:
        plume: Plume index.
        velocity: Input first-guess velocity [m s-1].
        deep_velocity: Input/output deep-plume velocity [m s-1].
        shallow_velocity: Input/output shallow-plume velocity [m s-1].
        mid_velocity: Input/output mid-plume velocity [m s-1].
    """
    with computation(PARALLEL), interval(...):
        if plume == constants.DEEP:
            deep_velocity = velocity
        elif plume == constants.SHALLOW:
            shallow_velocity = velocity
        else:
            mid_velocity = velocity
