"""Operations shared by the GF2020 plume core sections."""

from ndsl.dsl.gt4py import BACKWARD, FORWARD, PARALLEL, K, computation, exp, function, interval, log
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntFieldIJ

from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import IntFieldIJPlume
from pyMoist.shared.cloud_processes import ice_fraction


def mass_flux_peak(
    mass_flux: FloatField,
    peak: IntFieldIJ,
    maximum: FloatFieldIJ,
) -> None:
    """Find the first maximum of the complete mass-flux column.

    Args:
        mass_flux: Input mass-flux profile.
        peak: Output zero-based first maximum index.
        maximum: Output maximum value.
    """
    from __externals__ import k_end

    with computation(FORWARD), interval(0, 1):
        peak = 0
        maximum = mass_flux.at(K=0)
        level = 1
        while level <= k_end:
            if mass_flux.at(K=level) > maximum:
                maximum = mass_flux.at(K=level)
                peak = level
            level = level + 1


@function
def fract_liq_f(temperature: Float, convection_fraction: Float, surface_type: Float, frac_modis: Int, ice_polynomial: Int) -> Float:
    """Calculate the condensate liquid fraction as in Fortran ``fract_liq_f``.

    Args:
        temperature: Temperature [K].
        convection_fraction: Convective cloud fraction.
        surface_type: Surface category.
        frac_modis: Selector for the macrophysics ice-fraction curve.
        ice_polynomial: Ice-fraction parameterization selector.

    Returns:
        Liquid fraction of condensate.
    """
    fraction = min(1.0, (max(0.0, temperature - 235.16) / (273.16 - 235.16)) ** 2)
    if frac_modis == 1:
        fraction = 1.0 - ice_fraction(temperature, convection_fraction, surface_type, ice_polynomial)
    return fraction


@function
def mass_flux_beta_alpha(ratio: Float, beta: Float) -> Float:
    """Calculate the beta-PDF shape parameter used by ``get_zu_zd_pdf``.

    Args:
        ratio: Normalized level of the PDF maximum.
        beta: Second beta-PDF shape parameter.

    Returns:
        First beta-PDF shape parameter.
    """
    return 1.0 + (beta - 1.0) * ratio / (1.0 - ratio)


@function
def mass_flux_beta_pdf(ratio: Float, alpha: Float, beta: Float) -> Float:
    """Evaluate the unnormalized beta PDF used by ``get_zu_zd_pdf``.

    Args:
        ratio: Normalized vertical level.
        alpha: First beta-PDF shape parameter.
        beta: Second beta-PDF shape parameter.

    Returns:
        Unnormalized mass flux.
    """
    return ratio ** (alpha - 1.0) * (1.0 - ratio) ** (beta - 1.0)


@function
def cloud_buoyancy(
    lcl: Int,
    cloud_top: Int,
    cloud_energy: Float,
    environment_energy: Float,
    saturated_energy: Float,
) -> Float:
    """Calculate updraft energy excess at the current cloud level.

    Args:
        lcl: Zero-based lifting-condensation level.
        cloud_top: Zero-based cloud top.
        cloud_energy: Updraft energy [J kg-1].
        environment_energy: Environmental energy [J kg-1].
        saturated_energy: Saturated environmental energy [J kg-1].

    Returns:
        Updraft energy excess [J kg-1], or zero above the cloud top.
    """
    result = 0.0
    if K <= lcl:
        result = cloud_energy - environment_energy
    elif K <= cloud_top + 1:
        result = cloud_energy - saturated_energy
    return result


@function
def cloud_work(
    height: FloatField,
    mass_flux: FloatField,
    buoyancy: FloatField,
    moisture_gamma: FloatField,
    temperature: FloatField,
    first_level: Int,
    end_level: Int,
    gravity: Float,
    heat_capacity: Float,
) -> Float:
    """Integrate cloud work over levels from first_level up to end_level.

    Args:
        height: Cloud-level height [m].
        mass_flux: Normalized updraft mass flux.
        buoyancy: Updraft energy excess [J kg-1].
        moisture_gamma: Cloud-level thermodynamic coefficient. The name avoids
            GT4Py's ``gamma`` builtin during function inlining.
        temperature: Cloud-level temperature [K].
        first_level: First zero-based integration level.
        end_level: Exclusive zero-based integration level.
        gravity: Gravitational acceleration [m s-2].
        heat_capacity: Specific heat capacity [J kg-1 K-1].

    Returns:
        Integrated cloud work [J kg-1].
    """
    result = 0.0
    level = first_level
    while level < end_level:
        dz = height.at(K=level + 1) - height.at(K=level)
        first = mass_flux.at(K=level) * (gravity / (heat_capacity * temperature.at(K=level))) * buoyancy.at(K=level) / (1.0 + moisture_gamma.at(K=level))
        second = (
            mass_flux.at(K=level + 1)
            * (gravity / (heat_capacity * temperature.at(K=level + 1)))
            * buoyancy.at(K=level + 1)
            / (1.0 + moisture_gamma.at(K=level + 1))
        )
        result += 0.5 * (first + second) * dz
        level += 1
    return result


def tridiag(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    lower: FloatField,
    diagonal: FloatField,
    upper: FloatField,
    factor: FloatField,
    rhs: FloatField,
) -> None:
    """Solve a column tridiagonal system as in Fortran ``tridiag``.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        cloud_top: Inclusive zero-based last system level by plume.
        lower: Input lower diagonal.
        diagonal: Input main diagonal.
        upper: Input upper diagonal.
        factor: Output forward-elimination scratch.
        rhs: Input right-hand side; overwritten by the solution.
    """
    with computation(FORWARD), interval(0, 1):
        if error[0, 0][plume] == 0:
            factor = 0.0
            if cloud_top[0, 0][plume] > 0:
                factor = -upper / diagonal
            rhs = rhs / diagonal
    with computation(FORWARD), interval(1, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            inverse = 1.0 / (diagonal + lower * factor[0, 0, -1])
            factor = 0.0
            if K < cloud_top[0, 0][plume]:
                factor = -upper * inverse
            rhs = inverse * (rhs - lower * rhs[0, 0, -1])
    with computation(BACKWARD), interval(0, -1):
        if error[0, 0][plume] == 0 and K < cloud_top[0, 0][plume]:
            rhs = rhs + factor * rhs[0, 0, 1]


@function
def get_delmix_offset(pressure: FloatField, environment: FloatField, initial_value: Float, last_level: Int) -> Float:
    """Calculate the offset used by Fortran ``get_delmix``.

    Args:
        pressure: Model-level pressure [hPa].
        environment: Cloud-level environmental profile.
        initial_value: Updraft value at the first level.
        last_level: Inclusive zero-based subcloud upper level.

    Returns:
        Absolute offset from the pressure-weighted environmental average.
    """
    pressure_sum = 0.0
    weighted_sum = 0.0
    level = 0
    while level <= last_level:
        dp = pressure.at(K=level + 1) - pressure.at(K=level)
        pressure_sum = pressure_sum + dp
        weighted_sum = weighted_sum + dp * environment.at(K=level)
        level += 1
    return abs(initial_value - weighted_sum / (pressure_sum + 1.0e-12))


@function
def get_cloud_bc(
    field: FloatField,
    pressure: FloatField,
    perturbation: FloatField,
    origin: Int,
    ocean_fraction: Float,
    method: Int,
    layer_depth: Float,
    last_level: Int,
    additive: Float,
    use_perturbation: bool,
) -> Float:
    """Average a source-parcel field as in Fortran ``get_cloud_bc``.

    Args:
        field: Input bottom-to-top cloud-level profile.
        pressure: Input model-level pressure [hPa].
        perturbation: Input temperature perturbation profile [K].
        origin: Zero-based source level.
        ocean_fraction: Input ocean fraction.
        method: Boundary-condition method, 0 or 1.
        layer_depth: Plume-specific source-layer depth [hPa].
        last_level: Last allocated zero-based level, one above ``ktf``.
        additive: Additive source-parcel perturbation.
        use_perturbation: Whether the optional temperature profile is present.

    Returns:
        Source-layer average including applicable perturbations.
    """
    frac_ave_layer_ocean = 0.3
    result = 0.0
    if method == 0:
        count = min(origin + 1, 3)
        level = 0
        while level < count:
            result = result + field.at(K=origin - level)
            level += 1
        result = result / count
    elif method == 1:
        effective_fraction = (1.0 - ocean_fraction) + ocean_fraction * frac_ave_layer_ocean
        average_layer = layer_depth * effective_fraction
        p_origin = pressure.at(K=origin)
        target_begin = p_origin + 0.5 * average_layer
        target_end = p_origin - 0.5 * average_layer
        begin = 0
        end = 0
        level = 1
        while level <= last_level - 1:
            if abs(pressure.at(K=level) - target_begin) < abs(pressure.at(K=begin) - target_begin):
                begin = level
            if abs(pressure.at(K=level) - target_end) < abs(pressure.at(K=end) - target_end):
                end = level
            level += 1
        if begin >= end:
            result = field.at(K=origin)
            last_in_layer = begin
        else:
            dp_layer = 1.0e-6
            level = begin
            searching = True
            while level <= last_level - 1 and searching:
                dp = -(pressure.at(K=level + 1) - pressure.at(K=level))
                if dp_layer + dp <= average_layer:
                    dp_layer = dp_layer + dp
                    result = result + field.at(K=level) * dp
                    level += 1
                else:
                    dp = average_layer - dp_layer
                    dp_layer = dp_layer + dp
                    result = result + field.at(K=level) * dp
                    searching = False
            result = result / dp_layer
            last_in_layer = max(begin, level)
        if use_perturbation:
            maximum = perturbation.at(K=begin)
            level = begin + 1
            while level <= last_in_layer:
                maximum = max(maximum, perturbation.at(K=level))
                level += 1
            result = result + constants.CP * maximum
    return result + additive


def source_moist_static_energy(
    plume: Int,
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
        hkb: Input/output current source-parcel energy [J kg-1]; unchanged in error columns.
        hkbo: Input/output forced source-parcel energy [J kg-1]; unchanged in error columns.
    """
    from __externals__ import AVE_LAYER_DP, AVE_LAYER_MD, AVE_LAYER_SH, BC_METH, CP, XLV, k_end

    with computation(FORWARD), interval(0, 1):
        layer_depth = AVE_LAYER_DP
        if plume == constants.SHALLOW:
            layer_depth = AVE_LAYER_SH
        elif plume == constants.MID:
            layer_depth = AVE_LAYER_MD
        if error_code[0, 0][plume] == 0:
            origin = origin_level[0, 0][plume]
            additive = (XLV * vapor_excess + CP * temperature_excess) + additive_buoyancy
            hkb = get_cloud_bc(moist_static_energy, pressure, temperature_perturbation, origin, ocean_fraction, BC_METH, layer_depth, k_end, additive, True)
            hkbo = get_cloud_bc(forced_moist_static_energy, pressure, temperature_perturbation, origin, ocean_fraction, BC_METH, layer_depth, k_end, additive, True)


@function
def _satvap(temperature: Float) -> Float:
    """Calculate saturation vapor pressure in hPa, as in Fortran ``satvap``.

    Args:
        temperature: Temperature [K].

    Returns:
        Saturation vapor pressure [hPa].
    """
    if temperature - 273.155 < -20.0:
        toot = 273.16 / temperature
        toto = 1.0 / toot
        eilog = -9.09718 * (toot - 1.0) - 3.56654 * (log(toot) / log(10.0)) + 0.876793 * (1.0 - toto) + log(6.1071) / log(10.0)
        result = 10.0**eilog
    else:
        tsot = 373.16 / temperature
        ewlog = -7.90298 * (tsot - 1.0) + 5.02808 * (log(tsot) / log(10.0))
        ewlog2 = ewlog - 1.3816e-7 * (10.0 ** (11.344 * (1.0 - 1.0 / tsot)) - 1.0)
        ewlog3 = ewlog2 + 0.0081328 * (10.0 ** (-3.49149 * (tsot - 1.0)) - 1.0)
        ewlog4 = ewlog3 + log(1013.246) / log(10.0)
        result = 10.0**ewlog4
    return result


@function
def _satur_spec_hum(temperature: Float, pressure: Float) -> Float:
    """Calculate mixed-phase saturation specific humidity.

    Args:
        temperature: Temperature [K].
        pressure: Pressure [hPa].

    Returns:
        Saturation specific humidity [kg kg-1].
    """
    rd = 287.06
    rv = 461.52
    rtt = 273.16
    retv = rv / rd - 1.0
    r2es = 611.21 * rd / rv
    rtice = rtt - 23.0
    alpha = min(1.0, ((max(rtice, min(rtt, temperature)) - rtice) * (1.0 / (rtt - rtice))) ** 2)
    e = r2es * (alpha * exp(17.502 * (temperature - rtt) / (temperature - 32.19)) + (1.0 - alpha) * exp(22.587 * (temperature - rtt) / (temperature + 0.7)))
    qsat = e / (100.0 * pressure)
    if 1.0 - retv * qsat > 0.0:
        result = qsat * (1.0 / (1.0 - retv * qsat))
    else:
        result = constants.MAX_QSAT
    return result


@function
def _get_interp(q_old: Float, t_old: Float, pressure: Float) -> tuple[Float, Float]:
    """Apply the two mixed-phase adjustment iterations in ``get_interp``.

    Args:
        q_old: Initial saturation mixing ratio [kg kg-1].
        t_old: Initial temperature [K].
        pressure: Cloud-level pressure [hPa].

    Returns:
        Adjusted saturation mixing ratio [kg kg-1] and temperature [K].
    """
    rd = 287.06
    rv = 461.52
    rcpd = 1004.71
    rtt = 273.16
    rlvtt = 2.5008e6
    rlstt = 2.8345e6
    retv = rv / rd - 1.0
    r2es = 611.21 * rd / rv
    r5alvcp = 17.502 * (rtt - 32.19) * rlvtt / rcpd
    r5alscp = 22.587 * (rtt + 0.7) * rlstt / rcpd
    rtice = rtt - 23.0
    pt = t_old
    pq = q_old
    zqp = 1.0 / (pressure * 100.0)
    iteration = 0
    while iteration < 2:
        ptare = pt
        alpha = min(1.0, ((max(rtice, min(rtt, ptare)) - rtice) * (1.0 / (rtt - rtice))) ** 2)
        e = r2es * (alpha * exp(17.502 * (ptare - rtt) / (ptare - 32.19)) + (1.0 - alpha) * exp(22.587 * (ptare - rtt) / (ptare + 0.7)))
        zqsat = min(constants.MAX_QSAT, e * zqp)
        zcor = 1.0 / (1.0 - retv * zqsat)
        zqsat = zqsat * zcor
        derivative = alpha * r5alvcp * (1.0 / (ptare - 32.19) ** 2) + (1.0 - alpha) * r5alscp * (1.0 / (ptare + 0.7) ** 2)
        condensate = (pq - zqsat) / (1.0 + zqsat * zcor * derivative)
        latent = alpha * (rlvtt / rcpd) + (1.0 - alpha) * (rlstt / rcpd)
        pt = pt + latent * condensate
        pq = pq - condensate
        iteration += 1
    return pq, pt


def cup_env(
    plume: Int,
    error_code: IntFieldIJPlume,
    temperature: FloatField,
    vapor: FloatField,
    pressure: FloatField,
    height: FloatField,
    qes: FloatField,
    he: FloatField,
    hes: FloatField,
) -> None:
    """Translate ``cup_env`` for its fixed-height (``itest=-1``) calls.

    Args:
        plume: Plume index.
        error_code: Input column error codes, indexed by plume.
        temperature: Input environmental temperature [K].
        vapor: Input environmental vapor mixing ratio [kg kg-1].
        pressure: Input pressure [hPa].
        height: Input model-level height [m].
        qes: Output saturation mixing ratio [kg kg-1].
        he: Output moist static energy [J kg-1].
        hes: Output saturated moist static energy [J kg-1].
    """
    from __externals__ import CP, GRAV, MAX_QSAT, SATUR_CALC, XLV

    with computation(PARALLEL), interval(...):
        qes = 0.0
        he = 0.0
        hes = 0.0
    with computation(PARALLEL), interval(0, -1):
        if error_code[0, 0][plume] == 0:
            if SATUR_CALC == 0:
                e = _satvap(temperature)
                qes = 0.622 * e / max(1.0e-8, pressure - e)
                qes = max(1.0e-8, qes)
                qes = min(MAX_QSAT, qes)
            else:
                qes = min(MAX_QSAT, max(1.0e-8, _satur_spec_hum(temperature, pressure)))
            qes = max(qes, vapor)
            he = GRAV * height + CP * temperature + XLV * vapor
            hes = GRAV * height + CP * temperature + XLV * qes
            if he >= hes:
                he = hes


def cup_env_clev(
    plume: Int,
    error_code: IntFieldIJPlume,
    temperature: FloatField,
    qes: FloatField,
    vapor: FloatField,
    he: FloatField,
    hes: FloatField,
    height: FloatField,
    pressure: FloatField,
    u: FloatField,
    v: FloatField,
    surface_pressure: FloatFieldIJ,
    topography: FloatFieldIJ,
    qes_cup: FloatField,
    q_cup: FloatField,
    he_cup: FloatField,
    hes_cup: FloatField,
    z_cup: FloatField,
    p_cup: FloatField,
    gamma_cup: FloatField,
    t_cup: FloatField,
    u_cup: FloatField,
    v_cup: FloatField,
) -> None:
    """Interpolate environmental profiles onto GF2020 cloud levels.

    The last allocated level lies above Fortran ``ktf`` and is reset to zero.

    Args:
        plume: Plume index.
        error_code: Input per-plume column error codes.
        temperature: Input model-level temperature [K].
        qes: Input model-level saturation mixing ratio [kg kg-1].
        vapor: Input model-level vapor mixing ratio [kg kg-1].
        he: Input model-level moist static energy [J kg-1].
        hes: Input model-level saturation moist static energy [J kg-1].
        height: Input model-level height [m].
        pressure: Input model-level pressure [hPa].
        u: Input model-level zonal wind [m s-1].
        v: Input model-level meridional wind [m s-1].
        surface_pressure: Input surface pressure [hPa].
        topography: Input surface elevation [m].
        qes_cup: Output cloud-level saturation mixing ratio [kg kg-1].
        q_cup: Output cloud-level vapor mixing ratio [kg kg-1].
        he_cup: Output cloud-level moist static energy [J kg-1].
        hes_cup: Output cloud-level saturation moist static energy [J kg-1].
        z_cup: Output cloud-level height [m].
        p_cup: Output cloud-level pressure [hPa].
        gamma_cup: Output cloud-level thermodynamic coefficient.
        t_cup: Output cloud-level temperature [K].
        u_cup: Output cloud-level zonal wind [m s-1].
        v_cup: Output cloud-level meridional wind [m s-1].
    """
    from __externals__ import CLEV_GRID, CP, GRAV, MAX_QSAT, XLV

    with computation(PARALLEL), interval(...):
        rv = 461.0
        qes_cup = 0.0
        q_cup = 0.0
        he_cup = 0.0
        hes_cup = 0.0
        z_cup = 0.0
        p_cup = 0.0
        gamma_cup = 0.0
        t_cup = 0.0
        u_cup = 0.0
        v_cup = 0.0

    with computation(FORWARD), interval(0, 1):
        if error_code[0, 0][plume] == 0:
            z_cup = topography
            p_cup = surface_pressure
            if CLEV_GRID == 2:
                qes_cup = qes
                q_cup = vapor
                t_cup = temperature
                hes_cup = GRAV * topography + CP * temperature + XLV * qes
                he_cup = GRAV * topography + CP * temperature + XLV * vapor
                gamma_cup = (XLV / CP) * (XLV / (rv * t_cup * t_cup)) * qes_cup
                u_cup = u
                v_cup = v
            elif CLEV_GRID == 1:
                qes_cup = qes
                q_cup = vapor
                t_cup = (CP * temperature + GRAV * height - GRAV * z_cup) / CP
                hes_cup = GRAV * z_cup + CP * t_cup + XLV * qes_cup
                he_cup = GRAV * z_cup + CP * t_cup + XLV * q_cup
                gamma_cup = (XLV / CP) * (XLV / (rv * t_cup * t_cup)) * qes_cup
                u_cup = u
                v_cup = v

    with computation(FORWARD), interval(1, -1):
        if error_code[0, 0][plume] == 0:
            if CLEV_GRID == 0:
                p_cup = 2.0 * pressure[0, 0, -1] - p_cup[0, 0, -1]
                z_cup = 2.0 * height[0, 0, -1] - z_cup[0, 0, -1]
            elif CLEV_GRID == 2:
                qes_cup = 0.5 * (qes[0, 0, -1] + qes)
                q_cup = 0.5 * (vapor[0, 0, -1] + vapor)
                hes_cup = 0.5 * (hes[0, 0, -1] + hes)
                he_cup = min(0.5 * (he[0, 0, -1] + he), hes_cup)
                z_cup = 0.5 * (height[0, 0, -1] + height)
                p_cup = 0.5 * (pressure[0, 0, -1] + pressure)
                t_cup = 0.5 * (temperature[0, 0, -1] + temperature)
                gamma_cup = (XLV / CP) * (XLV / (rv * t_cup * t_cup)) * qes_cup
                u_cup = 0.5 * (u[0, 0, -1] + u)
                v_cup = 0.5 * (v[0, 0, -1] + v)
            elif CLEV_GRID == 1:
                qes_cup = qes
                q_cup = vapor
                p_cup = 0.5 * (pressure[0, 0, -1] + pressure)
                z_cup = 0.5 * (height[0, 0, -1] + height)
                t_cup = (max(CP * temperature[0, 0, -1] + GRAV * height[0, 0, -1], CP * temperature + GRAV * height) - GRAV * z_cup) / CP
                if qes < MAX_QSAT:
                    qes_cup, t_cup = _get_interp(qes_cup, t_cup, p_cup)
                q_cup = max(min(vapor, qes) + qes_cup - qes, 0.0)

    with computation(PARALLEL), interval(1, -1):
        if error_code[0, 0][plume] == 0 and CLEV_GRID == 0:
            p1 = abs((pressure - p_cup) / (pressure - pressure[0, 0, -1]))
            p2 = abs((p_cup - pressure[0, 0, -1]) / (pressure - pressure[0, 0, -1]))
            t_cup = p1 * temperature[0, 0, -1] + p2 * temperature
            u_cup = p1 * u[0, 0, -1] + p2 * u
            v_cup = p1 * v[0, 0, -1] + p2 * v
            q_cup = p1 * vapor[0, 0, -1] + p2 * vapor
            he_cup = p1 * he[0, 0, -1] + p2 * he
            qes_cup = p1 * qes[0, 0, -1] + p2 * qes
            hes_cup = p1 * hes[0, 0, -1] + p2 * hes
            he_cup = min(he_cup, hes_cup)
            gamma_cup = (XLV / CP) * (XLV / (rv * t_cup * t_cup)) * qes_cup

    with computation(BACKWARD), interval(0, 1):
        if error_code[0, 0][plume] == 0 and CLEV_GRID == 0:
            p1 = abs(pressure - p_cup)
            p2 = abs(p_cup[0, 0, 1] - p_cup)
            ct1 = (p1 + p2) / p2
            ct2 = p1 / p2
            t_cup = ct1 * temperature - ct2 * t_cup[0, 0, 1]
            q_cup = ct1 * vapor - ct2 * q_cup[0, 0, 1]
            u_cup = ct1 * u - ct2 * u_cup[0, 0, 1]
            v_cup = ct1 * v - ct2 * v_cup[0, 0, 1]
            qes_cup = ct1 * qes - ct2 * qes_cup[0, 0, 1]
            hes_cup = GRAV * z_cup + CP * t_cup + XLV * qes_cup
            he_cup = min(GRAV * z_cup + CP * t_cup + XLV * q_cup, hes_cup)
            gamma_cup = (XLV / CP) * (XLV / (rv * t_cup * t_cup)) * qes_cup

    with computation(BACKWARD), interval(1, -1):
        if error_code[0, 0][plume] == 0 and CLEV_GRID == 1:
            p1 = max(CP * t_cup + GRAV * z_cup, CP * t_cup[0, 0, -1] + GRAV * z_cup[0, 0, -1])
            t_cup = (p1 - GRAV * z_cup) / CP
            hes_cup = CP * t_cup + XLV * qes_cup + GRAV * z_cup
            he_cup = min(CP * t_cup + XLV * q_cup + GRAV * z_cup, hes_cup)
            gamma_cup = (XLV / CP) * (XLV / (rv * t_cup * t_cup)) * qes_cup
            u_cup = u
            v_cup = v
