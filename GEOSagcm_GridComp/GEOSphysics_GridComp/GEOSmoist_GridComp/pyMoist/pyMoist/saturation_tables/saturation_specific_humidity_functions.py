from ndsl.dsl.gt4py import float32, float64, floor, function, int32

from pyMoist.saturation_tables.constants import DEGSUBS, ERFAC, ESFAC, MAPL_TICE, MAX_MIXING_RATIO, TABLESIZE, TMAXTBL, TMINLQU, TMINTBL


@function
def mapl_saturation_specific_humidity_liquid_surface(esw, t, p, mapl_eqsat_real32, mapl_esfac64):
    """Reproduce MAPL_EQsat's default Starr table-based liquid saturation.

    Args:
        esw: Double-precision liquid saturation-pressure table [Pa].
        t: Temperature [K].
        p: Pressure [Pa].
        mapl_eqsat_real32: Whether to reproduce the REAL32 overload.
        mapl_esfac64: Double-precision ratio of molecular weights.

    Returns:
        Saturation specific humidity [kg kg-1].
    """
    # Keep shared temporaries double; explicitly round the REAL32 overload.
    position = float64(0.0)
    if mapl_eqsat_real32:
        position = float64(float32((float64(max(TMINLQU, min(t, TMAXTBL))) - float64(TMINTBL)) * DEGSUBS))
    else:
        position = (max(TMINLQU, min(t, TMAXTBL)) - float64(TMINTBL)) * DEGSUBS
    index = int(floor(position))
    if position > index:
        index += 1
    vapor_pressure = float64(0.0)
    if mapl_eqsat_real32:
        difference32 = float32(esw.A[index] - esw.A[max(index - 1, 0)])  # type: ignore
        distance32 = float32(float32(index) - float32(position))
        vapor_pressure = float64(float32(esw.A[index] - float64(float32(difference32 * distance32))))  # type: ignore
    else:
        difference = esw.A[index] - esw.A[max(index - 1, 0)]  # type: ignore
        vapor_pressure = esw.A[index] - difference * (index - position)  # type: ignore
    qsat = float64(0.0)
    if float64(p) > 2.0 * vapor_pressure:
        if mapl_eqsat_real32:
            factor32 = float32(1.0 - mapl_esfac64)
            denominator32 = float32(1.0 / float32(p - float32(factor32 * float32(vapor_pressure))))
            qsat = float64(float32(mapl_esfac64 * vapor_pressure * float64(denominator32)))
        else:
            factor = 1.0 - mapl_esfac64
            denominator = 1.0 / (p - factor * vapor_pressure)
            qsat = mapl_esfac64 * vapor_pressure * denominator
    else:
        qsat = 0.5
    return qsat


@function
def saturation_specific_humidity_frozen_surface(
    ese,
    frz,
    t,
    p=-999.0,
):
    """Computes saturation specific humidity over liquid water surface, using
    data from saturation pressure tables.

    Tables must be initialized before use.

    Args:
        ese (Float): saturation pressure table in Pascals, specifics unknown
        frz (Float): saturation pressure at reference temperature (273.16 K)
        t (Float): temperature in Kelvin
        p (Float, optional): pressure in Pascals. Defaults to -999.

    Returns:
        qsat (Float): saturation specific humidity
        dqsat (Float): derivative saturation specific humidity with respect to temperature
    """
    dqsat = 0.0
    if t <= TMINTBL:
        qsat = ese.A[0]  # type: ignore
        ddq = 0.0
    elif t >= MAPL_TICE:
        qsat = frz
        ddq = 0.0
    else:
        t = (t - TMINTBL) * DEGSUBS + 1.0
        t_integer = int(floor(t))
        ddq = ese.A[t_integer] - ese.A[t_integer - 1]  # type: ignore
        qsat = (t - t_integer) * ddq + ese.A[t_integer - 1]  # type: ignore

    if p > 0:
        # apply pressure correction
        if p > qsat:
            dd = ESFAC / (p - (1.0 - ESFAC) * qsat)
            qsat = qsat * dd
            dqsat = ddq * ERFAC * p * dd * dd
        else:
            qsat = MAX_MIXING_RATIO
            dqsat = 0.0
    else:
        dqsat = ddq

    return qsat, dqsat


@function
def saturation_specific_humidity_liquid_surface(
    esw,
    lqu,
    t,
    p=-999.0,
):
    """Computes saturation specific humidity over liquid water surface, using
    data from saturation pressure tables.

    Tables must be initialized before use.

    Arguments:
        esw (Float): saturation pressure table in Pascals, specifics unknown
        lqu (Float): saturation pressure at reference temperature (233.16 K)
        t (Float): temperature in Kelvin
        p (Float, optional): pressure in Pascals. Defaults to -999.

    Returns:
        qsat (Float): saturation specific humidity
        dqsat (Float): derivative saturation specific humidity with respect to temperature
    """
    dqsat = 0.0
    if t <= TMINLQU:
        qsat = lqu
        ddq = 0.0
    elif t >= TMAXTBL:
        TABLESIZE_MINUS_1: int32 = TABLESIZE - 1
        qsat = esw.A[TABLESIZE_MINUS_1]  # type: ignore
        ddq = 0.0
    else:
        t = (t - TMINTBL) * DEGSUBS + 1.0
        t_integer = int(floor(t))
        ddq = esw.A[t_integer] - esw.A[t_integer - 1]  # type: ignore
        qsat = (t - t_integer) * ddq + esw.A[t_integer - 1]  # type: ignore

    if p > 0:
        # apply pressure correction
        if p > qsat:
            dd = ESFAC / (p - (1.0 - ESFAC) * qsat)
            qsat = qsat * dd
            dqsat = ddq * ERFAC * p * dd * dd
        else:
            qsat = MAX_MIXING_RATIO
            dqsat = 0.0
    else:
        dqsat = ddq

    return qsat, dqsat


@function
def saturation_specific_humidity(t, p, esx, use_dqsat_order=False):
    """Compute saturation specific humidity and derivative saturation specific humidity
    with respect to temperature from saturation pressure tables.

    Tables must be initialized before use.

    Arguments:
        t (Float): temperature in Kelvin
        p (Float): pressure in Pascals
        esx (Float): saturation pressure table in Pascals, specifics unknown
        use_dqsat_order (bool): match GEOS_DQSAT's derivative evaluation order

    Returns:
        qsat (Float): saturation specific humidity
        dqsat (Float): derivative saturation specific humidity with respect to temperature
    """

    if t <= TMINTBL:
        t = TMINTBL
    elif t >= TMAXTBL - 0.001:
        t = TMAXTBL - 0.001

    t = (t - TMINTBL) * DEGSUBS + 1.0
    t_integer = int32(floor(t))
    IT_MINUS_1 = t_integer - 1

    dq = esx.A[t_integer] - esx.A[IT_MINUS_1]  # type: ignore
    qsat = (t - t_integer) * dq + esx.A[IT_MINUS_1]  # type: ignore

    if p <= qsat:
        qsat = MAX_MIXING_RATIO
        dqsat = 0.0
    else:
        dd = 1.0 / (p - (1.0 - ESFAC) * qsat)
        qsat = ESFAC * qsat * dd
        # Porting NOTE: Fortran has two different versions of the same function
        # which differ only in execution order/use of intermediate variables.
        # Conditional added to allow users to use the desired order.
        if use_dqsat_order:
            dqsat = (ESFAC * DEGSUBS) * dq * p * (dd * dd)
        else:
            dqsat = dq * DEGSUBS
            dqsat = ESFAC * dqsat * p * (dd * dd)

    return qsat, dqsat
