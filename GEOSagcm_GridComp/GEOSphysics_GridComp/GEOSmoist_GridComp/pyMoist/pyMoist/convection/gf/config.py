from dataclasses import dataclass

from ndsl import ndsl_log
from ndsl.dsl.typing import Bool, Float, Int


@dataclass
class GFConfig:
    """GF interface resources and shared physics settings after resolving MAPL defaults.

    Resource defaults can depend on the vertical grid, compatibility flags,
    scheme selection, or the Moist timestep. Fields use the resource labels;
    plume suffixes DP, SH, and MD mean deep, shallow, and congestus.
    """

    DTIME: Float
    """Convection alarm interval [s]."""
    NUMBER_OF_TRACERS: Int
    """CNV tracer count, populated by the bridge before lazy GF initialization."""
    USE_PYMOIST_GF2020: Bool
    """Select the Python GF2020 implementation."""
    USE_GF2020: Int
    """Select GF2020 instead of the legacy GF scheme."""
    USE_CUP_2M_MOISTURE: Bool
    """Enable two-moment moisture in the convective plume."""
    ICE_FRACTION_POLYNOMIAL: Int
    """Select the temperature-dependent liquid/ice partitioning curve."""
    SH_MD_DP: Bool
    """Process shallow, mid, then deep plumes when true; otherwise shallow, deep, mid."""
    SIGMA_DX: Float
    """Reference grid spacing for the shared scale-dependence function [m]."""
    SIGMA_EXP: Float
    """Exponent for the shared scale-dependence function."""
    REPORT_GF_NEGATIVES: Bool
    """Report negative quantities after convection."""
    GF_ENV_SETTING: Int
    """Environmental state source: 0 = current, 1 = dynamics."""
    ZERO_DIFF_TAU: Int
    """Select legacy timescale defaults."""
    ZERO_DIFF_VGRID: Int
    """Select legacy vertical-grid defaults."""
    ZERO_DIFF_HEI_EDT: Int
    """Select legacy plume-height and evaporation defaults."""
    ZERO_DIFF_OTHER: Int
    """Select other legacy scheme defaults."""

    DEEP: Int
    SHALLOW: Int
    CONGESTUS: Int
    """Plume activation flags."""
    CLOSURE_DEEP: Int
    CLOSURE_SHALLOW: Int
    CLOSURE_CONGESTUS: Int
    """Closure choices for each plume."""
    ENTR_DP: Float
    ENTR_SH: Float
    ENTR_MD: Float
    """Plume entrainment rates [m^-1]."""
    USE_TRACER_TRANSP: Int
    """Tracer transport selector."""
    USE_TRACER_SCAVEN: Int
    """Tracer scavenging selector."""
    USE_SCALE_DEP: Int
    """Scale-dependent convection selector."""
    DICYCLE: Int
    """Diurnal-cycle closure selector."""
    C0_DEEP: Float
    C0_SHAL: Float
    C0_MID: Float
    """Plume autoconversion rates [m^-1]."""
    C0_ICE_EFF: Float
    """Ice-phase precipitation efficiency multiplier."""
    QRC_CRIT_OCN_DP: Float
    QRC_CRIT_OCN_MD: Float
    QRC_CRIT_LND_DP: Float
    QRC_CRIT_LND_MD: Float
    """Critical cloud-liquid mixing ratios for autoconversion [kg kg^-1]."""
    C1_DEEP: Float
    C1_SHAL: Float
    C1_MID: Float
    """Plume lateral detrainment parameters [m^-1]."""
    C1: Float
    """Legacy GF detrainment parameter [m^-1]."""
    QRC_CRIT: Float
    """Legacy GF critical cloud-liquid mixing ratio [kg kg^-1]."""

    GF_MIN_AREA: Float
    """Area threshold used to adjust the effective convection area [m^2]."""
    TAU_DEEP: Float
    TAU_MID: Float
    """Deep and congestus convective timescale bounds [s]."""
    BC_METH: Int
    """Plume boundary-condition method."""
    AVE_LAYER_DP: Float
    AVE_LAYER_SH: Float
    AVE_LAYER_MD: Float
    """Source-layer averaging depths [hPa]."""
    USE_FLUX_FORM: Int
    """Tracer transport flux-form selector."""
    USE_TRACER_EVAP: Int
    """Enable tracer release by evaporation."""
    ALP1: Float
    """Implicitness factor for cloud-fraction subsidence transport."""
    STOCH_TOP: Float
    STOCH_BOT: Float
    """Upper and lower bounds for stochastic convection."""
    STOCHASTIC_CNV: Bool
    """Enable stochastic convection."""
    USE_FCT: Int
    """Enable flux-corrected tracer transport."""
    SCLM_DEEP: Float
    """Multiplier for deep convective cloud fraction."""
    FIX_CNV_CLOUD: Bool
    """Enable the convective-cloud correction."""


# Recorded in v11.11.0/GF-Config.nc.
GF_TESTED_VALUES = {
    "USE_GF2020": {1},
    "USE_CUP_2M_MOISTURE": {False},
    "REPORT_GF_NEGATIVES": {False},
    "GF_ENV_SETTING": {1},
    "BC_METH": {1},
    "USE_SCALE_DEP": {1},
    "STOCHASTIC_CNV": {False},
}

GF_IMPLEMENTED_UNTESTED_VALUES = {
    "GF_ENV_SETTING": {0},
    "BC_METH": {0},
    "USE_SCALE_DEP": {0},
    "STOCHASTIC_CNV": {True},
}

GF_UNIMPLEMENTED_VALUES = {
    "USE_GF2020": {0},
    "USE_CUP_2M_MOISTURE": {True},
    "REPORT_GF_NEGATIVES": {True},
}


def check_config(config: GFConfig) -> None:
    """Report GF settings against the tested and implemented-value sets.

    Args:
        config: GF interface and shared scheme configuration.

    Raises:
        NotImplementedError: A requested value is not implemented.
    """
    unimplemented = []
    untested = []
    for name in GF_TESTED_VALUES:
        value = getattr(config, name)
        if value in GF_UNIMPLEMENTED_VALUES.get(name, ()):
            unimplemented.append(f"{name}={value}")
        elif value in GF_IMPLEMENTED_UNTESTED_VALUES.get(name, ()):
            untested.append(f"{name}={value}")
        elif value not in GF_TESTED_VALUES[name]:
            unimplemented.append(f"{name}={value} (unsupported value)")

    if untested:
        ndsl_log.warning(
            "Implemented GF configuration values not requested by "
            "v11.11.0/GF-Config.nc:\n  - " + "\n  - ".join(untested)
        )
    if unimplemented:
        raise NotImplementedError("Unsupported GF configuration:\n  - " + "\n  - ".join(unimplemented))
