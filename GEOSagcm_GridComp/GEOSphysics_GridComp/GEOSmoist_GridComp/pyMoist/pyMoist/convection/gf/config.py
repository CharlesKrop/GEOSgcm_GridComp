from dataclasses import dataclass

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
    CONVECTION_TRACER: Int
    """Enable the diagnostic convection tracer."""
    USE_PYMOIST_GF2020: Bool
    """Select the Python GF2020 implementation."""
    USE_GF2020: Int
    """Select GF2020 instead of the legacy GF scheme."""
    USE_CUP_2M_MOISTURE: Bool
    """Enable two-moment moisture in the convective plume."""
    ICE_FRACTION_POLYNOMIAL: Int
    """Select the temperature-dependent liquid/ice partitioning curve."""
    REPORT_GF_NEGATIVES: Bool
    """Report negative quantities after convection."""
    GF_ENV_SETTING: str
    """Environmental state source: CURRENT or DYNAMICS."""
    ZERO_DIFF_LAND: Int
    """Select legacy land treatment."""
    ZERO_DIFF_VVEL: Int
    """Select legacy vertical-velocity treatment."""
    ZERO_DIFF_ENTR: Int
    """Select legacy entrainment defaults."""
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
    MIN_ENTR_RATE: Float
    """Minimum entrainment rate [m^-1]."""
    USE_TRACER_TRANSP: Int
    """Tracer transport selector."""
    USE_TRACER_SCAVEN: Int
    """Tracer scavenging selector."""
    USE_SCALE_DEP: Int
    """Scale-dependent convection selector."""
    USE_MOMENTUM_TRANSP: Int
    """Convective momentum transport selector."""
    DICYCLE: Int
    """Diurnal-cycle closure selector."""
    AUTOCONV: Int
    """Convective autoconversion scheme selector."""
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
    SGS_W_TIMESCALE: Float
    """Subgrid vertical-velocity timescale factor."""
    TAU_DEEP: Float
    TAU_MID: Float
    """Deep and congestus convective timescale bounds [s]."""
    FADJ_MASSFLX_DP: Float
    FADJ_MASSFLX_SH: Float
    FADJ_MASSFLX_MD: Float
    """Plume mass-flux tuning factors."""
    CLEV_GRID: Int
    """Cloud-level grid selector."""
    VERT_DISCR: Int
    """Vertical discretization selector."""
    USE_INV_LAYERS: Bool
    """Enable inversion-layer capping for congestus clouds."""
    USE_SMOOTH_TEND: Int
    """Tendency smoothing selector."""
    SATUR_CALC: Int
    """Saturation calculation selector."""
    BC_METH: Int
    """Plume boundary-condition method."""
    USE_REBCB: Int
    """Enable rainfall evaporation below cloud base."""
    LAMBAU_DEEP: Float
    LAMBAU_MID: Float
    LAMBAU_SHDN: Float
    """Momentum transport parameters for deep, congestus, and shallow/downdraft plumes."""
    MOIST_TRIGGER: Int
    """Relative-humidity effect on the capping trigger."""
    FRAC_MODIS: Int
    """Use the MODIS/CALIPSO liquid-ice partition."""
    EVAP_FIX: Int
    """Limit total evaporation to available column rainfall."""
    AVE_LAYER_DP: Float
    AVE_LAYER_SH: Float
    AVE_LAYER_MD: Float
    """Source-layer averaging depths [hPa]."""
    OUTPUT_SOUND: Int
    """Sounding diagnostic output selector."""
    USE_MEMORY: Int
    """Cold-pool memory selector."""
    TAU_OCEA_CP: Float
    TAU_LAND_CP: Float
    """Ocean and land cold-pool tracer decay times [s]."""
    DOWNDRAFT: Bool
    """Enable downdrafts."""
    USE_FLUX_FORM: Int
    """Tracer transport flux-form selector."""
    USE_TRACER_EVAP: Int
    """Enable tracer release by evaporation."""
    APPLY_SUB_MP: Int
    """Apply convective subsidence to grid-scale cloud fields."""
    ALP1: Float
    """Implicitness factor for cloud-fraction subsidence transport."""
    LIGHTNING_DIAG: Int
    """Lightning diagnostic selector."""
    OVERSHOOT: Float
    """Convective overshoot selector."""
    USE_WETBULB: Int
    """Enable wet-bulb downdraft formulation."""
    MAX_TQ_TEND: Float
    """Maximum temperature and moisture tendency [K day^-1]."""
    BETA_SH: Float
    """Shallow-plume profile parameter."""
    USE_LINEAR_SUBCL_MF: Int
    """Use linear subcloud mass fluxes."""
    CAP_MAXS_DP: Float
    CAP_MAXS_SH: Float
    CAP_MAXS_MD: Float
    """Maximum capping inversion depths [hPa]."""
    STOCH_TOP: Float
    STOCH_BOT: Float
    """Upper and lower bounds for stochastic convection."""
    STOCHASTIC_CNV: Bool
    """Enable stochastic convection."""
    USE_FCT: Int
    """Enable flux-corrected tracer transport."""
    ADV_TRIGGER: Int
    """Advanced convection trigger selector."""
    USE_EXCESS_DP: Int
    USE_EXCESS_SH: Int
    USE_EXCESS_MD: Int
    """Subgrid thermodynamic excess selectors by plume."""

    HEI_DOWN_LAND_DP: Float
    HEI_DOWN_LAND_SH: Float
    HEI_DOWN_LAND_MD: Float
    HEI_DOWN_OCEAN_DP: Float
    HEI_DOWN_OCEAN_SH: Float
    HEI_DOWN_OCEAN_MD: Float
    """Normalized downdraft initiation heights."""
    HEI_UPDF_LAND_DP: Float
    HEI_UPDF_LAND_SH: Float
    HEI_UPDF_LAND_MD: Float
    HEI_UPDF_OCEAN_DP: Float
    HEI_UPDF_OCEAN_SH: Float
    HEI_UPDF_OCEAN_MD: Float
    """Normalized updraft detrainment heights."""
    MIN_EDT_LAND_DP: Float
    MIN_EDT_LAND_SH: Float
    MIN_EDT_LAND_MD: Float
    MIN_EDT_OCEAN_DP: Float
    MIN_EDT_OCEAN_SH: Float
    MIN_EDT_OCEAN_MD: Float
    """Minimum evaporative downdraft efficiencies."""
    MAX_EDT_LAND_DP: Float
    MAX_EDT_LAND_SH: Float
    MAX_EDT_LAND_MD: Float
    MAX_EDT_OCEAN_DP: Float
    MAX_EDT_OCEAN_SH: Float
    MAX_EDT_OCEAN_MD: Float
    """Maximum evaporative downdraft efficiencies."""
    SCLM_DEEP: Float
    """Multiplier for deep convective cloud fraction."""
    FIX_CNV_CLOUD: Bool
    """Enable the convective-cloud correction."""


def check_config(config: GFConfig) -> None:
    """Reject GF options whose required paths have not been implemented.

    The plume core and post-plume feedback are incomplete for all
    configurations; this check does not imply that the remaining options
    constitute a complete implementation.

    Args:
        config: GF interface and shared scheme configuration.

    Raises:
        NotImplementedError: One or more unsupported options were requested.
    """
    failures = []

    if config.USE_GF2020 != 1:
        failures.append(f"USE_GF2020={config.USE_GF2020}: the legacy GF scheme is not implemented")
    if config.ADV_TRIGGER != 0:
        failures.append(f"ADV_TRIGGER={config.ADV_TRIGGER}: advanced triggers are not implemented")
    if config.USE_CUP_2M_MOISTURE:
        failures.append("USE_CUP_2M_MOISTURE=True: two-moment plume microphysics is not implemented")
    if config.CONVECTION_TRACER == 1:
        failures.append("CONVECTION_TRACER=1: cold-pool tracer feedback is not implemented")
    if config.APPLY_SUB_MP == 1:
        failures.append("APPLY_SUB_MP=1: subsidence microphysics feedback is not implemented")
    if config.OUTPUT_SOUND == 1:
        failures.append("OUTPUT_SOUND=1: sounding output is not implemented")
    if config.USE_WETBULB == 1:
        failures.append("USE_WETBULB=1: wet-bulb downdraft calculations are not implemented")

    if failures:
        raise NotImplementedError("Unsupported GF configuration:\n  - " + "\n  - ".join(failures))
