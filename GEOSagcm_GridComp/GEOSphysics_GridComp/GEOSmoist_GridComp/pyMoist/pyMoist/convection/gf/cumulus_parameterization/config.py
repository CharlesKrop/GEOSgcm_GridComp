from dataclasses import dataclass, field

import numpy as np
from ndsl import ndsl_log
from ndsl.dsl.typing import Bool, Float, Int

from pyMoist.convection.gf.config import GFConfig


@dataclass
class GeneralSchemeTogglesAndNumerics:
    """General GF2020 scheme toggles and numerical controls."""

    SH_MD_DP: Bool = Bool(False)
    """Process shallow, mid, then deep plumes when true; otherwise shallow, deep, mid."""
    DOWNDRAFT: Bool = Bool(True)
    FIX_NEGATIVES: Bool = Bool(False)
    VERT_DISCR: Int = Int(1)
    CLEV_GRID: Int = Int(1)
    SATUR_CALC: Int = Int(1)
    USE_INV_LAYERS: Bool = Bool(False)
    USE_SMOOTH_TEND: Int = Int(0)
    MAX_TQ_TEND: Float = Float(100.0)
    OUTPUT_SOUND: Int = Int(0)


@dataclass
class PhysicsAndPlumeTuningCoefficients:
    """Physics and plume tuning in deep, shallow, mid order."""

    CUM_CAP_MAXS: tuple[Float, Float, Float] = (Float(150.0), Float(50.0), Float(150.0))
    CUM_FADJ_MASSFLX: tuple[Float, Float, Float] = (Float(1.0), Float(1.0), Float(1.0))
    CUM_USE_EXCESS: tuple[Int, Int, Int] = (Int(1), Int(1), Int(1))

    # Updraft/downdraft structure tuning.
    CUM_HEI_UPDF_LAND: tuple[Float, Float, Float] = (Float(0.35), Float(0.10), Float(0.10))
    CUM_HEI_UPDF_OCEAN: tuple[Float, Float, Float] = (Float(0.35), Float(0.10), Float(0.10))
    CUM_HEI_DOWN_LAND: tuple[Float, Float, Float] = (Float(0.30), Float(0.20), Float(0.20))
    CUM_HEI_DOWN_OCEAN: tuple[Float, Float, Float] = (Float(0.30), Float(0.20), Float(0.20))

    # Evaporative efficiency limits.
    CUM_MIN_EDT_LAND: tuple[Float, Float, Float] = (Float(0.10), Float(0.00), Float(0.10))
    CUM_MIN_EDT_OCEAN: tuple[Float, Float, Float] = (Float(0.10), Float(0.00), Float(0.10))
    CUM_MAX_EDT_LAND: tuple[Float, Float, Float] = (Float(0.90), Float(0.00), Float(0.90))
    CUM_MAX_EDT_OCEAN: tuple[Float, Float, Float] = (Float(0.90), Float(0.00), Float(0.90))

    # Momentum transport.
    USE_MOMENTUM_TRANSP: Int = Int(1)
    LAMBAU_DEEP: Float = Float(0.0)
    LAMBAU_MID: Float = Float(0.0)
    LAMBAU_SHDN: Float = Float(2.0)

    # Entrainment and scales.
    MIN_ENTR_RATE: Float = Float(1.0 / 40000.0)
    SGS_W_TIMESCALE: Float = Float(0.0)


@dataclass
class TriggersMemoryAndMicrophysics:
    """GF2020 triggers, convective memory, tracers, and microphysics."""

    MOIST_TRIGGER: Int = Int(0)
    ADV_TRIGGER: Int = Int(0)
    AUTOCONV: Int = Int(1)

    # Convective memory and tracers.
    USE_MEMORY: Int = Int(-1)
    CONVECTION_TRACER: Int = Int(0)
    TAU_OCEA_CP: Float = Float(6.0 * 3600.0)
    TAU_LAND_CP: Float = Float(6.0 * 3600.0)

    # Microphysics and cloud feedbacks.
    NMP: int = field(default=1, init=False)
    LSMP: int = field(default=1, init=False)
    APPLY_SUB_MP: Int = Int(0)
    USE_REBCB: Int = Int(1)
    EVAP_FIX: Int = Int(1)
    FRAC_MODIS: Int = Int(0)
    USE_WETBULB: Int = Int(0)

    # Miscellaneous optional parameterizations.
    LIGHTNING_DIAG: Int = Int(0)
    OVERSHOOT: Float = Float(0.0)
    USE_CLOUD_DISSIPATION: Float = Float(0.0)
    USE_GUSTINESS: Float = Float(0.0)
    USE_RANDOM_NUM: Float = Float(0.0)
    DCAPE_THRESHOLD: Float = Float(0.0)
    BETA_SH: Float = Float(2.2)
    USE_LINEAR_SUBCL_MF: Int = Int(1)

    # Zero-difference debug flags.
    ZERO_DIFF_ENTR: Int = Int(0)
    ZERO_DIFF_LAND: Int = Int(0)
    ZERO_DIFF_VVEL: Int = Int(0)


@dataclass(frozen=True)
class InternalHardcodedConstants:
    """GF2020 internal controls and fixed Fortran module parameters."""

    ON: int = field(default=1, init=False)
    OFF: int = field(default=0, init=False)
    COUPL_MPHYSICS: Bool = field(default=Bool(True), init=False)
    MELT_GLAC: Bool = field(default=Bool(False), init=False)
    FEED_3DMODEL: Bool = field(default=Bool(True), init=False)
    FIRST_GUESS_W: Bool = Bool(False)
    LIQ_ICE_NUMBER_CONC: Int = field(default=Int(0), init=False)
    AEROEVAP: Int = field(default=Int(1), init=False)
    MAXENS: int = field(default=1, init=False)
    MAXENS2: int = field(default=1, init=False)
    MAXENS3: int = field(default=16, init=False)
    ENSDIM: int = field(init=False)
    ENS4: int = field(default=1, init=False)
    PGCON: Float = field(default=Float(0.0), init=False)
    XMBMAXSHAL: Float = field(default=Float(0.05), init=False)
    MIN_TRACER: Float = field(default=Float(np.finfo(Float).tiny), init=False)
    SMALLER_QV: Float = field(default=Float(1.0e-16), init=False)
    PI: Float = field(default=Float(3.1415926536), init=False)

    def __post_init__(self) -> None:
        """Derive the ensemble size from its Fortran dimensions."""
        object.__setattr__(self, "ENSDIM", self.MAXENS * self.MAXENS2 * self.MAXENS3)


@dataclass
class GF2020CumulusParameterizationConfig:
    """GF2020 module controls grouped as in ConvPar_GF2020.F90.

    Defaults match the module declarations, before MAPL resource overrides.
    """

    general: GeneralSchemeTogglesAndNumerics = field(default_factory=GeneralSchemeTogglesAndNumerics)
    physics: PhysicsAndPlumeTuningCoefficients = field(default_factory=PhysicsAndPlumeTuningCoefficients)
    triggers: TriggersMemoryAndMicrophysics = field(default_factory=TriggersMemoryAndMicrophysics)
    internal: InternalHardcodedConstants = field(default_factory=InternalHardcodedConstants)


# Values selected for translation tests in v11.11.0/GFCumulusParameterization-Config.nc and GF-Config.nc.
CUMULUS_TESTED_VALUES = {
    "SHALLOW": {0},
    "USE_TRACER_TRANSP": {1},
    "USE_TRACER_SCAVEN": {1},
    "USE_TRACER_EVAP": {1},
    "USE_FLUX_FORM": {1},
    "ALP1": {1.0},
    "CLOSURE_DEEP": {0},
    "CLOSURE_CONGESTUS": {3},
    "USE_CUP_2M_MOISTURE": {False},
    "FIX_NEGATIVES": {False},
    "USE_INV_LAYERS": {False},
    "USE_SMOOTH_TEND": {0},
    "USE_CLOUD_DISSIPATION": {0.0},
    "USE_GUSTINESS": {0.0},
    "DCAPE_THRESHOLD": {0.0},
    "FIRST_GUESS_W": {False},
    "COUPL_MPHYSICS": {True},
    "MELT_GLAC": {False},
    "LIQ_ICE_NUMBER_CONC": {0},
    "ADV_TRIGGER": {0},
    "CONVECTION_TRACER": {0},
    "APPLY_SUB_MP": {0},
    "LIGHTNING_DIAG": {0},
    "USE_REBCB": {1},
    "EVAP_FIX": {1},
    "OUTPUT_SOUND": {0},
    "USE_WETBULB": {0},
    "USE_RANDOM_NUM": {0.0},
    "ZERO_DIFF_LAND": {0},
    "VERT_DISCR": {1},
    "USE_FCT": {0},
    "CLEV_GRID": {1},
    "SATUR_CALC": {1},
    "MOIST_TRIGGER": {1},
    "FRAC_MODIS": {1},
    "USE_LINEAR_SUBCL_MF": {0},
    "USE_MEMORY": {-1},
    "OVERSHOOT": {0.0},
    "ICE_FRACTION_POLYNOMIAL": {3},
    "ZERO_DIFF_ENTR": {0},
    "ZERO_DIFF_VVEL": {0},
    "AUTOCONV": {2},
    "USE_MOMENTUM_TRANSP": {1},
    "CUM_USE_EXCESS_DEEP": {3},
    "CUM_USE_EXCESS_SHALLOW": {3},
    "CUM_USE_EXCESS_MID": {3},
    "DICYCLE": {1},
}

CUMULUS_IMPLEMENTED_UNTESTED_VALUES = {
    "USE_TRACER_TRANSP": {0},
    "USE_TRACER_SCAVEN": {0},
    "USE_TRACER_EVAP": {0},
    "ALP1": {0.5},
    "CLOSURE_DEEP": set(range(1, 17)),
    "CLOSURE_CONGESTUS": {0, 1, 2, 4, 5},
    "CLEV_GRID": {0, 2},
    "SATUR_CALC": {0},
    "MOIST_TRIGGER": {0},
    "AUTOCONV": {1, 3, 4, 5, 6, 7},
    "FRAC_MODIS": {0},
    "ICE_FRACTION_POLYNOMIAL": {1, 2},
    "USE_LINEAR_SUBCL_MF": {1},
    "USE_MEMORY": {0, *range(1, 11), 20},
    "ZERO_DIFF_ENTR": {1},
    "ZERO_DIFF_VVEL": {1},
    "USE_MOMENTUM_TRANSP": {0},
    "CUM_USE_EXCESS_DEEP": {0, 1, 2},
    "CUM_USE_EXCESS_SHALLOW": {0, 1, 2},
    "CUM_USE_EXCESS_MID": {0, 1, 2},
    "DICYCLE": {0, 3, 6},
}

CUMULUS_UNIMPLEMENTED_VALUES = {
    "SHALLOW": {1},
    "USE_TRACER_SCAVEN": {2, 3},
    "USE_FLUX_FORM": {2, 3},
    "ALP1": {0.0},
    "USE_CUP_2M_MOISTURE": {True},
    "FIX_NEGATIVES": {True},
    "USE_INV_LAYERS": {True},
    "USE_SMOOTH_TEND": {1},
    "USE_GUSTINESS": {1.0},
    "DCAPE_THRESHOLD": {1.0},
    "FIRST_GUESS_W": {True},
    "COUPL_MPHYSICS": {False},
    "MELT_GLAC": {True},
    "LIQ_ICE_NUMBER_CONC": {1},
    "ADV_TRIGGER": {1},
    "CONVECTION_TRACER": {1},
    "APPLY_SUB_MP": {1},
    "LIGHTNING_DIAG": {1},
    "USE_REBCB": {0},
    "EVAP_FIX": {0},
    "OUTPUT_SOUND": {1},
    "USE_WETBULB": {1},
    "USE_RANDOM_NUM": {1.0},
    "ZERO_DIFF_LAND": {1},
    "VERT_DISCR": {0, 2},
    "USE_FCT": {1},
    "DICYCLE": {2, 4, 5},
}


def check_config(config: GF2020CumulusParameterizationConfig, gf_config: GFConfig) -> None:
    """Report scheme settings against the tested and implemented-value sets.

    Args:
        config: Cumulus parameterization controls.
        gf_config: GF interface and shared-physics settings.

    Raises:
        NotImplementedError: A requested value is not implemented.
    """
    if config.triggers.USE_RANDOM_NUM > 1.0e-6:
        raise NotImplementedError(
            f"Unsupported cumulus parameterization configuration: USE_RANDOM_NUM={config.triggers.USE_RANDOM_NUM}; random plume perturbations are not implemented."
        )

    values = vars(config.general) | vars(config.physics) | vars(config.triggers) | vars(config.internal)
    values["SHALLOW"] = gf_config.SHALLOW
    values["USE_TRACER_TRANSP"] = gf_config.USE_TRACER_TRANSP
    if gf_config.USE_TRACER_TRANSP == 1:
        values["USE_TRACER_SCAVEN"] = gf_config.USE_TRACER_SCAVEN
        values["USE_TRACER_EVAP"] = gf_config.USE_TRACER_EVAP
        values["USE_FLUX_FORM"] = gf_config.USE_FLUX_FORM
        values["ALP1"] = gf_config.ALP1
    values["CLOSURE_DEEP"] = gf_config.CLOSURE_DEEP
    values["CLOSURE_CONGESTUS"] = gf_config.CLOSURE_CONGESTUS
    values["USE_CUP_2M_MOISTURE"] = gf_config.USE_CUP_2M_MOISTURE
    values["DICYCLE"] = gf_config.DICYCLE
    values["USE_FCT"] = gf_config.USE_FCT
    for plume, value in zip(("DEEP", "SHALLOW", "MID"), config.physics.CUM_USE_EXCESS):
        values[f"CUM_USE_EXCESS_{plume}"] = value
    if config.triggers.FRAC_MODIS == 1:
        values["ICE_FRACTION_POLYNOMIAL"] = gf_config.ICE_FRACTION_POLYNOMIAL

    unimplemented = []
    untested = []
    for name in CUMULUS_TESTED_VALUES:
        if name not in values:
            continue
        value = values[name]
        if value in CUMULUS_UNIMPLEMENTED_VALUES.get(name, ()):
            unimplemented.append(f"{name}={value}")
        elif value in CUMULUS_IMPLEMENTED_UNTESTED_VALUES.get(name, ()):
            untested.append(f"{name}={value}")
        elif name == "OVERSHOOT" and value > 0.0:
            untested.append(f"OVERSHOOT={value}")
        elif name == "OVERSHOOT" and value < 0.0:
            unimplemented.append(f"OVERSHOOT={value}")
        elif value not in CUMULUS_TESTED_VALUES.get(name, ()):
            unimplemented.append(f"{name}={value} (unsupported value)")

    if untested:
        ndsl_log.warning(
            "The following cumulus parameterization configuration options are "
            "implemented but have not been tested. Proceed with caution:\n  - " + "\n  - ".join(untested)
        )
    if unimplemented:
        raise NotImplementedError("Unsupported cumulus parameterization configuration:\n  - " + "\n  - ".join(unimplemented))
