from dataclasses import dataclass, field

import numpy as np
from ndsl.dsl.typing import Bool, Float, Int

from pyMoist.convection.gf.config import GFConfig


@dataclass
class GeneralSchemeTogglesAndNumerics:
    """General GF2020 scheme toggles and numerical controls."""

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
class CumulusParameterizationConfig:
    """GF2020 module controls grouped as in ConvPar_GF2020.

    Defaults match the module declarations, before MAPL resource overrides.
    """

    general: GeneralSchemeTogglesAndNumerics = field(default_factory=GeneralSchemeTogglesAndNumerics)
    physics: PhysicsAndPlumeTuningCoefficients = field(default_factory=PhysicsAndPlumeTuningCoefficients)
    triggers: TriggersMemoryAndMicrophysics = field(default_factory=TriggersMemoryAndMicrophysics)
    internal: InternalHardcodedConstants = field(default_factory=InternalHardcodedConstants)


def check_config(config: CumulusParameterizationConfig, gf_config: GFConfig) -> None:
    """Reject unsupported scheme-level options.

    The plume core is incomplete for all configurations, including the
    default settings.

    Args:
        config: Cumulus parameterization controls.
        gf_config: GF interface and shared-physics settings.

    Raises:
        NotImplementedError: One or more unsupported options were requested.
    """
    expected_values = (
        ("USE_CUP_2M_MOISTURE", gf_config.USE_CUP_2M_MOISTURE, False),
        ("FIX_NEGATIVES", config.general.FIX_NEGATIVES, False),
        ("USE_INV_LAYERS", config.general.USE_INV_LAYERS, False),
        ("USE_CLOUD_DISSIPATION", config.triggers.USE_CLOUD_DISSIPATION, 0.0),
        ("FIRST_GUESS_W", config.internal.FIRST_GUESS_W, False),
        ("COUPL_MPHYSICS", config.internal.COUPL_MPHYSICS, True),
        ("MELT_GLAC", config.internal.MELT_GLAC, False),
        ("LIQ_ICE_NUMBER_CONC", config.internal.LIQ_ICE_NUMBER_CONC, 0),
        ("ADV_TRIGGER", config.triggers.ADV_TRIGGER, 0),
        ("CONVECTION_TRACER", config.triggers.CONVECTION_TRACER, 0),
        ("APPLY_SUB_MP", config.triggers.APPLY_SUB_MP, 0),
        ("OUTPUT_SOUND", config.general.OUTPUT_SOUND, 0),
        ("USE_WETBULB", config.triggers.USE_WETBULB, 0),
        ("USE_RANDOM_NUM", config.triggers.USE_RANDOM_NUM, 0.0),
        ("ZERO_DIFF_LAND", config.triggers.ZERO_DIFF_LAND, 0),
    )
    failures = [f"{name}={actual!r}: expected {expected!r}" for name, actual, expected in expected_values if actual != expected]
    if config.general.CLEV_GRID not in (0, 1, 2):
        failures.append(f"CLEV_GRID={config.general.CLEV_GRID}: expected 0, 1, or 2")
    if config.triggers.AUTOCONV not in (1, 2, 3, 4, 5, 6, 7):
        failures.append(f"AUTOCONV={config.triggers.AUTOCONV}: expected 1 through 7")
    if config.triggers.FRAC_MODIS == 1 and gf_config.ICE_FRACTION_POLYNOMIAL not in (1, 2, 3):
        failures.append(f"ICE_FRACTION_POLYNOMIAL={gf_config.ICE_FRACTION_POLYNOMIAL}: expected 1, 2, or 3 when FRAC_MODIS=1")

    if failures:
        raise NotImplementedError("Unsupported cumulus parameterization configuration:\n  - " + "\n  - ".join(failures))
