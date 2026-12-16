from dataclasses import dataclass

from ndsl.dsl.typing import Bool, Float, Int


@dataclass
class CumulusParameterizationConfig:
    """GF2020 controls initialized in the convection scheme itself.

    Controls read from MAPL by the GF interface belong to GFConfig instead.
    Local work variables and fixed physical constants are not configuration.
    """

    FIX_NEGATIVES: Bool = Bool(False)
    """Prevent negative water vapor and tracer values."""
    USE_CLOUD_DISSIPATION: Float = Float(0.0)
    """Cloud-dissipation control."""
    USE_GUSTINESS: Float = Float(0.0)
    """Gustiness control."""
    USE_RANDOM_NUM: Float = Float(0.0)
    """Amplitude of the random plume-profile perturbation."""
    DCAPE_THRESHOLD: Float = Float(0.0)
    """CAPE-change threshold for the advanced trigger."""
    FIRST_GUESS_W: Bool = Bool(False)
    """Use a first guess for updraft vertical velocity."""
    COUPL_MPHYSICS: Bool = Bool(True)
    """Couple convection to microphysics."""
    MELT_GLAC: Bool = Bool(False)
    """Enable ice-phase melting."""
    FEED_3DMODEL: Bool = Bool(True)
    """Send convective tendencies back to the host model."""
    LIQ_ICE_NUMBER_CONC: Int = Int(0)
    """Cloud liquid and ice number concentration option."""
    AEROEVAP: Int = Int(1)
    """Rain evaporation option."""
    USE_LCL: Bool = Bool(False)
    """Use the lifting condensation level in the plume calculation."""
    MASS_U_OPTION: Int = Int(1)
    """Updraft mass entrainment and detrainment option."""
    DO_SMOOTH: Bool = Bool(True)
    """Smooth the updraft and downdraft profile."""
    SMOOTH: Bool = Bool(True)
    """Smooth the vertical-velocity calculation."""
    N_SMOOTH: Int = Int(1)
    """Number of vertical-velocity smoothing passes."""
    HI_ORDER: Bool = Bool(False)
    """Use high-order tracer transport."""
    CLEV_OPTION: Int = Int(2)
    """Chemistry cloud-level interpolation option."""
    VERSIONX: Int = Int(2)
    """Cloud-dissipation feedback option."""


def check_config(config: CumulusParameterizationConfig) -> None:
    """Reject unsupported scheme-level options.

    The plume core and post-plume feedback are incomplete for all
    configurations, including the default settings.

    Args:
        config: Cumulus parameterization controls.

    Raises:
        NotImplementedError: One or more unsupported options were requested.
    """
    expected_values = (
        ("FIX_NEGATIVES", config.FIX_NEGATIVES, False),
        ("USE_CLOUD_DISSIPATION", config.USE_CLOUD_DISSIPATION, 0.0),
        ("FIRST_GUESS_W", config.FIRST_GUESS_W, False),
        ("COUPL_MPHYSICS", config.COUPL_MPHYSICS, True),
        ("MELT_GLAC", config.MELT_GLAC, False),
        ("FEED_3DMODEL", config.FEED_3DMODEL, True),
        ("LIQ_ICE_NUMBER_CONC", config.LIQ_ICE_NUMBER_CONC, 0),
        ("AEROEVAP", config.AEROEVAP, 1),
        ("USE_LCL", config.USE_LCL, False),
        ("MASS_U_OPTION", config.MASS_U_OPTION, 1),
        ("DO_SMOOTH", config.DO_SMOOTH, True),
        ("SMOOTH", config.SMOOTH, True),
        ("N_SMOOTH", config.N_SMOOTH, 1),
        ("HI_ORDER", config.HI_ORDER, False),
        ("CLEV_OPTION", config.CLEV_OPTION, 2),
        ("VERSIONX", config.VERSIONX, 2),
    )
    failures = [
        f"{name}={actual!r}: expected {expected!r}"
        for name, actual, expected in expected_values
        if actual != expected
    ]
    if config.USE_RANDOM_NUM > 1.0e-6:
        failures.append(f"USE_RANDOM_NUM={config.USE_RANDOM_NUM!r}: random plume perturbations are not implemented")

    if failures:
        raise NotImplementedError("Unsupported cumulus parameterization configuration:\n  - " + "\n  - ".join(failures))
