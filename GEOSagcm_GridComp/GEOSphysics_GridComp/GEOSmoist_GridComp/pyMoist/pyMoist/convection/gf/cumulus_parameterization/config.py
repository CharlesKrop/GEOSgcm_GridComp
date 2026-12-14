from dataclasses import dataclass

from ndsl.dsl.typing import Bool, Float, Int


@dataclass
class GF2020Config:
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
