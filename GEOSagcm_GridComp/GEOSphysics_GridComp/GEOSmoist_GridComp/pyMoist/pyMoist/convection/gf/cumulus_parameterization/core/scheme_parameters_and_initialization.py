from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# Scheme parameters & initialization


class SchemeParametersAndInitialization(NDSLRuntime):
    """Skeleton for plume-loop setup and CUP_gf initialization."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future plume setup and initialization."""
        # Set processing order and skip inactive plumes.
        # Select plume tuning and set up temperature and moisture excess for trigger.
        # Apply implicit PBL/radiation tendencies to thermodynamic profiles.
        # Initialize the plume timescale.

        # Convection physical limits & triggers.
        # Array initialization.
        # Scale dependence factor (sig).
        # Random number generation for stochastic physics.
        # Initial entrainment/detrainment profiles.
        # Evaporation efficiency limits (edtmin / edtmax).
        ndsl_log.warning("GF2020 scheme parameters and initialization are not implemented.")
