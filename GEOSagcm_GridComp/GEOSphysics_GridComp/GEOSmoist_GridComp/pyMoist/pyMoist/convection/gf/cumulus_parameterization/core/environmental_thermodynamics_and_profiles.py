from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# Environmental thermodynamics & profiles


class EnvironmentalThermodynamicsAndProfiles(NDSLRuntime):
    """Skeleton for CUP_gf environmental thermodynamics and profiles."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future environmental profile calculations."""
        # Calculate moist static energy, heights, and saturation profiles.
        # Model sounding output (optional).
        # Interpolate environmental values to staggered cloud levels.
        # Calculate air density on cloud levels (hydrostatic balance).
        # Partition liquid and ice cloud contents.
        ndsl_log.warning("GF2020 environmental thermodynamics and profiles are not implemented.")
