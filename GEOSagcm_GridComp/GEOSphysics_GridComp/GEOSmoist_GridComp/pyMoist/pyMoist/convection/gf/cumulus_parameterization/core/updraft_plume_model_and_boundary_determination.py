from ndsl import NDSLRuntime, StencilFactory, ndsl_log


class UpdraftPlumeModelAndBoundaryDetermination(NDSLRuntime):
    """Skeleton for section 4: updraft plume model and boundary determination."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future updraft and cloud-boundary calculations."""
        # 4.1 Updraft entrainment and detrainment profiles.
        # 4.2 Determine convective cloud base and top limits.
        # Setup initial downdraft profile parameters.
        # Update source parcels.
        # Identify stable layers to increase detrainment.
        # Calculate the normalized updraft mass flux profile.
        # 4.3 Apply physical bounds checks.
        # 4.4 Updraft initiation and first guess thermodynamics.
        # 4.5 Updraft microphysics & vertical velocity.
        # 4.6 Final updraft moist static energy & momentum budget.
        # 4.7 Final updraft vertical velocity (if not first guess).
        ndsl_log.warning("GF2020 updraft plume model and boundary determination are not implemented.")
