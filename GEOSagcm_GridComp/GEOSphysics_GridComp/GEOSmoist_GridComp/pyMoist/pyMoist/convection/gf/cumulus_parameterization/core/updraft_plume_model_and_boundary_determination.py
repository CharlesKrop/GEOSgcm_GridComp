from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# Updraft plume model & boundary determination


class UpdraftPlumeModelAndBoundaryDetermination(NDSLRuntime):
    """Skeleton for CUP_gf updrafts and cloud boundaries."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future updraft and cloud-boundary calculations."""
        # Updraft entrainment and detrainment profiles.
        # Determine convective cloud base (kbcon) and top limits (ktop).
        # Apply physical bounds checks.
        # Updraft initiation and first guess thermodynamics.
        # Updraft microphysics & vertical velocity.
        # Final updraft moist static energy & momentum budget.
        # Final updraft vertical velocity (if not first guess).
        ndsl_log.warning("GF2020 updraft plume model and boundary determination are not implemented.")
