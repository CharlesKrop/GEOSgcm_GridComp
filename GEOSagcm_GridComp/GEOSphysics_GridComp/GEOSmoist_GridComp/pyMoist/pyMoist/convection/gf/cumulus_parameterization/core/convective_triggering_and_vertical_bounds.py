from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# Convective triggering & vertical bounds


class ConvectiveTriggeringAndVerticalBounds(NDSLRuntime):
    """Skeleton for CUP_gf triggering and vertical bounds."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future triggering and vertical-bound calculations."""
        # Determine source layer and detrainment level based on metric heights.
        # Determine origin level based on maximum moist static energy.
        # Get precipitation CWV factor.
        # Cold pool parameterization & convective memory (deep only).
        # Determine lifting condensation level (LCL).
        # Dynamic temperature trigger (Kain-Fritsch 2004).
        # Initial moist static energy of source parcels.
        ndsl_log.warning("GF2020 convective triggering and vertical bounds are not implemented.")
