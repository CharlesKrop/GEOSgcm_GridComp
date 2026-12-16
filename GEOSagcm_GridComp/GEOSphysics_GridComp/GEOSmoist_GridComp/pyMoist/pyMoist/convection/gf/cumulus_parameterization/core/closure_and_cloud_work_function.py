from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# Closure & cloud work function (CAPE/CIN)


class ClosureAndCloudWorkFunction(NDSLRuntime):
    """Skeleton for CUP_gf closure and cloud work functions."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future closure and cloud work calculations."""
        # Cloud work function (AA0, AA1) and CIN.
        # Diurnal cycle & time-scales (Bechtold / Zhang / GF).
        # Diurnal cycle (DICYCLE) closure formulations.
        # Xie et al 2019 advective trigger.
        ndsl_log.warning("GF2020 closure and cloud work function are not implemented.")
