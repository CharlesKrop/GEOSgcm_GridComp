from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# 6. Closure & cloud work function (CAPE/CIN).


class ClosureAndCloudWorkFunction(NDSLRuntime):
    """Skeleton for section 6: closure and cloud work functions."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future closure and cloud work calculations."""
        # 6.1 Cloud work function (AA0, AA1) and CIN.
        # 6.2 Diurnal cycle & time-scales (Bechtold / Zhang / GF).
        # 6.3 Diurnal cycle (DICYCLE) closure formulations.
        # 6.4 Xie et al 2019 advective trigger.
        ndsl_log.warning("GF2020 closure and cloud work function are not implemented.")
