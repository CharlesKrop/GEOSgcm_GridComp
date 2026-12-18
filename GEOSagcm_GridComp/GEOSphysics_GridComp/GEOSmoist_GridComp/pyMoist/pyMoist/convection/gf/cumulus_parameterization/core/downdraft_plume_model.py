from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# 5. Downdraft plume model.


class DowndraftPlumeModel(NDSLRuntime):
    """Skeleton for section 5: downdraft plume model."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future downdraft calculations."""
        # 5.1 Determine downdraft origin limits (kzdown and jmin).
        # 5.2 Downdraft mass flux and lateral exchange profiles.
        # 5.3 Downdraft thermodynamic and moisture budget.
        ndsl_log.warning("GF2020 downdraft plume model is not implemented.")
