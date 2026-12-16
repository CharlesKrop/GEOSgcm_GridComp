from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# Downdraft plume model


class DowndraftPlumeModel(NDSLRuntime):
    """Skeleton for the CUP_gf downdraft plume."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future downdraft calculations."""
        # Determine downdraft origin limits (kzdown and jmin).
        # Downdraft mass flux and lateral exchange profiles.
        # Downdraft thermodynamic and moisture budget.
        ndsl_log.warning("GF2020 downdraft plume model is not implemented.")
