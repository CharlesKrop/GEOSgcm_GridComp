from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# Grid-scale feedbacks & chemistry transport


class GridScaleFeedbacksAndChemistryTransport(NDSLRuntime):
    """Skeleton for CUP_gf outputs and plume-loop feedback."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future grid-scale and plume-loop feedback calculations."""
        # Convert kinetic energy to heating and calculate ensemble feedback.
        # Calculate precipitation and evaporation fluxes.
        # Lightning, precipitation, and optional sounding diagnostics.
        # Atmospheric composition / tracer transport.
        # GATE soundings output.

        # Store deep and mid plume timescales.
        # Accumulate precipitation across plumes.
        ndsl_log.warning("GF2020 grid-scale feedbacks and chemistry transport are not implemented.")
