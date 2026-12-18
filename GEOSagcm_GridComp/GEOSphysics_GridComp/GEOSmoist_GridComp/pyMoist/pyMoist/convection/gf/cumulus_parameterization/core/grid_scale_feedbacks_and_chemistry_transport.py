from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# 8. Grid-scale feedbacks & chemistry transport.


class GridScaleFeedbacksAndChemistryTransport(NDSLRuntime):
    """Skeleton for section 8: grid-scale feedbacks and chemistry transport."""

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
        # 8.1 Atmospheric composition / tracer transport.
        # 8.2 GATE soundings output.

        # GF2020 driver: plume-loop feedback.
        # Store deep and mid plume timescales.
        # Accumulate precipitation across plumes.
        ndsl_log.warning("GF2020 grid-scale feedbacks and chemistry transport are not implemented.")
