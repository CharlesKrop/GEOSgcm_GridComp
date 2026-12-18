from ndsl import NDSLRuntime, StencilFactory, ndsl_log


# 7. Environmental feedbacks & mass conservation.


class EnvironmentalFeedbacksAndMassConservation(NDSLRuntime):
    """Skeleton for section 7: environmental feedback and mass conservation."""

    def __init__(self, stencil_factory: StencilFactory) -> None:
        """Initialize the section.

        Args:
            stencil_factory: Factory used to compile stencils.
        """
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        """Run the future environmental-feedback calculations."""
        # Calculate downdraft evaporation efficiency.
        # For each downdraft efficiency ensemble member:
        # Check mass conservation and reset environmental tendencies.
        # 7.1 Vertical discretization feedback forms.
        # Microphysics subsidence smoothing and tendency smoothing.
        # Apply tendencies to environmental profiles.
        # Moist static energy inside cloud and normalized condensate arrays.
        # Calculate cloud base mass flux based on closure.
        # 7.2 Two-moment split and number tendencies.
        ndsl_log.warning("GF2020 environmental feedbacks and mass conservation are not implemented.")
