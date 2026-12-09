from ndsl import NDSLRuntime, StencilFactory, QuantityFactory


class CumulusParameterizationConfigureConstantsAndResetLocals(NDSLRuntime):
    """All model code should derive from NDSLRuntime objects."""

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory) -> None:
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        pass
