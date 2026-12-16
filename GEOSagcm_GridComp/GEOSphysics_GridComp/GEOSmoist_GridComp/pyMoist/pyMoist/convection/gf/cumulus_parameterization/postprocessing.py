from ndsl import NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log

from pyMoist.convection.gf.cumulus_parameterization.locals import CumulusParameterizationLocals


class CumulusParameterizationPostprocessing(NDSLRuntime):
    """Aggregate plume results and map feedback to the host model."""

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory) -> None:
        """Create the post-plume component.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate workspace.
        """
        super().__init__(stencil_factory)
        ndsl_log.warning("GF2020 post-plume aggregation is not implemented; results are incomplete.")

    def __call__(self, local: CumulusParameterizationLocals) -> None:
        """Aggregate and map plume results when postprocessing is implemented.

        Args:
            local: Interface-owned plume outputs and aggregation workspace.
        """
        pass
