from ndsl import NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log

from pyMoist.convection.gf.cumulus_parameterization.driver.core_locals import (
    ENSEMBLE_DIM, SHALLOW_ENSEMBLE_DIM, TENDENCY_DIM,
    CumulusParameterizationCoreLocals, CumulusParameterizationCoreTracerLocals,
)
from pyMoist.convection.gf.cumulus_parameterization.locals import (
    CumulusParameterizationLocals, CumulusParameterizationTracerLocals,
)
from pyMoist.convection_tracers import CONVECTION_TRACER_DIM


class CumulusParameterizationCore(NDSLRuntime):
    """Future implementation of the GF2020 plume loop and CUP_gf."""

    def __init__(
        self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory, number_of_tracers: int | None
    ) -> None:
        """Allocate scratch for the future plume loop.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate scratch fields.
            number_of_tracers: Number of chemistry species, or None if unavailable.
        """
        super().__init__(stencil_factory)
        ndsl_log.warning("GF2020 plume core is not implemented; results are incomplete.")
        self._locals = CumulusParameterizationCoreLocals.make_locals(
            quantity_factory, data_dimensions={ENSEMBLE_DIM: 16, SHALLOW_ENSEMBLE_DIM: 9, TENDENCY_DIM: 8},
        )
        self._tracer_locals = (
            CumulusParameterizationCoreTracerLocals.make_locals(
                quantity_factory, data_dimensions={CONVECTION_TRACER_DIM: number_of_tracers}
            )
            if number_of_tracers else None
        )

    def __call__(
        self, interface_locals: CumulusParameterizationLocals,
        tracer_locals: CumulusParameterizationTracerLocals | None,
    ) -> None:
        """Invoke the future core with interface-owned local fields only.

        Args:
            interface_locals: Input/output interface workspace.
            tracer_locals: Optional interface-owned chemistry workspace.
        """
        pass
