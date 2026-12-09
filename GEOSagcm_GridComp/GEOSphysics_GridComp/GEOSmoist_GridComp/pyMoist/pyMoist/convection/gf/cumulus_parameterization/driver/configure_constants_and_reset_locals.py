from ndsl import NDSLRuntime, StencilFactory, QuantityFactory

from pyMoist.convection.gf.config import GF2020Config
from pyMoist.convection.gf.locals import GF2020Locals
from pyMoist.convection.gf.state import GF2020State


class CumulusParameterizationConfigureConstantsAndResetLocals(NDSLRuntime):
    """Select one source plume's constants and reset its CUP_gf locals."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GF2020Config,
        state: GF2020State,
        locals: GF2020Locals,
    ) -> None:
        super().__init__(stencil_factory)

    def __call__(self) -> None:
        pass
