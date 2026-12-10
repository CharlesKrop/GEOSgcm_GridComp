from ndsl import NDSLRuntime, QuantityFactory, StencilFactory

from pyMoist.convection.gf.config import GF2020Config
from pyMoist.convection.gf.locals import GF2020Locals
from pyMoist.convection.gf.state import GF2020State


class GFPostprocessing(NDSLRuntime):
    """GF2020_INTERFACE exports and diagnostics back to the host."""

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
