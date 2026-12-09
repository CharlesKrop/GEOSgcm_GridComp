from ndsl import NDSLRuntime, StencilFactory, QuantityFactory

from pyMoist.convection.gf.config import GF2020Config
from pyMoist.convection.gf.locals import GF2020Locals
from pyMoist.convection.gf.preprocessing import GFPreprocessing
from pyMoist.convection.gf.cumulus_parameterization.gf2020 import (
    GF2020CumulusParameterization,
)
from pyMoist.convection.gf.postprocessing import GFPostprocessing
from pyMoist.convection.gf.state import GF2020State


class GF(NDSLRuntime):
    """Coordinate a from-scratch port of ConvPar_GF2020.F90.

    The source is split at GF2020_INTERFACE, GF2020_DRV, and CUP_gf boundaries.
    This class intentionally does not import or delegate to GF_2020_old.
    """

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GF2020Config,
        state: GF2020State,
    ) -> None:
        super().__init__(stencil_factory)

        self._config = config
        self._state = state
        self._locals = GF2020Locals.make_locals(quantity_factory)

        self._preprocessing = GFPreprocessing(
            stencil_factory,
            quantity_factory,
            config,
            state,
            self._locals,
        )
        self._cumulus_parameterization = GF2020CumulusParameterization(
            stencil_factory,
            quantity_factory,
            config,
            state,
            self._locals,
        )
        self._postprocessing = GFPostprocessing(
            stencil_factory,
            quantity_factory,
            config,
            state,
            self._locals,
        )

    def __call__(self) -> None:
        self._preprocessing()
        self._cumulus_parameterization()
        self._postprocessing()
