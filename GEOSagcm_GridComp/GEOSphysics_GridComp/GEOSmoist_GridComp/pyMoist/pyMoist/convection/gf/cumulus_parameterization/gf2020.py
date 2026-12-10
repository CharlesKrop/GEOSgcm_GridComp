from ndsl import NDSLRuntime, StencilFactory, QuantityFactory

from pyMoist.convection.gf.config import GF2020Config
from pyMoist.convection.gf.locals import GF2020Locals
from pyMoist.convection.gf.state import GF2020State
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import (
    CumulusParameterizationPreprocessing,
)
from pyMoist.convection.gf.cumulus_parameterization.driver.driver import (
    CumulusParameterizationDriver,
)
from pyMoist.convection.gf.cumulus_parameterization.postprocessing import (
    CumulusParameterizationPostprocessing,
)


class GF2020CumulusParameterization(NDSLRuntime):
    """GF2020_DRV and three-CUP-gf plume orchestration.

    The implementation follows ConvPar_GF2020.F90 only. No GF_2020_old
    module or class is imported here.
    """

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GF2020Config,
        state: GF2020State,
        locals: GF2020Locals,
    ) -> None:
        super().__init__(stencil_factory)

        self._preprocessing = CumulusParameterizationPreprocessing(
            stencil_factory,
            quantity_factory,
            config,
            state,
            locals,
        )
        self._driver = CumulusParameterizationDriver(
            stencil_factory,
            quantity_factory,
            config,
            state,
            locals,
        )
        self._postprocessing = CumulusParameterizationPostprocessing(
            stencil_factory,
            quantity_factory,
            config,
            state,
            locals,
        )

    def __call__(self) -> None:
        self._preprocessing()
        self._driver()
        self._postprocessing()
