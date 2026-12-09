from ndsl import NDSLRuntime, StencilFactory, QuantityFactory

from pyMoist.convection.gf.config import GF2020Config
from pyMoist.convection.gf.locals import GF2020Locals
from pyMoist.convection.gf.state import GF2020State
from pyMoist.convection.gf.cumulus_parameterization.driver.pre_plume_loop import (
    CumulusParameterizationPrePlumeLoop,
)
from pyMoist.convection.gf.cumulus_parameterization.driver.post_plume_loop import (
    CumulusParameterizationPostPlumeLoop,
)
from pyMoist.convection.gf.cumulus_parameterization.driver.configure_constants_and_reset_locals import (
    CumulusParameterizationConfigureConstantsAndResetLocals,
)


class CumulusParameterizationDriver(NDSLRuntime):
    """GF2020_DRV orchestration and three-plume source boundary."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GF2020Config,
        state: GF2020State,
        locals: GF2020Locals,
    ) -> None:
        super().__init__(stencil_factory)

        self._pre_plume_loop = CumulusParameterizationPrePlumeLoop(
            stencil_factory, quantity_factory, config, state, locals
        )
        self._configure_constants_and_reset_locals = (
            CumulusParameterizationConfigureConstantsAndResetLocals(
                stencil_factory, quantity_factory, config, state, locals
            )
        )
        self._post_plume_loop = CumulusParameterizationPostPlumeLoop(
            stencil_factory, quantity_factory, config, state, locals
        )

        self.plumes_list = ()

    def __call__(self) -> None:
        self._pre_plume_loop()

        for plume in self.plumes_list:
            self._configure_constants_and_reset_locals()

        self._post_plume_loop()
