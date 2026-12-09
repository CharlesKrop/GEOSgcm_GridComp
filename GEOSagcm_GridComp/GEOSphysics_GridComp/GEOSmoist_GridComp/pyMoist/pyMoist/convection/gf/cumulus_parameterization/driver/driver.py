from ndsl import NDSLRuntime, StencilFactory, QuantityFactory
from pyMoist.convection.gf.cumulus_parameterization.driver.pre_plume_loop import CumulusParameterizationPrePlumeLoop
from pyMoist.convection.gf.cumulus_parameterization.driver.post_plume_loop import CumulusParameterizationPostPlumeLoop
from pyMoist.convection.gf.cumulus_parameterization.driver.configure_constants_and_reset_locals import CumulusParameterizationConfigureConstantsAndResetLocals


class CumulusParameterizationDriver(NDSLRuntime):
    """All model code should derive from NDSLRuntime objects."""

    # NOTE FOR TOBIAS: there is an argument for maintaining three levels here, following the fortran: GF2020_INTERFACE and GF2020_DRV and CUP_GF
    # I have chosen to forgo this, and combine the GF2020_DRV and CUP_GF levels into a single GF2020CumulusParameterizationDriver class.

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory) -> None:
        super().__init__(stencil_factory)

        # NOTE FOR TOBIAS: everything before "DO ii_plume = 1, maxiens" in ConvPar_GF2020.F90
        self._pre_plume_loop = CumulusParameterizationPrePlumeLoop(stencil_factory, quantity_factory)

        # NOTE FOR TOBIAS: everything inside the plume loop before the CUP_GF call and the reset/constant selection in CUP_GF
        self._configure_constants_and_reset_locals = CumulusParameterizationConfigureConstantsAndResetLocals(stencil_factory, quantity_factory)

        # NOTE FOR TOBIAS: everything after the "ENDDO ! End Plume loop" in ConvPar_GF2020.F90
        self._post_plume_loop = CumulusParameterizationPostPlumeLoop(stencil_factory, quantity_factory)

    def __call__(self) -> None:
        self._pre_plume_loop()

        for plumes in plumes_list:  # Replace plumes_list with the actual list of plumes
            self._configure_constants_and_reset_locals()

            # NOTE FOR TOBIAS: at this point the rest of the classes/stencils will follow the layout of the fortran
            # e.g. ! 2. ENVIRONMENTAL THERMODYNAMICS & PROFILES will become its own class

        self._post_plume_loop()
