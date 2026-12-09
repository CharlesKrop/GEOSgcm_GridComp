from ndsl import NDSLRuntime, StencilFactory, QuantityFactory
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import CumulusParameterizationPreprocessing
from GEOSagcm_GridComp.GEOSphysics_GridComp.GEOSmoist_GridComp.pyMoist.pyMoist.convection.gf.cumulus_parameterization.driver.driver import CumulusParameterizationDriver
from pyMoist.convection.gf.cumulus_parameterization.postprocessing import CumulusParameterizationPostprocessing


class GF2020CumulusParameterization(NDSLRuntime):
    """All model code should derive from NDSLRuntime objects."""

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory) -> None:
        super().__init__(stencil_factory)

        # NOTE FOR TOBIAS: everything before GF2020_DRV in ConvPar_GF2020.F90
        self._preprocessing = CumulusParameterizationPreprocessing(stencil_factory, quantity_factory)

        # NOTE FOR TOBIAS: everything inside GF2020_DRV in ConvPar_GF2020.F90
        # NOTE FOR TOBIAS: there is an argument for maintaining three levels here, following the fortran: GF2020_INTERFACE and GF2020_DRV and CUP_GF
        # I have chosen to forgo this, and combine the GF2020_DRV and CUP_GF levels into a single GF2020CumulusParameterizationDriver class.
        self._driver = CumulusParameterizationDriver(stencil_factory, quantity_factory)

        # NOTE FOR TOBIAS: everything after GF2020_DRV in ConvPar_GF2020.F90
        self._postprocessing = CumulusParameterizationPostprocessing(stencil_factory, quantity_factory)

    def __call__(self) -> None:
        self._preprocessing()
        self._driver()
        self._postprocessing()
