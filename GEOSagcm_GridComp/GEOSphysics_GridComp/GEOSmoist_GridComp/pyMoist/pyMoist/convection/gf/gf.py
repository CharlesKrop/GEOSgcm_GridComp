from ndsl import NDSLRuntime, StencilFactory, QuantityFactory
from pyMoist.convection.gf.preprocessing import GFPreprocessing
from pyMoist.convection.gf.cumulus_parameterization.gf2020 import GF2020CumulusParameterization
from pyMoist.convection.gf.postprocessing import GFPostprocessing


class GF(NDSLRuntime):
    """All model code should derive from NDSLRuntime objects."""

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory) -> None:
        super().__init__(stencil_factory)

        # NOTE FOR TOBIAS: everything before GF2020_INTERFACE in GEOS_GF_InterfaceMod.F90
        self._preprocessing = GFPreprocessing(stencil_factory, quantity_factory)

        # NOTE FOR TOBIAS: everything inside GF2020_INTERFACE in GEOS_GF_InterfaceMod.F90
        self._cumulus_parameterization = GF2020CumulusParameterization(stencil_factory, quantity_factory)
        
        # NOTE FOR TOBIAS: everything after GF2020_INTERFACE in GEOS_GF_InterfaceMod.F90
        self._postprocessing = GFPostprocessing(stencil_factory, quantity_factory)

    def __call__(self) -> None:
        self._preprocessing()
        self._cumulus_parameterization()
        self._postprocessing()
