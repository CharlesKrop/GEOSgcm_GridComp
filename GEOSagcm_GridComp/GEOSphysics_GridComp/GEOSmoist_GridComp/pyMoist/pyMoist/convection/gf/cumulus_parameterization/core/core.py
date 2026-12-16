from ndsl import NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log

from pyMoist.convection.gf.cumulus_parameterization.core.closure_and_cloud_work_function import ClosureAndCloudWorkFunction
from pyMoist.convection.gf.cumulus_parameterization.core.convective_triggering_and_vertical_bounds import ConvectiveTriggeringAndVerticalBounds
from pyMoist.convection.gf.cumulus_parameterization.core.downdraft_plume_model import DowndraftPlumeModel
from pyMoist.convection.gf.cumulus_parameterization.core.environmental_feedbacks_and_mass_conservation import EnvironmentalFeedbacksAndMassConservation
from pyMoist.convection.gf.cumulus_parameterization.core.environmental_thermodynamics_and_profiles import EnvironmentalThermodynamicsAndProfiles
from pyMoist.convection.gf.cumulus_parameterization.core.grid_scale_feedbacks_and_chemistry_transport import GridScaleFeedbacksAndChemistryTransport
from pyMoist.convection.gf.cumulus_parameterization.core.locals import (
    ENSEMBLE_DIM, SHALLOW_ENSEMBLE_DIM, TENDENCY_DIM,
    CumulusParameterizationCoreLocals, CumulusParameterizationCoreTracerLocals,
)
from pyMoist.convection.gf.cumulus_parameterization.core.scheme_parameters_and_initialization import SchemeParametersAndInitialization
from pyMoist.convection.gf.cumulus_parameterization.core.updraft_plume_model_and_boundary_determination import UpdraftPlumeModelAndBoundaryDetermination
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

        # Scheme parameters & initialization
        self._scheme_parameters_and_initialization = SchemeParametersAndInitialization(stencil_factory)

        # Environmental thermodynamics & profiles
        self._environmental_thermodynamics_and_profiles = EnvironmentalThermodynamicsAndProfiles(stencil_factory)

        # Convective triggering & vertical bounds
        self._convective_triggering_and_vertical_bounds = ConvectiveTriggeringAndVerticalBounds(stencil_factory)

        # Updraft plume model & boundary determination
        self._updraft_plume_model_and_boundary_determination = UpdraftPlumeModelAndBoundaryDetermination(stencil_factory)

        # Downdraft plume model
        self._downdraft_plume_model = DowndraftPlumeModel(stencil_factory)

        # Closure & cloud work function (CAPE/CIN)
        self._closure_and_cloud_work_function = ClosureAndCloudWorkFunction(stencil_factory)

        # Environmental feedbacks & mass conservation
        self._environmental_feedbacks_and_mass_conservation = EnvironmentalFeedbacksAndMassConservation(stencil_factory)

        # Grid-scale feedbacks & chemistry transport
        self._grid_scale_feedbacks_and_chemistry_transport = GridScaleFeedbacksAndChemistryTransport(stencil_factory)

    def __call__(
        self, interface_locals: CumulusParameterizationLocals,
        tracer_locals: CumulusParameterizationTracerLocals | None,
    ) -> None:
        """Invoke the future core with interface-owned local fields only.

        Args:
            interface_locals: Input/output interface workspace.
            tracer_locals: Optional interface-owned chemistry workspace.
        """
        # Plume iteration loop (call CUP_gf for deep, mid, shallow).
        # Invoke the section classes above in order for each enabled plume once
        # plume selection, runtime inputs, and the section stencils are implemented.
        pass
