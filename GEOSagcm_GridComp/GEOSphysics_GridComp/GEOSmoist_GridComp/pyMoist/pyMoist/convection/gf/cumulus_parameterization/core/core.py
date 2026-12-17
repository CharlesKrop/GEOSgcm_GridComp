from ndsl import NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log

from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.closure_and_cloud_work_function import ClosureAndCloudWorkFunction
from pyMoist.convection.gf.cumulus_parameterization.core.convective_triggering_and_vertical_bounds import ConvectiveTriggeringAndVerticalBounds
from pyMoist.convection.gf.cumulus_parameterization.core.downdraft_plume_model import DowndraftPlumeModel
from pyMoist.convection.gf.cumulus_parameterization.core.environmental_feedbacks_and_mass_conservation import EnvironmentalFeedbacksAndMassConservation
from pyMoist.convection.gf.cumulus_parameterization.core.environmental_thermodynamics_and_profiles import EnvironmentalThermodynamicsAndProfiles
from pyMoist.convection.gf.cumulus_parameterization.core.grid_scale_feedbacks_and_chemistry_transport import GridScaleFeedbacksAndChemistryTransport
from pyMoist.convection.gf.cumulus_parameterization.core.locals import (
    ENSEMBLE_DIM,
    FORCING_ENSEMBLE_DIM,
    SHALLOW_ENSEMBLE_DIM,
    TENDENCY_DIM,
    CumulusParameterizationCoreLocals,
    CumulusParameterizationCoreTracerLocals,
)
from pyMoist.convection.gf.cumulus_parameterization.core.scheme_parameters_and_initialization import SchemeParametersAndInitialization
from pyMoist.convection.gf.cumulus_parameterization.core.updraft_plume_model_and_boundary_determination import UpdraftPlumeModelAndBoundaryDetermination
from pyMoist.convection.gf.cumulus_parameterization.locals import CumulusParameterizationLocals, CumulusParameterizationTracerLocals
from pyMoist.convection_tracers import CONVECTION_TRACER_DIM


class CumulusParameterizationCore(NDSLRuntime):
    """Coordinate the plume loop and the sections of the cumulus parameterization core."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        scheme_config: CumulusParameterizationConfig,
        number_of_tracers: int | None,
    ) -> None:
        """Allocate scratch for the plume loop.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate scratch fields.
            config: GF interface and shared-physics settings.
            scheme_config: GF2020 scheme controls.
            number_of_tracers: Number of chemistry species, or None if unavailable.
        """
        super().__init__(stencil_factory)
        ndsl_log.warning("GF2020 plume core is not implemented; results are incomplete.")
        self._config = config
        self._locals = CumulusParameterizationCoreLocals.make_locals(
            quantity_factory,
            data_dimensions={
                ENSEMBLE_DIM: scheme_config.internal.ENSDIM,
                FORCING_ENSEMBLE_DIM: scheme_config.internal.MAXENS3,
                SHALLOW_ENSEMBLE_DIM: 9,
                TENDENCY_DIM: 8,
            },
        )
        self._scheme_config = scheme_config
        self._tracer_locals = (
            CumulusParameterizationCoreTracerLocals.make_locals(quantity_factory, data_dimensions={CONVECTION_TRACER_DIM: number_of_tracers})
            if number_of_tracers
            else None
        )

        # Scheme parameters & initialization
        self._scheme_parameters_and_initialization = SchemeParametersAndInitialization(stencil_factory, config, scheme_config)

        # Environmental thermodynamics & profiles
        self._environmental_thermodynamics_and_profiles = EnvironmentalThermodynamicsAndProfiles(
            stencil_factory, quantity_factory, config, scheme_config
        )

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
        self,
        interface_locals: CumulusParameterizationLocals,
        tracer_locals: CumulusParameterizationTracerLocals | None,
    ) -> None:
        """Run the implemented portion of the plume loop.

        Args:
            interface_locals: Input/output interface workspace.
            tracer_locals: Optional interface-owned chemistry workspace.
        """
        # Plume iteration loop (call CUP_gf for deep, mid, shallow).
        for ii_plume in range(constants.NUMBER_OF_PLUMES):
            # Set processing order and skip inactive plumes.
            if ii_plume == 0:
                plume = constants.SHALLOW
            elif self._config.SH_MD_DP:
                if ii_plume == 1:
                    plume = constants.MID
                else:
                    plume = constants.DEEP
            else:
                if ii_plume == 1:
                    plume = constants.DEEP
                else:
                    plume = constants.MID
            if (
                (plume == constants.DEEP and self._config.DEEP == self._scheme_config.internal.ON)
                or (plume == constants.SHALLOW and self._config.SHALLOW == self._scheme_config.internal.ON)
                or (plume == constants.MID and self._config.CONGESTUS == self._scheme_config.internal.ON)
            ):
                # Scheme parameters & initialization.
                self._scheme_parameters_and_initialization(plume, interface_locals, self._locals)

                # Environmental thermodynamics & profiles.
                self._environmental_thermodynamics_and_profiles(plume, interface_locals, self._locals)

                # Remaining CUP_gf sections and post-call plume work are not implemented.
