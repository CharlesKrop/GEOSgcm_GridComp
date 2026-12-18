from ndsl import Local, NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log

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

        # 1. Scheme parameters & initialization.
        self._scheme_parameters_and_initialization = SchemeParametersAndInitialization(stencil_factory, config, scheme_config)

        # 2. Environmental thermodynamics & profiles.
        self._environmental_thermodynamics_and_profiles = EnvironmentalThermodynamicsAndProfiles(stencil_factory, quantity_factory, config, scheme_config)

        # 3. Convective triggering & vertical bounds.
        self._convective_triggering_and_vertical_bounds = ConvectiveTriggeringAndVerticalBounds(stencil_factory, quantity_factory, config, scheme_config)

        # 4. Updraft plume model & boundary determination.
        self._updraft_plume_model_and_boundary_determination = UpdraftPlumeModelAndBoundaryDetermination(stencil_factory)

        # 5. Downdraft plume model.
        self._downdraft_plume_model = DowndraftPlumeModel(stencil_factory)

        # 6. Closure & cloud work function (CAPE/CIN).
        self._closure_and_cloud_work_function = ClosureAndCloudWorkFunction(stencil_factory)

        # 7. Environmental feedbacks & mass conservation.
        self._environmental_feedbacks_and_mass_conservation = EnvironmentalFeedbacksAndMassConservation(stencil_factory)

        # 8. Grid-scale feedbacks & chemistry transport.
        self._grid_scale_feedbacks_and_chemistry_transport = GridScaleFeedbacksAndChemistryTransport(stencil_factory)

    def __call__(
        self,
        ocean_fraction: Local,
        plume_surface_t_excess: Local,
        plume_surface_vapor_excess: Local,
        plume_environment_t: Local,
        plume_environment_vapor: Local,
        grid_forcing_t: Local,
        grid_forcing_vapor: Local,
        subgrid_forcing_t: Local,
        subgrid_forcing_vapor: Local,
        stable_level_mid: Local,
        precipitation: Local,
        downdraft_efficiency: Local,
        lightning_density: Local,
        plume_environment_height: Local,
        entrainment: Local,
        grid_length: Local,
        stochastic_multiplier: Local,
        error_code: Local,
        scale_dependence: Local,
        plume_environment_pressure: Local,
        plume_environment_u: Local,
        plume_environment_v: Local,
        plume_surface_pressure: Local,
        plume_surface_topography: Local,
        plume_environment_density: Local,
        cloud_pressure: Local,
        convection_fraction: Local,
        surface_type: Local,
        updraft_origin_level: Local,
        plume_environment_buoyancy: Local,
        work_function_inhibition: Local,
        work_function_0: Local,
        work_function_2: Local,
        work_function_3: Local,
        pbl_level: Local,
        plume_environment_temperature_perturbation: Local,
        lcl_level: Local,
        plume_environment_omega: Local,
    ) -> None:
        """Run the implemented portion of the plume loop.

        Args:
            ocean_fraction: Input ocean fraction. Shape: [I, J].
            plume_surface_t_excess: Input surface temperature excess [K]. Shape: [I, J].
            plume_surface_vapor_excess: Input surface vapor excess [kg kg-1]. Shape: [I, J].
            plume_environment_t: Input environmental temperature [K]. Shape: [I, J, K].
            plume_environment_vapor: Input environmental vapor [kg kg-1]. Shape: [I, J, K].
            grid_forcing_t: Input grid-scale temperature tendency [K s-1]. Shape: [I, J, K].
            grid_forcing_vapor: Input grid-scale vapor tendency [kg kg-1 s-1]. Shape: [I, J, K].
            subgrid_forcing_t: Input PBL temperature tendency [K s-1]. Shape: [I, J, K].
            subgrid_forcing_vapor: Input PBL vapor tendency [kg kg-1 s-1]. Shape: [I, J, K].
            stable_level_mid: Input/output zero-based stable-level indices by plume. Shape: [I, J, PLUME].
            precipitation: Input/output precipitation by plume. Shape: [I, J, PLUME].
            downdraft_efficiency: Input/output downdraft efficiency by plume. Shape: [I, J, PLUME].
            lightning_density: Output lightning density. Shape: [I, J].
            plume_environment_height: Input bottom-to-top environmental height [m]. Shape: [I, J, K].
            entrainment: Input/output entrainment profiles by plume [m-1]. Shape: [I, J, K, PLUME].
            grid_length: Input grid length [m]. Shape: [I, J].
            stochastic_multiplier: Input stochastic scale multiplier. Shape: [I, J].
            error_code: Input/output plume error codes. Shape: [I, J, PLUME].
            scale_dependence: Input/output scale factors by plume. Shape: [I, J, PLUME].
            plume_environment_pressure: Input pressure [hPa]. Shape: [I, J, K].
            plume_environment_u: Input model-level zonal wind [m s-1]. Shape: [I, J, K].
            plume_environment_v: Input model-level meridional wind [m s-1]. Shape: [I, J, K].
            plume_surface_pressure: Input surface pressure [hPa]. Shape: [I, J].
            plume_surface_topography: Input surface elevation [m]. Shape: [I, J].
            plume_environment_density: Input model-level air density [kg m-3]. Shape: [I, J, K].
            cloud_pressure: Output cloud pressure for this plume [hPa]. Shape: [I, J, K, PLUME].
            convection_fraction: Input convective cloud fraction. Shape: [I, J].
            surface_type: Input surface category. Shape: [I, J].
            updraft_origin_level: Output zero-based source level by plume. Shape: [I, J, PLUME].
            plume_environment_buoyancy: Input buoyancy-excess profile [J kg-1]. Shape: [I, J, K].
            work_function_inhibition: Input convective inhibition diagnostic. Shape: [I, J].
            work_function_0: Input/output memory diagnostic. Shape: [I, J].
            work_function_2: Input/output memory diagnostic. Shape: [I, J].
            work_function_3: Input/output buoyancy diagnostic. Shape: [I, J].
            pbl_level: Input zero-based boundary-layer level. Shape: [I, J].
            plume_environment_temperature_perturbation: Input/output temperature perturbation profile [K]. Shape: [I, J, K].
            lcl_level: Output zero-based LCL by plume. Shape: [I, J, PLUME].
            plume_environment_omega: Input pressure velocity [Pa s-1]. Shape: [I, J, K].
        """
        # GF2020 driver: iterate over deep, mid, and shallow plumes.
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
                # GF2020 driver preparation; 1. Scheme parameters & initialization.
                self._scheme_parameters_and_initialization(
                    plume=plume,
                    ocean_fraction=ocean_fraction,
                    plume_surface_t_excess=plume_surface_t_excess,
                    plume_surface_vapor_excess=plume_surface_vapor_excess,
                    forcing_temperature_excess=self._locals.forcing.temperature_excess,
                    forcing_vapor_excess=self._locals.forcing.vapor_excess,
                    plume_environment_t=plume_environment_t,
                    plume_environment_vapor=plume_environment_vapor,
                    grid_forcing_t=grid_forcing_t,
                    grid_forcing_vapor=grid_forcing_vapor,
                    subgrid_forcing_t=subgrid_forcing_t,
                    subgrid_forcing_vapor=subgrid_forcing_vapor,
                    forcing_temperature=self._locals.forcing.temperature,
                    forcing_vapor=self._locals.forcing.vapor,
                    forcing_boundary_layer_temperature=self._locals.forcing.boundary_layer_temperature,
                    forcing_boundary_layer_vapor=self._locals.forcing.boundary_layer_vapor,
                    forcing_moist_static_energy_tendency=self._locals.forcing.moist_static_energy_tendency,
                    plume_z_cloud_top_min=self._locals.plume.z_cloud_top_min,
                    plume_z_cloud_top_max=self._locals.plume.z_cloud_top_max,
                    plume_depth_min=self._locals.plume.depth_min,
                    plume_zkbmax=self._locals.plume.zkbmax,
                    plume_zcutdown=self._locals.plume.zcutdown,
                    plume_z_detr=self._locals.plume.z_detr,
                    plume_c0=self._locals.plume.c0,
                    closure_cap_max=self._locals.closure.cap_max,
                    closure_cap_max_increment=self._locals.closure.cap_max_increment,
                    closure_lambau_dp=self._locals.closure.lambau_dp,
                    closure_lambau_dn=self._locals.closure.lambau_dn,
                    plume_kbmax=self._locals.plume.kbmax,
                    stable_level_mid=stable_level_mid,
                    plume_ierr2=self._locals.plume.ierr2,
                    plume_ierr3=self._locals.plume.ierr3,
                    precipitation=precipitation,
                    downdraft_efficiency=downdraft_efficiency,
                    lightning_density=lightning_density,
                    forcing_timescale=self._locals.forcing.timescale,
                    closure_sigd=self._locals.closure.sigd,
                    closure_aa0=self._locals.closure.aa0,
                    closure_aa1=self._locals.closure.aa1,
                    closure_aa2=self._locals.closure.aa2,
                    closure_aa3=self._locals.closure.aa3,
                    closure_aa0_bl=self._locals.closure.aa0_bl,
                    closure_aa1_bl=self._locals.closure.aa1_bl,
                    closure_aa1_fa=self._locals.closure.aa1_fa,
                    closure_cin1=self._locals.closure.cin1,
                    closure_xk_x=self._locals.closure.xk_x,
                    closure_edt=self._locals.closure.edt,
                    closure_tau_bl=self._locals.closure.tau_bl,
                    closure_tau_ecmwf=self._locals.closure.tau_ecmwf,
                    closure_q_wetbulb=self._locals.closure.q_wetbulb,
                    closure_t_wetbulb=self._locals.closure.t_wetbulb,
                    closure_xf_dicycle=self._locals.closure.xf_dicycle,
                    closure_x_add_buoy=self._locals.closure.x_add_buoy,
                    closure_mbdt=self._locals.closure.mbdt,
                    closure_edtmin=self._locals.closure.edtmin,
                    closure_edtmax=self._locals.closure.edtmax,
                    closure_xf_ens=self._locals.closure.xf_ens,
                    closure_pr_ens=self._locals.closure.pr_ens,
                    plume_environment_height=plume_environment_height,
                    environment_z=self._locals.environment.z,
                    modified_environment_xz=self._locals.modified_environment.xz,
                    plume_hcdo=self._locals.plume.hcdo,
                    transport_cupclw=self._locals.transport.cupclw,
                    plume_qrcdo=self._locals.plume.qrcdo,
                    transport_hcot=self._locals.transport.hcot,
                    transport_c1d=self._locals.transport.c1d,
                    transport_evap_bcb=self._locals.transport.evap_bcb,
                    entrainment=entrainment,
                    transport_cd=self._locals.transport.cd,
                    grid_length=grid_length,
                    stochastic_multiplier=stochastic_multiplier,
                    error_code=error_code,
                    scale_dependence=scale_dependence,
                    closure_random=self._locals.closure.random,
                )

                # 2. Environmental thermodynamics & profiles.
                self._environmental_thermodynamics_and_profiles(
                    plume=plume,
                    error_code=error_code,
                    plume_environment_t=plume_environment_t,
                    plume_environment_vapor=plume_environment_vapor,
                    plume_environment_pressure=plume_environment_pressure,
                    environment_z=self._locals.environment.z,
                    environment_qes=self._locals.environment.qes,
                    environment_he=self._locals.environment.he,
                    environment_hes=self._locals.environment.hes,
                    forcing_temperature=self._locals.forcing.temperature,
                    forcing_vapor=self._locals.forcing.vapor,
                    plume_environment_height=plume_environment_height,
                    environment_qeso=self._locals.environment.qeso,
                    environment_heo=self._locals.environment.heo,
                    environment_heso=self._locals.environment.heso,
                    plume_environment_u=plume_environment_u,
                    plume_environment_v=plume_environment_v,
                    plume_surface_pressure=plume_surface_pressure,
                    plume_surface_topography=plume_surface_topography,
                    environment_qes_cup=self._locals.environment.qes_cup,
                    environment_q_cup=self._locals.environment.q_cup,
                    environment_he_cup=self._locals.environment.he_cup,
                    environment_hes_cup=self._locals.environment.hes_cup,
                    environment_z_cup=self._locals.environment.z_cup,
                    environment_p_cup=self._locals.environment.p_cup,
                    environment_gamma_cup=self._locals.environment.gamma_cup,
                    environment_t_cup=self._locals.environment.t_cup,
                    environment_u_cup=self._locals.environment.u_cup,
                    environment_v_cup=self._locals.environment.v_cup,
                    environment_qeso_cup=self._locals.environment.qeso_cup,
                    environment_qo_cup=self._locals.environment.qo_cup,
                    environment_heo_cup=self._locals.environment.heo_cup,
                    environment_heso_cup=self._locals.environment.heso_cup,
                    environment_zo_cup=self._locals.environment.zo_cup,
                    environment_po_cup=self._locals.environment.po_cup,
                    environment_gammao_cup=self._locals.environment.gammao_cup,
                    environment_tn_cup=self._locals.environment.tn_cup,
                    plume_environment_density=plume_environment_density,
                    cloud_pressure=cloud_pressure,
                    transport_rho_hydr=self._locals.transport.rho_hydr,
                    transport_p_liq_ice=self._locals.transport.p_liq_ice,
                    transport_melting_layer=self._locals.transport.melting_layer,
                    convection_fraction=convection_fraction,
                    surface_type=surface_type,
                )

                # 3. Convective triggering & vertical bounds.
                self._convective_triggering_and_vertical_bounds(
                    plume=plume,
                    error_code=error_code,
                    environment_zo_cup=self._locals.environment.zo_cup,
                    plume_surface_topography=plume_surface_topography,
                    plume_zkbmax=self._locals.plume.zkbmax,
                    plume_z_detr=self._locals.plume.z_detr,
                    environment_heo_cup=self._locals.environment.heo_cup,
                    plume_kbmax=self._locals.plume.kbmax,
                    plume_kdet=self._locals.plume.kdet,
                    updraft_origin_level=updraft_origin_level,
                    plume_environment_t=plume_environment_t,
                    plume_environment_pressure=plume_environment_pressure,
                    forcing_vapor=self._locals.forcing.vapor,
                    environment_po_cup=self._locals.environment.po_cup,
                    closure_p_cwv_ave=self._locals.closure.p_cwv_ave,
                    plume_environment_buoyancy=plume_environment_buoyancy,
                    work_function_inhibition=work_function_inhibition,
                    closure_x_add_buoy=self._locals.closure.x_add_buoy,
                    closure_cap_max=self._locals.closure.cap_max,
                    closure_cap_max_increment=self._locals.closure.cap_max_increment,
                    work_function_0=work_function_0,
                    work_function_2=work_function_2,
                    work_function_3=work_function_3,
                    entrainment=entrainment,
                    pbl_level=pbl_level,
                    ocean_fraction=ocean_fraction,
                    environment_q_cup=self._locals.environment.q_cup,
                    environment_t_cup=self._locals.environment.t_cup,
                    environment_p_cup=self._locals.environment.p_cup,
                    environment_z_cup=self._locals.environment.z_cup,
                    plume_environment_temperature_perturbation=plume_environment_temperature_perturbation,
                    forcing_vapor_excess=self._locals.forcing.vapor_excess,
                    forcing_temperature_excess=self._locals.forcing.temperature_excess,
                    lcl_level=lcl_level,
                    grid_length=grid_length,
                    plume_environment_omega=plume_environment_omega,
                    plume_environment_density=plume_environment_density,
                    environment_he_cup=self._locals.environment.he_cup,
                    closure_hkb=self._locals.closure.hkb,
                    closure_hkbo=self._locals.closure.hkbo,
                )

                # 4. Updraft plume model & boundary determination.
                # Remaining parameterization sections and post-call plume work are not implemented.
