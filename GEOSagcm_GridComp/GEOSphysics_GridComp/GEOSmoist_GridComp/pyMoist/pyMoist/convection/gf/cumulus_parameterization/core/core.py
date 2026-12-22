from collections.abc import Iterable

from ndsl import Local, NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log
from ndsl.dsl.typing import Int

from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.closure_and_cloud_work_function import ClosureAndCloudWorkFunction
from pyMoist.convection.gf.cumulus_parameterization.core.convective_triggering_and_vertical_bounds import ConvectiveTriggeringAndVerticalBounds
from pyMoist.convection.gf.cumulus_parameterization.core.downdraft_plume_model import DowndraftPlumeModel
from pyMoist.convection.gf.cumulus_parameterization.core.environmental_feedbacks_and_mass_conservation import EnvironmentalFeedbacksAndMassConservation
from pyMoist.convection.gf.cumulus_parameterization.core.environmental_thermodynamics_and_profiles import EnvironmentalThermodynamicsAndProfiles
from pyMoist.convection.gf.cumulus_parameterization.core.grid_scale_feedbacks_and_chemistry_transport import (
    ChemistryTransport,
    GridScaleFeedbacksAndChemistryTransport,
)
from pyMoist.convection.gf.cumulus_parameterization.core.locals import (
    ENSEMBLE_DIM,
    FORCING_ENSEMBLE_DIM,
    SHALLOW_ENSEMBLE_DIM,
    TENDENCY_DIM,
    CumulusParameterizationCoreLocals,
)
from pyMoist.convection.gf.cumulus_parameterization.core.scheme_parameters_and_initialization import SchemeParametersAndInitialization
from pyMoist.convection.gf.cumulus_parameterization.core.updraft_plume_model_and_boundary_determination import UpdraftPlumeModelAndBoundaryDetermination


class CumulusParameterizationCore(NDSLRuntime):
    """Coordinate the plume loop and the sections of the cumulus parameterization core."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        quantity_factory: QuantityFactory,
        config: GFConfig,
        scheme_config: CumulusParameterizationConfig,
        use_gcc_washout: Iterable[bool],
    ) -> None:
        """Allocate scratch for the plume loop.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate scratch fields.
            config: GF interface and shared-physics settings.
            scheme_config: Cumulus parameterization scheme controls.
            use_gcc_washout: Per-species GEOS-Chem washout flags, required for tracer transport.
        """
        super().__init__(stencil_factory)
        ndsl_log.warning("Cumulus parameterization plume core is not implemented; results are incomplete.")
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
        # 1. Scheme parameters & initialization.
        self._scheme_parameters_and_initialization = SchemeParametersAndInitialization(stencil_factory, config, scheme_config)

        # 2. Environmental thermodynamics & profiles.
        self._environmental_thermodynamics_and_profiles = EnvironmentalThermodynamicsAndProfiles(stencil_factory, quantity_factory, config, scheme_config)

        # 3. Convective triggering & vertical bounds.
        self._convective_triggering_and_vertical_bounds = ConvectiveTriggeringAndVerticalBounds(stencil_factory, quantity_factory, config, scheme_config)

        # 4. Updraft plume model & boundary determination.
        self._updraft_plume_model_and_boundary_determination = UpdraftPlumeModelAndBoundaryDetermination(
            stencil_factory, quantity_factory, config, scheme_config
        )

        # 5. Downdraft plume model.
        self._downdraft_plume_model = DowndraftPlumeModel(stencil_factory, quantity_factory, scheme_config)

        # 6. Closure & cloud work function (CAPE/CIN).
        self._closure_and_cloud_work_function = ClosureAndCloudWorkFunction(stencil_factory, config, scheme_config)

        # 7. Environmental feedbacks & mass conservation.
        self._environmental_feedbacks_and_mass_conservation = EnvironmentalFeedbacksAndMassConservation(
            stencil_factory, quantity_factory, config, scheme_config
        )

        # 8. Grid-scale feedbacks & chemistry transport.
        self._grid_scale_feedbacks_and_chemistry_transport = GridScaleFeedbacksAndChemistryTransport(stencil_factory, quantity_factory, config, scheme_config)
        self._chemistry_transport = (
            ChemistryTransport(stencil_factory, quantity_factory, config, use_gcc_washout)
            if config.USE_TRACER_TRANSP == 1
            else None
        )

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
        cloud_base_level: Local,
        cloud_top_level: Local,
        stable_level: Local,
        updraft_mass_flux: Local,
        updraft_entrainment: Local,
        updraft_detrainment: Local,
        ccn: Local,
        velocity_scale: Local,
        updraft_condensate: Local,
        updraft_precipitation: Local,
        integrated_precipitation: Local,
        deep_velocity: Local,
        shallow_velocity: Local,
        mid_velocity: Local,
        downdraft_origin_level: Local,
        downdraft_mass_flux: Local,
        downdraft_entrainment: Local,
        downdraft_detrainment: Local,
        downdraft_precipitation: Local,
        timescale_boundary_layer: Local,
        timescale_deep: Local,
        timescale_mid: Local,
        work_function_1: Local,
        cloud_base_mass_flux: Local,
        updraft_temperature: Local,
        plume_t_tendency: Local,
        plume_vapor_tendency: Local,
        plume_condensate_tendency: Local,
        plume_u_tendency: Local,
        plume_v_tendency: Local,
        plume_buoyancy_tendency: Local,
        evaporation_sublimation: Local,
        precipitation_flux: Local,
        precipitation_rate: Local,
        chemistry: Local,
        tracer_scavenging_fraction: Local,
        tracer_henry_constants: Local,
        tracer_tendency_deep: Local,
        tracer_tendency_mid: Local,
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
            cloud_base_level: Output zero-based cloud base by plume. Shape: [I, J, PLUME].
            cloud_top_level: Output zero-based cloud top by plume. Shape: [I, J, PLUME].
            stable_level: Output zero-based stable level by plume. Shape: [I, J, PLUME].
            updraft_mass_flux: Input/output normalized updraft mass flux. Shape: [I, J, K, PLUME].
            updraft_entrainment: Input/output lateral updraft entrainment. Shape: [I, J, K, PLUME].
            updraft_detrainment: Input/output lateral updraft detrainment. Shape: [I, J, K, PLUME].
            ccn: Input cloud condensation nuclei concentration [cm-3]. Shape: [I, J, K].
            velocity_scale: Input boundary-layer velocity scale [m s-1]. Shape: [I, J].
            updraft_condensate: Input/output retained condensate. Shape: [I, J, K, PLUME].
            updraft_precipitation: Input/output normalized precipitation. Shape: [I, J, K, PLUME].
            integrated_precipitation: Input/output integrated precipitation. Shape: [I, J, PLUME].
            deep_velocity: Input/output deep-plume vertical velocity [m s-1]. Shape: [I, J, K].
            shallow_velocity: Input/output shallow-plume vertical velocity [m s-1]. Shape: [I, J, K].
            mid_velocity: Input/output mid-plume vertical velocity [m s-1]. Shape: [I, J, K].
            downdraft_origin_level: Output zero-based origin by plume. Shape: [I, J, PLUME].
            downdraft_mass_flux: Input/output forced mass flux by plume. Shape: [I, J, K, PLUME].
            downdraft_entrainment: Output forced mass entrainment by plume. Shape: [I, J, K, PLUME].
            downdraft_detrainment: Output forced mass detrainment by plume. Shape: [I, J, K, PLUME].
            downdraft_precipitation: Output normalized evaporation by plume. Shape: [I, J, K, PLUME].
            timescale_boundary_layer: Output boundary-layer timescale [s]. Shape: [I, J].
            timescale_deep: Input/output deep-plume timescale [s]. Shape: [I, J].
            timescale_mid: Input/output mid-plume timescale [s]. Shape: [I, J].
            work_function_1: Input/output deep forced cloud work [J kg-1]. Shape: [I, J].
            cloud_base_mass_flux: Output cloud-base mass flux by plume. Shape: [I, J, PLUME].
            updraft_temperature: Output updraft temperature by plume [K]. Shape: [I, J, K, PLUME].
            plume_t_tendency: Output temperature tendency by plume. Shape: [I, J, K, PLUME].
            plume_vapor_tendency: Output vapor tendency by plume. Shape: [I, J, K, PLUME].
            plume_condensate_tendency: Output condensate tendency by plume. Shape: [I, J, K, PLUME].
            plume_u_tendency: Output zonal momentum tendency by plume. Shape: [I, J, K, PLUME].
            plume_v_tendency: Output meridional momentum tendency by plume. Shape: [I, J, K, PLUME].
            plume_buoyancy_tendency: Output buoyancy tendency by plume. Shape: [I, J, K, PLUME].
            evaporation_sublimation: Input/output accumulated evaporation. Shape: [I, J, K].
            precipitation_flux: Input/output deep precipitation flux. Shape: [I, J, K].
            precipitation_rate: Input/output total precipitation rate. Shape: [I, J].
            chemistry: Input bottom-to-top environmental tracer mixing ratios.
            tracer_scavenging_fraction: Input scavenging efficiency per tracer.
            tracer_henry_constants: Input Henry-law coefficients per tracer.
            tracer_tendency_deep: Input/output deep-plume tracer tendency.
            tracer_tendency_mid: Input/output congestus tracer tendency.
        """
        # Cumulus parameterization driver: iterate over deep, mid, and shallow plumes.
        for ii_plume in range(constants.NUMBER_OF_PLUMES):
            # Set processing order and skip inactive plumes.
            if ii_plume == 0:
                plume = Int(constants.SHALLOW)
            elif self._scheme_config.general.SH_MD_DP:
                if ii_plume == 1:
                    plume = Int(constants.MID)
                else:
                    plume = Int(constants.DEEP)
            else:
                if ii_plume == 1:
                    plume = Int(constants.DEEP)
                else:
                    plume = Int(constants.MID)
            if (
                (plume == constants.DEEP and self._config.DEEP == self._scheme_config.internal.ON)
                or (plume == constants.SHALLOW and self._config.SHALLOW == self._scheme_config.internal.ON)
                or (plume == constants.MID and self._config.CONGESTUS == self._scheme_config.internal.ON)
            ):
                # Cumulus parameterization driver preparation; 1. Scheme parameters & initialization.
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
                self._updraft_plume_model_and_boundary_determination(
                    plume=plume,
                    error_code=error_code,
                    lcl_level=lcl_level,
                    forced_vapor_cloud=self._locals.environment.qo_cup,
                    forced_saturation_vapor_cloud=self._locals.environment.qeso_cup,
                    forced_pressure_cloud=self._locals.environment.po_cup,
                    entrainment=entrainment,
                    detrainment=self._locals.transport.cd,
                    origin_level=updraft_origin_level,
                    max_origin_level=self._locals.plume.kbmax,
                    cloud_base=cloud_base_level,
                    cloud_top=cloud_top_level,
                    start_level=self._locals.plume.start_level,
                    cap_max=self._locals.closure.cap_max,
                    cap_increment=self._locals.closure.cap_max_increment,
                    ocean_fraction=ocean_fraction,
                    pressure=plume_environment_pressure,
                    cloud_height=self._locals.environment.zo_cup,
                    energy_cloud=self._locals.environment.he_cup,
                    environment_energy=self._locals.environment.he,
                    saturated_energy_cloud=self._locals.environment.hes_cup,
                    forced_energy=self._locals.environment.heo,
                    forced_energy_cloud=self._locals.environment.heo_cup,
                    forced_saturation_energy_cloud=self._locals.environment.heso_cup,
                    forced_vapor=self._locals.forcing.vapor,
                    saturation_vapor=self._locals.environment.qeso,
                    temperature_perturbation=plume_environment_temperature_perturbation,
                    vapor_excess=self._locals.forcing.vapor_excess,
                    temperature_excess=self._locals.forcing.temperature_excess,
                    additive_buoyancy=self._locals.closure.x_add_buoy,
                    source_energy=self._locals.closure.hkb,
                    forced_source_energy=self._locals.closure.hkbo,
                    negative_buoyancy_depth=self._locals.closure.depth_neg_buoy,
                    base_relative_humidity=self._locals.closure.frh_bcon,
                    scale_dependence=scale_dependence,
                    downdraft_rate=self._locals.transport.mentrd_rate,
                    downdraft_detrainment=self._locals.transport.cdd,
                    downdraft_scale=self._locals.closure.sigd,
                    stable_level_limit=stable_level_mid,
                    stable_level=stable_level,
                    energy_profile=self._locals.transport.hcot,
                    min_top_height=self._locals.plume.z_cloud_top_min,
                    max_top_height=self._locals.plume.z_cloud_top_max,
                    min_depth=self._locals.plume.depth_min,
                    pbl_level=pbl_level,
                    surface_pressure=plume_surface_pressure,
                    cloud_u=self._locals.environment.u_cup,
                    cloud_v=self._locals.environment.v_cup,
                    environment_u=plume_environment_u,
                    environment_v=plume_environment_v,
                    random=self._locals.closure.random,
                    momentum_factor=self._locals.closure.lambau_dp,
                    mass_flux=self._locals.plume.zuo,
                    current_flux=self._locals.plume.zu,
                    modified_flux=self._locals.plume.xzu,
                    forced_entrainment=self._locals.plume.up_massentro,
                    forced_detrainment=self._locals.plume.up_massdetro,
                    mass_entrainment=self._locals.plume.up_massentr,
                    mass_detrainment=self._locals.plume.up_massdetr,
                    momentum_entrainment=self._locals.plume.up_massentru,
                    momentum_detrainment=self._locals.plume.up_massdetru,
                    energy=self._locals.plume.hc,
                    forced_cloud_energy=self._locals.plume.hco,
                    updraft_u=self._locals.plume.uc,
                    updraft_v=self._locals.plume.vc,
                    buoyancy=self._locals.plume.dbyo,
                    current_buoyancy=self._locals.plume.dby,
                    stored_mass_flux=updraft_mass_flux,
                    stored_entrainment=updraft_entrainment,
                    stored_detrainment=updraft_detrainment,
                    c1d=self._locals.transport.c1d,
                    ccn=ccn,
                    convection_fraction=convection_fraction,
                    surface_type=surface_type,
                    velocity_scale=velocity_scale,
                    forced_temperature_cloud=self._locals.environment.tn_cup,
                    temperature_cloud=self._locals.environment.t_cup,
                    gamma_cloud=self._locals.environment.gammao_cup,
                    updraft_vapor=self._locals.plume.qco,
                    updraft_condensate=updraft_condensate,
                    updraft_precipitation=updraft_precipitation,
                    integrated_precipitation=integrated_precipitation,
                    condensate_before_rain=self._locals.transport.clw_all,
                    updraft_temperature=self._locals.transport.tempco,
                    condensate_integral=self._locals.closure.psum,
                    condensate_integral_h=self._locals.closure.psumh,
                    mean_velocity=self._locals.closure.vvel1d,
                    deep_velocity=deep_velocity,
                    shallow_velocity=shallow_velocity,
                    mid_velocity=mid_velocity,
                    liquid_fraction=self._locals.transport.p_liq_ice,
                    effective_liquid_fraction=self._locals.transport.p_liq_eff,
                    effective_ice_fraction=self._locals.transport.pice_cloud_eff,
                    melting=self._locals.transport.melting,
                    convective_cloud_water=self._locals.transport.cupclw,
                )

                # 5. Downdraft plume model.
                self._downdraft_plume_model(
                    plume=plume,
                    error=error_code,
                    updraft_origin=updraft_origin_level,
                    cloud_base=cloud_base_level,
                    cloud_top=cloud_top_level,
                    detrainment_level=self._locals.plume.kdet,
                    max_height=self._locals.plume.zcutdown,
                    min_depth=self._locals.plume.depth_min,
                    topography=plume_surface_topography,
                    height=self._locals.environment.zo_cup,
                    saturation_energy=self._locals.environment.heso_cup,
                    height_limit=self._locals.plume.kzdown,
                    downdraft_origin=downdraft_origin_level,
                    surface_pressure=plume_surface_pressure,
                    ocean_fraction=ocean_fraction,
                    pressure=self._locals.environment.po_cup,
                    momentum_factor=self._locals.closure.lambau_dn,
                    rate=self._locals.transport.mentrd_rate,
                    detrainment_rate=self._locals.transport.cdd,
                    stored_flux=downdraft_mass_flux,
                    current_flux=self._locals.plume.zd,
                    modified_flux=self._locals.plume.xzd,
                    forced_entrainment=downdraft_entrainment,
                    forced_detrainment=downdraft_detrainment,
                    entrainment=self._locals.plume.dd_massentr,
                    detrainment=self._locals.plume.dd_massdetr,
                    momentum_entrainment=self._locals.plume.dd_massentru,
                    momentum_detrainment=self._locals.plume.dd_massdetru,
                    environment_energy=self._locals.environment.heo,
                    cloud_u=self._locals.environment.u_cup,
                    cloud_v=self._locals.environment.v_cup,
                    environment_u=plume_environment_u,
                    environment_v=plume_environment_v,
                    energy=self._locals.plume.hcdo,
                    u=self._locals.plume.ucd,
                    v=self._locals.plume.vcd,
                    energy_excess=self._locals.plume.dbydo,
                    energy_integral=self._locals.closure.bud,
                    saturation_vapor=self._locals.environment.qeso_cup,
                    cloud_vapor=self._locals.environment.qo_cup,
                    environment_vapor=self._locals.forcing.vapor,
                    gamma=self._locals.environment.gammao_cup,
                    vapor=self._locals.plume.qcdo,
                    saturation=self._locals.plume.qrcdo,
                    precipitation=downdraft_precipitation,
                    available_precipitation=integrated_precipitation,
                    total_evaporation=self._locals.closure.pwevo,
                    moisture_buoyancy=self._locals.closure.bu,
                )

                # 6. Closure & cloud work function (CAPE/CIN).
                self._closure_and_cloud_work_function(
                    plume=plume,
                    updraft_origin=updraft_origin_level,
                    cloud_base=cloud_base_level,
                    cloud_top=cloud_top_level,
                    pbl_level=pbl_level,
                    height=self._locals.environment.z_cup,
                    forced_height=self._locals.environment.zo_cup,
                    mass_flux=self._locals.plume.zu,
                    forced_mass_flux=self._locals.plume.zuo,
                    buoyancy=self._locals.plume.dby,
                    forced_buoyancy=self._locals.plume.dbyo,
                    gamma=self._locals.environment.gamma_cup,
                    forced_gamma=self._locals.environment.gammao_cup,
                    temperature=self._locals.environment.t_cup,
                    forced_cloud_temperature=self._locals.environment.tn_cup,
                    velocity_scale=velocity_scale,
                    error=error_code,
                    work=self._locals.closure.aa0,
                    forced_work=self._locals.closure.aa1,
                    inhibition=self._locals.closure.cin0,
                    forced_inhibition=self._locals.closure.cin1,
                    downdraft_energy=self._locals.plume.hcdo,
                    downdraft_vapor=self._locals.plume.qcdo,
                    downdraft_temperature=self._locals.transport.tempcdo,
                    ocean_fraction=ocean_fraction,
                    topography=plume_surface_topography,
                    u=plume_environment_u,
                    v=plume_environment_v,
                    grid_length=grid_length,
                    mean_velocity=self._locals.closure.vvel1d,
                    scale_dependence=scale_dependence,
                    tau_bl=self._locals.closure.tau_bl,
                    tau_ecmwf=self._locals.closure.tau_ecmwf,
                    output_tau_bl=timescale_boundary_layer,
                    output_tau_deep=timescale_deep,
                    output_tau_mid=timescale_mid,
                    model_temperature=plume_environment_t,
                    model_vapor=plume_environment_vapor,
                    forced_model_temperature=self._locals.forcing.temperature,
                    forced_model_vapor=self._locals.forcing.vapor,
                    boundary_temperature=self._locals.forcing.boundary_layer_temperature,
                    boundary_vapor=self._locals.forcing.boundary_layer_vapor,
                    work_bl=self._locals.closure.aa1_bl,
                    work_fa=self._locals.closure.aa1_fa,
                    work_zero_bl=self._locals.closure.aa0_bl,
                )

                # 7. Environmental feedbacks & mass conservation.
                self._environmental_feedbacks_and_mass_conservation(
                    plume=plume,
                    error=error_code,
                    cloud_base=cloud_base_level,
                    cloud_top=cloud_top_level,
                    u=plume_environment_u,
                    v=plume_environment_v,
                    height=self._locals.environment.zo,
                    pressure=plume_environment_pressure,
                    updraft_precipitation=integrated_precipitation,
                    downdraft_evaporation=self._locals.closure.pwevo,
                    minimum_efficiency=self._locals.closure.edtmin,
                    maximum_efficiency=self._locals.closure.edtmax,
                    downdraft_scale=self._locals.closure.sigd,
                    efficiency=self._locals.closure.edt,
                    ensemble_efficiency=self._locals.closure.edtc,
                    scaled_efficiency=downdraft_efficiency,
                    updraft_flux=self._locals.plume.zuo,
                    downdraft_flux=downdraft_mass_flux,
                    environment_flux=self._locals.transport.zenv,
                    cloud_pressure=self._locals.environment.po_cup,
                    cloud_height=self._locals.environment.zo_cup,
                    updraft_u=self._locals.plume.uc,
                    updraft_v=self._locals.plume.vc,
                    downdraft_u=self._locals.plume.ucd,
                    downdraft_v=self._locals.plume.vcd,
                    cloud_u=self._locals.environment.u_cup,
                    cloud_v=self._locals.environment.v_cup,
                    updraft_energy=self._locals.plume.hco,
                    downdraft_energy=self._locals.plume.hcdo,
                    environment_energy=self._locals.environment.heo_cup,
                    updraft_vapor=self._locals.plume.qco,
                    downdraft_vapor=self._locals.plume.qcdo,
                    environment_vapor=self._locals.environment.qo_cup,
                    updraft_condensate=updraft_condensate,
                    updraft_rain=updraft_precipitation,
                    downdraft_rain=downdraft_precipitation,
                    updraft_detrainment=self._locals.plume.up_massdetro,
                    downdraft_detrainment=downdraft_detrainment,
                    downdraft_buoyancy=self._locals.plume.dbydo,
                    c1d=self._locals.transport.c1d,
                    melting=self._locals.transport.melting,
                    tendency_u=self._locals.transport.dellu,
                    tendency_v=self._locals.transport.dellv,
                    tendency_energy=self._locals.transport.dellah,
                    tendency_vapor=self._locals.transport.dellaq,
                    tendency_condensate=self._locals.transport.dellaqc,
                    tendency_buoyancy=self._locals.transport.dellabuoy,
                    subsidence_energy=self._locals.transport.subten_h,
                    subsidence_vapor=self._locals.transport.subten_q,
                    mass_flux_factor=self._locals.closure.mbdt,
                    model_energy=self._locals.environment.heo,
                    model_vapor=self._locals.forcing.vapor,
                    model_temperature=self._locals.forcing.temperature,
                    liquid_fraction=self._locals.transport.p_liq_ice,
                    tendency_temperature=self._locals.transport.dellat,
                    subsidence_temperature=self._locals.transport.subten_t,
                    modified_energy=self._locals.modified_environment.xhe,
                    modified_vapor=self._locals.modified_environment.xq,
                    modified_temperature=self._locals.modified_environment.xt,
                )

                if plume != constants.SHALLOW:
                    self._environmental_feedbacks_and_mass_conservation.complete_closure(
                        plume=plume,
                        error=error_code,
                        updraft_origin=updraft_origin_level,
                        start_level=self._locals.plume.start_level,
                        lcl=lcl_level,
                        cloud_base=cloud_base_level,
                        cloud_top=cloud_top_level,
                        pbl_level=pbl_level,
                        ocean_fraction=ocean_fraction,
                        pressure=plume_environment_pressure,
                        surface_pressure=plume_surface_pressure,
                        topography=plume_surface_topography,
                        u=plume_environment_u,
                        v=plume_environment_v,
                        tendency_energy=self._locals.transport.dellah,
                        mass_flux_factor=self._locals.closure.mbdt,
                        forced_source_energy=self._locals.closure.hkbo,
                        modified_source_energy=self._locals.closure.xhkb,
                        modified_height=self._locals.modified_environment.xz,
                        modified_temperature=self._locals.modified_environment.xt,
                        modified_vapor=self._locals.modified_environment.xq,
                        modified_saturation=self._locals.modified_environment.xqes,
                        modified_energy=self._locals.modified_environment.xhe,
                        modified_saturated_energy=self._locals.modified_environment.xhes,
                        cloud_saturation=self._locals.modified_environment.xqes_cup,
                        cloud_vapor=self._locals.modified_environment.xq_cup,
                        cloud_energy=self._locals.modified_environment.xhe_cup,
                        cloud_saturated_energy=self._locals.modified_environment.xhes_cup,
                        cloud_height=self._locals.modified_environment.xz_cup,
                        cloud_pressure=self._locals.environment.po_cup,
                        cloud_gamma=self._locals.environment.gamma_cup,
                        cloud_temperature=self._locals.modified_environment.xt_cup,
                        cloud_u=self._locals.environment.u_cup,
                        cloud_v=self._locals.environment.v_cup,
                        modified_flux=self._locals.plume.xzu,
                        updraft_entrainment=self._locals.plume.up_massentro,
                        updraft_detrainment=self._locals.plume.up_massdetro,
                        liquid_fraction=self._locals.transport.p_liq_ice,
                        condensate=updraft_condensate,
                        modified_cloud_energy=self._locals.plume.xhc,
                        modified_buoyancy=self._locals.plume.xdby,
                        modified_work=self._locals.closure.xaa0,
                        efficiency=downdraft_efficiency,
                        autoconversion=self._locals.plume.c0,
                        updraft_rain=updraft_precipitation,
                        downdraft_rain=downdraft_precipitation,
                        precipitation_ensemble=self._locals.closure.pr_ens,
                        error2=self._locals.plume.ierr2,
                        error3=self._locals.plume.ierr3,
                        deep_ensemble=self._locals.closure.xf_ens,
                        mid_ensemble=self._locals.closure.xff_mid,
                        omega=plume_environment_omega,
                        forced_vapor=self._locals.forcing.vapor,
                        forcing_energy=self._locals.forcing.moist_static_energy_tendency,
                        forced_cloud_energy=self._locals.plume.hco,
                        forced_cloud_environment_energy=self._locals.environment.heo_cup,
                        velocity_scale=velocity_scale,
                        work=self._locals.closure.aa0,
                        forced_work=self._locals.closure.aa1,
                        boundary_work=self._locals.closure.aa1_bl,
                        adjustment_time=self._locals.closure.tau_ecmwf,
                        moisture_convergence=self._locals.closure.mconv,
                        diurnal_adjustment=self._locals.closure.xf_dicycle,
                        effective_rain=self._locals.transport.pwo_eff,
                    )

                    # 8. Grid-scale feedbacks and plume-loop precipitation.
                    self._grid_scale_feedbacks_and_chemistry_transport(
                        plume=plume,
                        error=error_code,
                        cloud_base=cloud_base_level,
                        cloud_top=cloud_top_level,
                        cloud_pressure=self._locals.environment.po_cup,
                        cloud_height=self._locals.environment.zo_cup,
                        u=plume_environment_u,
                        v=plume_environment_v,
                        cloud_energy=self._locals.plume.hco,
                        updraft_vapor=self._locals.plume.qco,
                        environment_vapor=self._locals.environment.qo_cup,
                        saturation_vapor=self._locals.environment.qes_cup,
                        surface_pressure=plume_surface_pressure,
                        convection_fraction=convection_fraction,
                        scale=scale_dependence,
                        diurnal_adjustment=self._locals.closure.xf_dicycle,
                        ensemble=self._locals.closure.xf_ens,
                        ensemble_precipitation=self._locals.closure.pr_ens,
                        mid_closure=self._locals.closure.xff_mid,
                        normalized_rain=self._locals.transport.pwo_eff,
                        updraft_rain=updraft_precipitation,
                        downdraft_rain=downdraft_precipitation,
                        efficiency=downdraft_efficiency,
                        tendency_t=self._locals.transport.dellat,
                        tendency_vapor=self._locals.transport.dellaq,
                        tendency_condensate=self._locals.transport.dellaqc,
                        tendency_u=self._locals.transport.dellu,
                        tendency_v=self._locals.transport.dellv,
                        tendency_buoyancy=self._locals.transport.dellabuoy,
                        mass_flux=cloud_base_mass_flux,
                        precipitation=precipitation,
                        output_t=plume_t_tendency,
                        output_vapor=plume_vapor_tendency,
                        output_condensate=plume_condensate_tendency,
                        output_u=plume_u_tendency,
                        output_v=plume_v_tendency,
                        output_buoyancy=plume_buoyancy_tendency,
                        precipitation_flux=self._locals.transport.prec_flx,
                        evaporation_flux=self._locals.transport.evap_flx,
                        evaporation_below_cloud=self._locals.transport.evap_bcb,
                        accumulated_evaporation=evaporation_sublimation,
                        deep_precipitation_flux=precipitation_flux,
                        updraft_temperature=updraft_temperature,
                        subsidence_energy=self._locals.transport.subten_h,
                        subsidence_vapor=self._locals.transport.subten_q,
                        subsidence_temperature=self._locals.transport.subten_t,
                        initial_work=self._locals.closure.aa0,
                        forced_work=self._locals.closure.aa1,
                        output_initial_work=work_function_0,
                        output_forced_work=work_function_1,
                        precipitation_rate=precipitation_rate,
                    )
                    if self._chemistry_transport is not None:
                        self._chemistry_transport(
                            plume=plume,
                            error=error_code,
                            source_level=updraft_origin_level,
                            downdraft_start=downdraft_origin_level,
                            cloud_top=cloud_top_level,
                            ocean_fraction=ocean_fraction,
                            pressure=plume_environment_pressure,
                            cloud_pressure=self._locals.environment.po_cup,
                            cloud_height=self._locals.environment.zo_cup,
                            cloud_temperature=self._locals.transport.tempco,
                            cloud_condensate=updraft_condensate,
                            deep_velocity=deep_velocity,
                            mid_velocity=mid_velocity,
                            base_mass_flux=cloud_base_mass_flux,
                            efficiency=downdraft_efficiency,
                            environment_flux=self._locals.transport.zenv,
                            updraft_flux=self._locals.plume.zuo,
                            updraft_entrainment=self._locals.plume.up_massentro,
                            updraft_detrainment=self._locals.plume.up_massdetro,
                            stored_updraft_flux=updraft_mass_flux,
                            stored_updraft_entrainment=updraft_entrainment,
                            stored_updraft_detrainment=updraft_detrainment,
                            downdraft_flux=downdraft_mass_flux,
                            downdraft_entrainment=downdraft_entrainment,
                            downdraft_detrainment=downdraft_detrainment,
                            updraft_rain=updraft_precipitation,
                            downdraft_rain=downdraft_precipitation,
                            integrated_rain=integrated_precipitation,
                            integrated_evaporation=self._locals.closure.pwevo,
                            chemistry=chemistry,
                            scavenging_fraction=tracer_scavenging_fraction,
                            henry_constants=tracer_henry_constants,
                            tendency_deep=tracer_tendency_deep,
                            tendency_mid=tracer_tendency_mid,
                        )
