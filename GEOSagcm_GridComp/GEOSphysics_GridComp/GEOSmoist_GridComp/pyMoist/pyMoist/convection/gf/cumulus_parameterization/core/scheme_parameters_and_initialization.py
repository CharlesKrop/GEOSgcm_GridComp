from ndsl import NDSLRuntime, StencilFactory, ndsl_log
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import FORWARD, IJ, PARALLEL, Field, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntFieldIJ

from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import CumulusParameterizationConfig, InternalHardcodedConstants
from pyMoist.convection.gf.cumulus_parameterization.core.locals import CumulusParameterizationCoreLocals
from pyMoist.convection.gf.cumulus_parameterization.locals import CumulusParameterizationLocals
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldIJPlume, FloatFieldPlume, IntFieldIJPlume
from pyMoist.shared.atmos_recipes import sigma


FloatFieldIJEnsemble = Field[IJ, (Float, InternalHardcodedConstants().ENSDIM)]


def _trigger_excess(
    plume: Int,
    use_excess_deep: Int,
    use_excess_shallow: Int,
    use_excess_mid: Int,
    ocean_fraction: FloatFieldIJ,
    temperature_excess: FloatFieldIJ,
    vapor_excess: FloatFieldIJ,
    plume_temperature_excess: FloatFieldIJ,
    plume_vapor_excess: FloatFieldIJ,
) -> None:
    """Set up temperature and moisture excess for the trigger.

    Args:
        plume: Plume index in deep, shallow, mid order.
        use_excess_deep: Deep-plume excess selector.
        use_excess_shallow: Shallow-plume excess selector.
        use_excess_mid: Mid-plume excess selector.
        ocean_fraction: Input ocean fraction.
        temperature_excess: Input surface temperature excess [K].
        vapor_excess: Input surface vapor excess [kg kg-1].
        plume_temperature_excess: Output plume temperature excess [K].
        plume_vapor_excess: Output plume vapor excess [kg kg-1].
    """
    with computation(FORWARD), interval(0, 1):
        if plume == 0:
            use_excess = use_excess_deep
        elif plume == 1:
            use_excess = use_excess_shallow
        else:
            use_excess = use_excess_mid
        if use_excess == 0:
            plume_temperature_excess = 0.0
            plume_vapor_excess = 0.0
        elif use_excess == 1:
            plume_temperature_excess = temperature_excess
            plume_vapor_excess = vapor_excess
        elif use_excess == 2:
            plume_temperature_excess = max(0.2, temperature_excess)
            plume_vapor_excess = max(1.0e-4, vapor_excess)
        else:
            # Land-ocean split for thermodynamic trigger.
            if ocean_fraction > 0.5:
                plume_temperature_excess = max(0.05, temperature_excess)
                plume_vapor_excess = max(1.0e-5, vapor_excess)
            else:
                plume_temperature_excess = max(0.2, temperature_excess)
                plume_vapor_excess = max(1.0e-4, vapor_excess)


def _thermodynamic_forcing(
    dt: Float,
    temperature: FloatField,
    vapor: FloatField,
    grid_temperature_tendency: FloatField,
    grid_vapor_tendency: FloatField,
    pbl_temperature_tendency: FloatField,
    pbl_vapor_tendency: FloatField,
    forced_temperature: FloatField,
    forced_vapor: FloatField,
    pbl_temperature: FloatField,
    pbl_vapor: FloatField,
    moist_static_energy_tendency: FloatField,
) -> None:
    """Apply implicit PBL/radiation tendencies to thermodynamic profiles.

    Profiles use bottom-to-top indexing; the final level is outside ``ktf``.

    Args:
        dt: Convection timestep [s].
        temperature: Input environmental temperature [K].
        vapor: Input environmental vapor [kg kg-1].
        grid_temperature_tendency: Input grid-scale temperature tendency [K s-1].
        grid_vapor_tendency: Input grid-scale vapor tendency [kg kg-1 s-1].
        pbl_temperature_tendency: Input PBL temperature tendency [K s-1].
        pbl_vapor_tendency: Input PBL vapor tendency [kg kg-1 s-1].
        forced_temperature: Output temperature including both forcings [K].
        forced_vapor: Output vapor including both forcings [kg kg-1].
        pbl_temperature: Output temperature with PBL forcing only [K].
        pbl_vapor: Output vapor with PBL forcing only [kg kg-1].
        moist_static_energy_tendency: Output moist-static-energy tendency [J kg-1 s-1].
    """
    from __externals__ import CP, SMALLER_QV, XLV

    with computation(PARALLEL), interval(0, -1):
        forced_temperature = temperature + (pbl_temperature_tendency + grid_temperature_tendency) * dt
        forced_vapor = max(SMALLER_QV, vapor + (pbl_vapor_tendency + grid_vapor_tendency) * dt)
        moist_static_energy_tendency = CP * (pbl_temperature_tendency + grid_temperature_tendency) + XLV * (pbl_vapor_tendency + grid_vapor_tendency)
        pbl_temperature = temperature + pbl_temperature_tendency * dt
        pbl_vapor = vapor + pbl_vapor_tendency * dt


def _physical_limits(
    plume: Int,
    moist_trigger: Int,
    cap_deep: Float,
    cap_shallow: Float,
    cap_mid: Float,
    lambda_deep: Float,
    lambda_mid: Float,
    lambda_shallow_down: Float,
    c0_deep: Float,
    c0_shallow: Float,
    c0_mid: Float,
    z_cloud_top_min: FloatFieldIJ,
    z_cloud_top_max: FloatFieldIJ,
    depth_min: FloatFieldIJ,
    zkbmax: FloatFieldIJ,
    zcutdown: FloatFieldIJ,
    z_detr: FloatFieldIJ,
    c0: FloatFieldIJ,
    cap_max: FloatFieldIJ,
    cap_max_increment: FloatFieldIJ,
    lambau_dp: FloatFieldIJ,
    lambau_dn: FloatFieldIJ,
) -> None:
    """Set convection physical limits and triggers for the current plume.

    Args:
        plume: Plume index in deep, shallow, mid order.
        moist_trigger: Relative-humidity capping trigger selector.
        cap_deep: Deep maximum inversion depth [hPa].
        cap_shallow: Shallow maximum inversion depth [hPa].
        cap_mid: Mid maximum inversion depth [hPa].
        lambda_deep: Deep momentum coefficient.
        lambda_mid: Mid momentum coefficient.
        lambda_shallow_down: Shallow and downdraft momentum coefficient.
        c0_deep: Deep autoconversion coefficient [m-1].
        c0_shallow: Shallow autoconversion coefficient [m-1].
        c0_mid: Mid autoconversion coefficient [m-1].
        z_cloud_top_min: Output minimum cloud-top height [m].
        z_cloud_top_max: Output maximum cloud-top height [m].
        depth_min: Output minimum cloud depth [m].
        zkbmax: Output maximum updraft origin height [m].
        zcutdown: Output maximum downdraft origin height [m].
        z_detr: Output downdraft detrainment depth [m].
        c0: Output plume autoconversion coefficient [m-1].
        cap_max: Output maximum inversion depth [hPa].
        cap_max_increment: Output inversion depth increment [hPa].
        lambau_dp: Output updraft momentum coefficient.
        lambau_dn: Output downdraft momentum coefficient.
    """
    from __externals__ import PGCON

    with computation(FORWARD), interval(0, 1):
        if plume == 0:
            z_cloud_top_min = 4500.0  # Must pass freezing level.
            z_cloud_top_max = 18000.0  # Tropopause bound.
            depth_min = 3000.0  # Needs deep instability.
            zkbmax = 3000.0  # Surface or low-level based.
            zcutdown = 5000.0  # Originates from mid-level dry air.
            z_detr = 1000.0  # Forms distinct cold pool in PBL.
            cap_max = cap_deep
            lambau_dp = lambda_deep
            lambau_dn = lambda_shallow_down
            c0 = c0_deep
            if moist_trigger != 0:
                cap_max_increment = 90.0
            else:
                cap_max_increment = 20.0
        elif plume == 2:
            z_cloud_top_min = 2000.0  # Mid-level cloud.
            z_cloud_top_max = 6000.0  # Allow congestus to reach about 500 hPa.
            depth_min = 1000.0  # Noticeable mid-layer depth.
            zkbmax = 4500.0  # Must be <= z_cloud_top_max - depth_min.
            zcutdown = 4000.0  # Shifted upward for the deeper congestus profile.
            z_detr = 1000.0  # Evaporates in deep sub-cloud layer.
            cap_max = cap_mid
            lambau_dp = lambda_mid
            lambau_dn = lambda_shallow_down
            c0 = c0_mid
            if moist_trigger != 0:
                cap_max_increment = 90.0
            else:
                cap_max_increment = 20.0
        else:
            z_cloud_top_min = 500.0  # Just needs to clear the LCL.
            z_cloud_top_max = 2500.0  # Capped by trade inversion.
            depth_min = 300.0  # Can be thin fair-weather cumulus.
            zkbmax = 1500.0  # Strictly PBL driven.
            zcutdown = 1500.0  # Very shallow if at all.
            z_detr = 300.0  # Small detrainment right at surface.
            cap_max = cap_shallow
            lambau_dp = lambda_shallow_down
            lambau_dn = lambda_shallow_down
            c0 = c0_shallow
            if moist_trigger != 0:
                cap_max_increment = 10.0
            else:
                cap_max_increment = 25.0
        if PGCON != 0.0:
            lambau_dp = 0.0
            lambau_dn = 0.0


def _initialize_columns(
    plume: Int,
    ocean_fraction: FloatFieldIJ,
    min_land_deep: Float,
    min_land_shallow: Float,
    min_land_mid: Float,
    min_ocean_deep: Float,
    min_ocean_shallow: Float,
    min_ocean_mid: Float,
    max_land_deep: Float,
    max_land_shallow: Float,
    max_land_mid: Float,
    max_ocean_deep: Float,
    max_ocean_shallow: Float,
    max_ocean_mid: Float,
    kbmax: IntFieldIJ,
    kstabm: IntFieldIJPlume,
    ierr2: IntFieldIJ,
    ierr3: IntFieldIJ,
    precipitation: FloatFieldIJPlume,
    edto: FloatFieldIJPlume,
    lightning: FloatFieldIJ,
    timescale: FloatFieldIJ,
    sigd: FloatFieldIJ,
    aa0: FloatFieldIJ,
    aa1: FloatFieldIJ,
    aa2: FloatFieldIJ,
    aa3: FloatFieldIJ,
    aa0_bl: FloatFieldIJ,
    aa1_bl: FloatFieldIJ,
    aa1_fa: FloatFieldIJ,
    cin1: FloatFieldIJ,
    xk_x: FloatFieldIJ,
    edt: FloatFieldIJ,
    tau_bl: FloatFieldIJ,
    tau_ecmwf: FloatFieldIJ,
    q_wetbulb: FloatFieldIJ,
    t_wetbulb: FloatFieldIJ,
    xf_dicycle: FloatFieldIJ,
    x_add_buoy: FloatFieldIJ,
    mbdt: FloatFieldIJ,
    edtmin: FloatFieldIJ,
    edtmax: FloatFieldIJ,
    xf_ens: FloatFieldIJEnsemble,  # type: ignore
    pr_ens: FloatFieldIJEnsemble,  # type: ignore
) -> None:
    """Initialize plume column work arrays and evaporation efficiency limits.

    Args:
        plume: Plume index in deep, shallow, mid order.
        ocean_fraction: Input ocean fraction.
        min_land_deep: Deep minimum land evaporation efficiency.
        min_land_shallow: Shallow minimum land evaporation efficiency.
        min_land_mid: Mid minimum land evaporation efficiency.
        min_ocean_deep: Deep minimum ocean evaporation efficiency.
        min_ocean_shallow: Shallow minimum ocean evaporation efficiency.
        min_ocean_mid: Mid minimum ocean evaporation efficiency.
        max_land_deep: Deep maximum land evaporation efficiency.
        max_land_shallow: Shallow maximum land evaporation efficiency.
        max_land_mid: Mid maximum land evaporation efficiency.
        max_ocean_deep: Deep maximum ocean evaporation efficiency.
        max_ocean_shallow: Shallow maximum ocean evaporation efficiency.
        max_ocean_mid: Mid maximum ocean evaporation efficiency.
        kbmax: Output zero-based maximum updraft origin level.
        kstabm: Input/output zero-based stable-level indices by plume.
        ierr2: Output secondary error code.
        ierr3: Output tertiary error code.
        precipitation: Input/output precipitation by plume.
        edto: Input/output downdraft efficiency by plume.
        lightning: Output lightning density.
        timescale: Output plume timescale [s].
        sigd: Output downdraft scale factor.
        aa0: Output initial cloud work function.
        aa1: Output cloud work function.
        aa2: Output work-function diagnostic.
        aa3: Output work-function diagnostic.
        aa0_bl: Output initial PBL cloud work function.
        aa1_bl: Output PBL cloud work function.
        aa1_fa: Output free-atmosphere cloud work function.
        cin1: Output convective inhibition.
        xk_x: Output modified level work value.
        edt: Output downdraft efficiency.
        tau_bl: Output boundary-layer timescale [s].
        tau_ecmwf: Output ECMWF timescale [s].
        q_wetbulb: Output wet-bulb vapor [kg kg-1].
        t_wetbulb: Output wet-bulb temperature [K].
        xf_dicycle: Output diurnal-cycle factor.
        x_add_buoy: Output additional buoyancy.
        mbdt: Output mass-flux numerical factor.
        edtmin: Output minimum evaporation efficiency.
        edtmax: Output maximum evaporation efficiency.
        xf_ens: Output ensemble mass fluxes, with ``ENSDIM`` members.
        pr_ens: Output ensemble precipitation values, with ``ENSDIM`` members.
    """
    from __externals__ import ENSDIM, k_end

    with computation(FORWARD), interval(0, 1):
        kbmax = 0
        kstabm[0, 0][plume] = k_end - 2
        ierr2 = 0
        ierr3 = 0
        precipitation[0, 0][plume] = 0.0
        edto[0, 0][plume] = 0.0
        lightning = 0.0
        timescale = 0.0
        sigd = 0.0
        aa0 = 0.0
        aa1 = 0.0
        aa2 = 0.0
        aa3 = 0.0
        aa0_bl = 0.0
        aa1_bl = 0.0
        aa1_fa = 0.0
        cin1 = 0.0
        xk_x = 0.0
        edt = 0.0
        tau_bl = 0.0
        tau_ecmwf = 0.0
        q_wetbulb = 0.0
        t_wetbulb = 0.0
        xf_dicycle = 0.0
        x_add_buoy = 0.0
        mbdt = 0.1
        member = 0
        while member < ENSDIM:
            xf_ens[0, 0][member] = 0.0  # type: ignore
            pr_ens[0, 0][member] = 0.0  # type: ignore
            member = member + 1

        # Evaporation efficiency limits (edtmin / edtmax).
        if ocean_fraction > 0.5:
            if plume == 0:
                edtmin = min_ocean_deep
                edtmax = max_ocean_deep
            elif plume == 1:
                edtmin = min_ocean_shallow
                edtmax = max_ocean_shallow
            else:
                edtmin = min_ocean_mid
                edtmax = max_ocean_mid
        else:
            if plume == 0:
                edtmin = min_land_deep
                edtmax = max_land_deep
            elif plume == 1:
                edtmin = min_land_shallow
                edtmax = max_land_shallow
            else:
                edtmin = min_land_mid
                edtmax = max_land_mid


def _initialize_profiles(
    plume: Int,
    entr_deep: Float,
    entr_shallow: Float,
    entr_mid: Float,
    height: FloatField,
    z: FloatField,
    xz: FloatField,
    hcdo: FloatField,
    cupclw: FloatField,
    qrcdo: FloatField,
    hcot: FloatField,
    c1d: FloatField,
    evap_bcb: FloatField,
    entrainment: FloatFieldPlume,
    cd: FloatField,
) -> None:
    """Initialize profiles and initial entrainment/detrainment estimates.

    Args:
        plume: Plume index in deep, shallow, mid order.
        entr_deep: Deep entrainment rate [m-1].
        entr_shallow: Shallow entrainment rate [m-1].
        entr_mid: Mid entrainment rate [m-1].
        height: Input bottom-to-top environmental height [m].
        z: Output environmental height work profile [m].
        xz: Output modified height work profile [m].
        hcdo: Output downdraft moist static energy.
        cupclw: Output convective cloud water.
        qrcdo: Output downdraft rainwater.
        hcot: Output cloud energy work profile.
        c1d: Output lateral detrainment work profile.
        evap_bcb: Output evaporation below cloud base.
        entrainment: Input/output entrainment profiles by plume [m-1].
        cd: Output detrainment profile [m-1].
    """
    with computation(PARALLEL), interval(...):
        z = height
        xz = height
        hcdo = 0.0
        cupclw = 0.0
        qrcdo = 0.0
        hcot = 0.0
        c1d = 0.0
        evap_bcb = 0.0
        if plume == 0:
            entrainment[0, 0, 0][plume] = entr_deep
            cd = entr_deep
        elif plume == 1:
            entrainment[0, 0, 0][plume] = entr_shallow
            cd = entr_shallow
        else:
            entrainment[0, 0, 0][plume] = entr_mid
            cd = entr_mid


def _scale_dependence(
    plume: Int,
    use_scale_dep: Int,
    sigma_dx: Float,
    sigma_exp: Float,
    grid_length: FloatFieldIJ,
    stochastic_multiplier: FloatFieldIJ,
    error_code: IntFieldIJPlume,
    scale_dependence: FloatFieldIJPlume,
) -> None:
    """Compute the scale dependence factor and flag invalid multipliers.

    Args:
        plume: Plume index in deep, shallow, mid order.
        use_scale_dep: Scale-dependence selector.
        sigma_dx: Shared sigma reference grid spacing [m].
        sigma_exp: Shared sigma exponent.
        grid_length: Input grid length [m].
        stochastic_multiplier: Input stochastic scale multiplier.
        error_code: Input/output plume error codes.
        scale_dependence: Input/output scale factors by plume.
    """
    with computation(FORWARD), interval(0, 1):
        scale_dependence[0, 0][plume] = 0.0
        if use_scale_dep == 0 or plume == 1:
            scale_dependence[0, 0][plume] = 1.0
        else:
            if stochastic_multiplier < 0.0:
                error_code[0, 0][plume] = 1
            if error_code[0, 0][plume] == 0:
                value = sigma(grid_length, sigma_dx, sigma_exp)
                if stochastic_multiplier != 1.0:
                    value = value ** (stochastic_multiplier * max(1.0, value))
                scale_dependence[0, 0][plume] = max(0.001, min(value, 1.0))


def _zero_random(random: FloatFieldIJ) -> None:
    """Set the non-stochastic plume perturbation to zero.

    Args:
        random: Output random perturbation.
    """
    with computation(FORWARD), interval(0, 1):
        random = 0.0


class SchemeParametersAndInitialization(NDSLRuntime):
    """Prepare a plume and initialize the first section of ``CUP_gf``."""

    def __init__(
        self,
        stencil_factory: StencilFactory,
        config: GFConfig,
        scheme_config: CumulusParameterizationConfig,
    ) -> None:
        """Compile initialization stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            config: GF interface and shared-physics settings.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)
        self._config = config
        self._scheme_config = scheme_config
        self._trigger_excess = stencil_factory.from_dims_halo(func=_trigger_excess, compute_dims=[I_DIM, J_DIM, K_DIM])
        self._thermodynamic_forcing = stencil_factory.from_dims_halo(
            func=_thermodynamic_forcing,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "CP": constants.CP,
                "SMALLER_QV": scheme_config.internal.SMALLER_QV,
                "XLV": constants.XLV,
            },
        )
        self._physical_limits = stencil_factory.from_dims_halo(
            func=_physical_limits,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"PGCON": scheme_config.internal.PGCON},
        )
        self._initialize_columns = stencil_factory.from_dims_halo(
            func=_initialize_columns,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"ENSDIM": scheme_config.internal.ENSDIM},
        )
        self._initialize_profiles = stencil_factory.from_dims_halo(func=_initialize_profiles, compute_dims=[I_DIM, J_DIM, K_DIM])
        self._scale_dependence = stencil_factory.from_dims_halo(func=_scale_dependence, compute_dims=[I_DIM, J_DIM, K_DIM])
        self._zero_random = stencil_factory.from_dims_halo(func=_zero_random, compute_dims=[I_DIM, J_DIM, K_DIM])

    def __call__(
        self,
        plume: Int,
        interface_locals: CumulusParameterizationLocals,
        core_locals: CumulusParameterizationCoreLocals,
    ) -> None:
        """Initialize one enabled plume.

        Args:
            plume: Plume index in deep, shallow, mid order.
            interface_locals: Input/output driver workspace.
            core_locals: Output work arrays used by subsequent core sections.
        """
        # Setup temperature and moisture excess for trigger.
        self._trigger_excess(
            plume,
            self._scheme_config.physics.CUM_USE_EXCESS[0],
            self._scheme_config.physics.CUM_USE_EXCESS[1],
            self._scheme_config.physics.CUM_USE_EXCESS[2],
            interface_locals.ocean_fraction,
            interface_locals.plume_surface.t_excess,
            interface_locals.plume_surface.vapor_excess,
            core_locals.forcing.temperature_excess,
            core_locals.forcing.vapor_excess,
        )
        # Apply implicit PBL/radiation tendencies to thermodynamic profiles.
        self._thermodynamic_forcing(
            self._config.DTIME,
            interface_locals.plume_environment.t,
            interface_locals.plume_environment.vapor,
            interface_locals.grid_forcing_t,
            interface_locals.grid_forcing_vapor,
            interface_locals.subgrid_forcing_t,
            interface_locals.subgrid_forcing_vapor,
            core_locals.forcing.temperature,
            core_locals.forcing.vapor,
            core_locals.forcing.boundary_layer_temperature,
            core_locals.forcing.boundary_layer_vapor,
            core_locals.forcing.moist_static_energy_tendency,
        )
        # Convection physical limits & triggers.
        self._physical_limits(
            plume,
            self._scheme_config.triggers.MOIST_TRIGGER,
            self._scheme_config.physics.CUM_CAP_MAXS[0],
            self._scheme_config.physics.CUM_CAP_MAXS[1],
            self._scheme_config.physics.CUM_CAP_MAXS[2],
            self._scheme_config.physics.LAMBAU_DEEP,
            self._scheme_config.physics.LAMBAU_MID,
            self._scheme_config.physics.LAMBAU_SHDN,
            self._config.C0_DEEP,
            self._config.C0_SHAL,
            self._config.C0_MID,
            core_locals.plume.z_cloud_top_min,
            core_locals.plume.z_cloud_top_max,
            core_locals.plume.depth_min,
            core_locals.plume.zkbmax,
            core_locals.plume.zcutdown,
            core_locals.plume.z_detr,
            core_locals.plume.c0,
            core_locals.closure.cap_max,
            core_locals.closure.cap_max_increment,
            core_locals.closure.lambau_dp,
            core_locals.closure.lambau_dn,
        )
        # Array initialization and evaporation efficiency limits.
        self._initialize_columns(
            plume,
            interface_locals.ocean_fraction,
            self._scheme_config.physics.CUM_MIN_EDT_LAND[0],
            self._scheme_config.physics.CUM_MIN_EDT_LAND[1],
            self._scheme_config.physics.CUM_MIN_EDT_LAND[2],
            self._scheme_config.physics.CUM_MIN_EDT_OCEAN[0],
            self._scheme_config.physics.CUM_MIN_EDT_OCEAN[1],
            self._scheme_config.physics.CUM_MIN_EDT_OCEAN[2],
            self._scheme_config.physics.CUM_MAX_EDT_LAND[0],
            self._scheme_config.physics.CUM_MAX_EDT_LAND[1],
            self._scheme_config.physics.CUM_MAX_EDT_LAND[2],
            self._scheme_config.physics.CUM_MAX_EDT_OCEAN[0],
            self._scheme_config.physics.CUM_MAX_EDT_OCEAN[1],
            self._scheme_config.physics.CUM_MAX_EDT_OCEAN[2],
            core_locals.plume.kbmax,
            interface_locals.stable_level_mid,
            core_locals.plume.ierr2,
            core_locals.plume.ierr3,
            interface_locals.precipitation,
            interface_locals.downdraft_efficiency,
            interface_locals.lightning_density,
            core_locals.forcing.timescale,
            core_locals.closure.sigd,
            core_locals.closure.aa0,
            core_locals.closure.aa1,
            core_locals.closure.aa2,
            core_locals.closure.aa3,
            core_locals.closure.aa0_bl,
            core_locals.closure.aa1_bl,
            core_locals.closure.aa1_fa,
            core_locals.closure.cin1,
            core_locals.closure.xk_x,
            core_locals.closure.edt,
            core_locals.closure.tau_bl,
            core_locals.closure.tau_ecmwf,
            core_locals.closure.q_wetbulb,
            core_locals.closure.t_wetbulb,
            core_locals.closure.xf_dicycle,
            core_locals.closure.x_add_buoy,
            core_locals.closure.mbdt,
            core_locals.closure.edtmin,
            core_locals.closure.edtmax,
            core_locals.closure.xf_ens,
            core_locals.closure.pr_ens,
        )
        # Initial entrainment/detrainment profiles.
        self._initialize_profiles(
            plume,
            self._config.ENTR_DP,
            self._config.ENTR_SH,
            self._config.ENTR_MD,
            interface_locals.plume_environment.height,
            core_locals.environment.z,
            core_locals.modified_environment.xz,
            core_locals.plume.hcdo,
            core_locals.transport.cupclw,
            core_locals.plume.qrcdo,
            core_locals.transport.hcot,
            core_locals.transport.c1d,
            core_locals.transport.evap_bcb,
            interface_locals.entrainment,
            core_locals.transport.cd,
        )
        # Scale dependence factor (sig).
        self._scale_dependence(
            plume,
            self._config.USE_SCALE_DEP,
            self._config.SIGMA_DX,
            self._config.SIGMA_EXP,
            interface_locals.grid_length,
            interface_locals.stochastic_multiplier,
            interface_locals.error_code,
            interface_locals.scale_dependence,
        )
        # Random number generation for stochastic physics.
        if plume == 0 and self._scheme_config.triggers.USE_RANDOM_NUM > 1.0e-6:
            ndsl_log.error("GF2020 random plume perturbations are not implemented.")
        else:
            self._zero_random(core_locals.closure.random)
