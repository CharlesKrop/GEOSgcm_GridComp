from ndsl import Local, NDSLRuntime, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import FORWARD, PARALLEL, K, computation, interval, sqrt
from ndsl.dsl.typing import FloatField, FloatFieldIJ, Int, IntFieldIJ

from pyMoist.constants import MAPL_GRAV
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldIJPlume, IntFieldIJPlume


def _cloud_work_and_inhibition(
    plume: Int,
    updraft_origin: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    height: FloatField,
    forced_height: FloatField,
    mass_flux: FloatField,
    forced_mass_flux: FloatField,
    buoyancy: FloatField,
    forced_buoyancy: FloatField,
    gamma: FloatField,
    forced_gamma: FloatField,
    temperature: FloatField,
    forced_temperature: FloatField,
    velocity_scale: FloatFieldIJ,
    error: IntFieldIJPlume,
    work: FloatFieldIJ,
    forced_work: FloatFieldIJ,
    inhibition: FloatFieldIJ,
    forced_inhibition: FloatFieldIJ,
) -> None:
    """Integrate cloud work and inhibition in ascending level order.

    Args:
        plume: Plume index.
        updraft_origin: Input zero-based updraft origin by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_top: Input zero-based cloud top by plume.
        height: Input cloud-level height [m].
        forced_height: Input forced cloud-level height [m].
        mass_flux: Input current normalized mass flux.
        forced_mass_flux: Input forced normalized mass flux.
        buoyancy: Input current updraft energy excess [J kg-1].
        forced_buoyancy: Input forced updraft energy excess [J kg-1].
        gamma: Input current thermodynamic gamma.
        forced_gamma: Input forced thermodynamic gamma.
        temperature: Input current cloud-level temperature [K].
        forced_temperature: Input forced cloud-level temperature [K].
        velocity_scale: Input boundary-layer velocity scale [m s-1].
        error: Input/output error code by plume.
        work: Output current cloud work function [J kg-1].
        forced_work: Output forced cloud work function [J kg-1].
        inhibition: Output current convective inhibition [J kg-1].
        forced_inhibition: Output forced convective inhibition [J kg-1].
    """
    from __externals__ import CP, DICYCLE, GRAV

    with computation(FORWARD), interval(0, 1):
        work = 0.0
        forced_work = 0.0
        inhibition = 0.0
        forced_inhibition = 0.0
        if error[0, 0][plume] == 0:
            level = cloud_base[0, 0][plume]
            top = cloud_top[0, 0][plume]
            while level <= top:
                dz = height.at(K=level + 1) - height.at(K=level)
                a1 = mass_flux.at(K=level) * (GRAV / (CP * temperature.at(K=level))) * buoyancy.at(K=level) / (1.0 + gamma.at(K=level))
                a2 = mass_flux.at(K=level + 1) * (GRAV / (CP * temperature.at(K=level + 1))) * buoyancy.at(K=level + 1) / (1.0 + gamma.at(K=level + 1))
                work += 0.5 * (a1 + a2) * dz
                dz = forced_height.at(K=level + 1) - forced_height.at(K=level)
                a1 = forced_mass_flux.at(K=level) * (GRAV / (CP * forced_temperature.at(K=level))) * forced_buoyancy.at(K=level) / (1.0 + forced_gamma.at(K=level))
                a2 = (
                    forced_mass_flux.at(K=level + 1)
                    * (GRAV / (CP * forced_temperature.at(K=level + 1)))
                    * forced_buoyancy.at(K=level + 1)
                    / (1.0 + forced_gamma.at(K=level + 1))
                )
                forced_work += 0.5 * (a1 + a2) * dz
                level += 1
            if forced_work == 0.0:
                error[0, 0][plume] = 17
        if error[0, 0][plume] == 0:
            level = updraft_origin[0, 0][plume]
            base = cloud_base[0, 0][plume]
            while level < base:
                dz = height.at(K=level + 1) - height.at(K=level)
                a1 = mass_flux.at(K=level) * (GRAV / (CP * temperature.at(K=level))) * buoyancy.at(K=level) / (1.0 + gamma.at(K=level))
                a2 = mass_flux.at(K=level + 1) * (GRAV / (CP * temperature.at(K=level + 1))) * buoyancy.at(K=level + 1) / (1.0 + gamma.at(K=level + 1))
                inhibition += 0.5 * (a1 + a2) * dz
                dz = forced_height.at(K=level + 1) - forced_height.at(K=level)
                a1 = forced_mass_flux.at(K=level) * (GRAV / (CP * forced_temperature.at(K=level))) * forced_buoyancy.at(K=level) / (1.0 + forced_gamma.at(K=level))
                a2 = (
                    forced_mass_flux.at(K=level + 1)
                    * (GRAV / (CP * forced_temperature.at(K=level + 1)))
                    * forced_buoyancy.at(K=level + 1)
                    / (1.0 + forced_gamma.at(K=level + 1))
                )
                forced_inhibition += 0.5 * (a1 + a2) * dz
                level += 1
            if DICYCLE > 1 and inhibition + 0.5 * velocity_scale**2 < 0.0:
                error[0, 0][plume] = 19


def _downdraft_temperature(
    plume: Int,
    error: IntFieldIJPlume,
    energy: FloatField,
    height: FloatField,
    vapor: FloatField,
    environment_temperature: FloatField,
    temperature: FloatField,
) -> None:
    """Convert downdraft energy to temperature, or use the environment on error.

    Args:
        plume: Plume index.
        error: Input error code by plume.
        energy: Input downdraft moist static energy [J kg-1].
        height: Input cloud-level height [m].
        vapor: Input downdraft vapor [kg kg-1].
        environment_temperature: Input forced cloud-level temperature [K].
        temperature: Input/output downdraft temperature [K].
    """
    from __externals__ import CP, GRAV, XLV, k_end

    with computation(PARALLEL), interval(...):
        if error[0, 0][plume] != 0:
            temperature = environment_temperature
        elif K < k_end:
            temperature = (1.0 / CP) * (energy - GRAV * height - XLV * vapor)


def _closure_timescales(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    ocean_fraction: FloatFieldIJ,
    topography: FloatFieldIJ,
    height: FloatField,
    u: FloatField,
    v: FloatField,
    grid_length: FloatFieldIJ,
    mean_velocity: FloatFieldIJ,
    scale_dependence: FloatFieldIJPlume,
    tau_bl: FloatFieldIJ,
    tau_ecmwf: FloatFieldIJ,
    output_tau_bl: FloatFieldIJ,
    output_tau_deep: FloatFieldIJ,
    output_tau_mid: FloatFieldIJ,
) -> None:
    """Compute and export the boundary-layer and plume adjustment timescales.

    Args:
        plume: Plume index.
        error: Input error code by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_top: Input zero-based cloud top by plume.
        ocean_fraction: Input ocean fraction.
        topography: Input surface elevation [m].
        height: Input forced cloud-level height [m].
        u: Input model-level zonal wind [m s-1].
        v: Input model-level meridional wind [m s-1].
        grid_length: Input horizontal grid length [m].
        mean_velocity: Input mean plume velocity [m s-1].
        scale_dependence: Input scale factor by plume.
        tau_bl: Input/output boundary-layer timescale [s].
        tau_ecmwf: Input/output plume adjustment timescale [s].
        output_tau_bl: Output boundary-layer timescale [s].
        output_tau_deep: Input/output deep-plume timescale [s].
        output_tau_mid: Input/output mid-plume timescale [s].
    """
    from __externals__ import DTIME, SGS_W_TIMESCALE, TAU_DEEP, TAU_MID

    with computation(FORWARD), interval(0, 1):
        if error[0, 0][plume] == 0:
            base = cloud_base[0, 0][plume]
            top = cloud_top[0, 0][plume]
            wind = sqrt(0.5 * (u.at(K=0) ** 2 + v.at(K=0) ** 2 + u.at(K=base) ** 2 + v.at(K=base) ** 2))
            depth = max(height.at(K=top) - height.at(K=base), 1.0e-16)
            if SGS_W_TIMESCALE == 0.0:
                if ocean_fraction > 0.5:
                    tau_bl = (height.at(K=base) - topography) / (2.0 + wind)
                else:
                    tau_bl = (height.at(K=top) - height.at(K=base)) / 3.0
                tau_ecmwf = depth / 3.0
                if plume == constants.DEEP:
                    tau_ecmwf = max(tau_ecmwf, TAU_DEEP)
                elif plume == constants.MID:
                    tau_ecmwf = max(tau_ecmwf, TAU_MID)
                tau_ecmwf = tau_ecmwf * (1.0 + 1.66 * (grid_length / 125000.0))
            else:
                umean = (1.0 - ocean_fraction) * 2.0 + ocean_fraction * (1.0 + wind)
                tau_bl = max(1800.0, min(max(height.at(K=base) - topography, 1.0) / umean, 7200.0))
                effective_velocity = min(max(mean_velocity, 0.3), 4.0)
                tau_ecmwf = (depth / effective_velocity) * (1.0 + scale_dependence[0, 0][plume]) * SGS_W_TIMESCALE
                if plume == constants.DEEP:
                    tau_ecmwf = min(TAU_DEEP, max(DTIME, tau_ecmwf))
                    tau_ecmwf = max(tau_ecmwf, min(tau_bl, TAU_DEEP))
                elif plume == constants.MID:
                    tau_ecmwf = min(TAU_MID, max(DTIME, tau_ecmwf))
                    tau_ecmwf = max(tau_ecmwf, min(tau_bl, TAU_MID))
                else:
                    tau_ecmwf = max(tau_ecmwf, tau_bl)
        output_tau_bl = tau_bl
        if plume == constants.DEEP:
            output_tau_deep = tau_ecmwf
        elif plume == constants.MID:
            output_tau_mid = tau_ecmwf


def _boundary_layer_work(
    plume: Int,
    error: IntFieldIJPlume,
    pbl_level: IntFieldIJ,
    height: FloatField,
    temperature: FloatField,
    vapor: FloatField,
    forced_temperature: FloatField,
    forced_vapor: FloatField,
    boundary_temperature: FloatField,
    boundary_vapor: FloatField,
    tau_bl: FloatFieldIJ,
    work_bl: FloatFieldIJ,
    work_fa: FloatFieldIJ,
    work_zero_bl: FloatFieldIJ,
) -> None:
    """Integrate the version-zero boundary-layer forcing contribution.

    Args:
        plume: Plume index.
        error: Input error code by plume.
        pbl_level: Input zero-based PBL top.
        height: Input forced cloud-level height [m].
        temperature: Input current model-level temperature [K].
        vapor: Input current model-level vapor [kg kg-1].
        forced_temperature: Input forced model-level temperature [K].
        forced_vapor: Input forced model-level vapor [kg kg-1].
        boundary_temperature: Input boundary-layer-forced temperature [K].
        boundary_vapor: Input boundary-layer-forced vapor [kg kg-1].
        tau_bl: Input boundary-layer timescale [s].
        work_bl: Output scaled boundary-layer forcing work.
        work_fa: Output free-atmosphere work, initialized to zero.
        work_zero_bl: Input/output second boundary-layer work for DICYCLE=6.
    """
    from __externals__ import DICYCLE, DTIME, GRAV

    with computation(FORWARD), interval(0, 1):
        work_bl = 0.0
        work_fa = 0.0
        if DICYCLE == 6:
            work_zero_bl = 0.0
        if error[0, 0][plume] == 0:
            level = 0
            while level <= pbl_level:
                dz = (height.at(K=level + 1) - height.at(K=level)) * GRAV
                initial = temperature.at(K=level) * (1.0 + 0.608 * vapor.at(K=level))
                delta = forced_temperature.at(K=level) * (1.0 + 0.608 * forced_vapor.at(K=level)) - initial
                work_bl += dz * delta / DTIME
                if DICYCLE == 6:
                    delta_bl = boundary_temperature.at(K=level) * (1.0 + 0.608 * boundary_vapor.at(K=level)) - initial
                    work_zero_bl += dz * delta_bl / DTIME
                level += 1
            if DICYCLE == 6:
                work_bl = 0.50 * work_bl + 0.50 * work_zero_bl
            if plume == constants.DEEP:
                work_bl = (work_bl / 5.0) * tau_bl
            else:
                work_bl = (work_bl / 40.0) * tau_bl


class ClosureAndCloudWorkFunction(NDSLRuntime):
    """Run supported section 6 cloud-work and closure calculations."""

    def __init__(self, stencil_factory: StencilFactory, config: GFConfig, scheme_config: GF2020CumulusParameterizationConfig) -> None:
        """Construct section 6 stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            config: GF interface and shared-physics settings.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)

        # make config visible at runtime
        self._config = config

        # construct stencils
        self._cloud_work_and_inhibition = stencil_factory.from_dims_halo(
            func=_cloud_work_and_inhibition,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"CP": constants.CP, "GRAV": MAPL_GRAV, "DICYCLE": config.DICYCLE},
        )
        self._downdraft_temperature = stencil_factory.from_dims_halo(
            func=_downdraft_temperature,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"CP": constants.CP, "GRAV": MAPL_GRAV, "XLV": constants.XLV},
        )
        self._closure_timescales = stencil_factory.from_dims_halo(
            func=_closure_timescales,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"DTIME": config.DTIME, "SGS_W_TIMESCALE": scheme_config.physics.SGS_W_TIMESCALE, "TAU_DEEP": config.TAU_DEEP, "TAU_MID": config.TAU_MID},
        )
        self._boundary_layer_work = stencil_factory.from_dims_halo(
            func=_boundary_layer_work,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"DICYCLE": config.DICYCLE, "DTIME": config.DTIME, "GRAV": MAPL_GRAV},
        )

    def __call__(
        self,
        plume: Int,
        updraft_origin: Local,
        cloud_base: Local,
        cloud_top: Local,
        pbl_level: Local,
        height: Local,
        forced_height: Local,
        mass_flux: Local,
        forced_mass_flux: Local,
        buoyancy: Local,
        forced_buoyancy: Local,
        gamma: Local,
        forced_gamma: Local,
        temperature: Local,
        forced_cloud_temperature: Local,
        velocity_scale: Local,
        error: Local,
        work: Local,
        forced_work: Local,
        inhibition: Local,
        forced_inhibition: Local,
        downdraft_energy: Local,
        downdraft_vapor: Local,
        downdraft_temperature: Local,
        ocean_fraction: Local,
        topography: Local,
        u: Local,
        v: Local,
        grid_length: Local,
        mean_velocity: Local,
        scale_dependence: Local,
        tau_bl: Local,
        tau_ecmwf: Local,
        output_tau_bl: Local,
        output_tau_deep: Local,
        output_tau_mid: Local,
        model_temperature: Local,
        model_vapor: Local,
        forced_model_temperature: Local,
        forced_model_vapor: Local,
        boundary_temperature: Local,
        boundary_vapor: Local,
        work_bl: Local,
        work_fa: Local,
        work_zero_bl: Local,
    ) -> None:
        """Run supported cloud-work, inhibition, timescale and diurnal calculations.

        Column fields use [I, J], profiles use [I, J, K], and plume-indexed
        columns use [I, J, PLUME]. Profiles run bottom to top.

        Args:
            plume: Plume index.
            updraft_origin: Input zero-based updraft origin by plume.
            cloud_base: Input zero-based cloud base by plume.
            cloud_top: Input zero-based cloud top by plume.
            pbl_level: Input zero-based PBL top [I, J].
            height: Input current cloud-level height [m].
            forced_height: Input forced cloud-level height [m].
            mass_flux: Input current normalized updraft mass flux.
            forced_mass_flux: Input forced normalized updraft mass flux.
            buoyancy: Input current updraft energy excess [J kg-1].
            forced_buoyancy: Input forced updraft energy excess [J kg-1].
            gamma: Input current cloud-level thermodynamic gamma.
            forced_gamma: Input forced cloud-level thermodynamic gamma.
            temperature: Input current cloud-level temperature [K].
            forced_cloud_temperature: Input forced cloud-level temperature [K].
            velocity_scale: Input boundary-layer velocity scale [m s-1].
            error: Input/output error code by plume.
            work: Output current cloud work function [J kg-1].
            forced_work: Output forced cloud work function [J kg-1].
            inhibition: Output current convective inhibition [J kg-1].
            forced_inhibition: Output forced convective inhibition [J kg-1].
            downdraft_energy: Input downdraft energy [J kg-1].
            downdraft_vapor: Input downdraft vapor [kg kg-1].
            downdraft_temperature: Input/output downdraft temperature [K].
            ocean_fraction: Input ocean fraction.
            topography: Input surface elevation [m].
            u: Input model-level zonal wind [m s-1].
            v: Input model-level meridional wind [m s-1].
            grid_length: Input grid length [m].
            mean_velocity: Input mean plume velocity [m s-1].
            scale_dependence: Input scale factors by plume.
            tau_bl: Input/output boundary-layer timescale [s].
            tau_ecmwf: Input/output plume timescale [s].
            output_tau_bl: Output boundary-layer timescale [s].
            output_tau_deep: Input/output deep timescale [s].
            output_tau_mid: Input/output mid timescale [s].
            model_temperature: Input current model-level temperature [K].
            model_vapor: Input current model-level vapor [kg kg-1].
            forced_model_temperature: Input forced model-level temperature [K].
            forced_model_vapor: Input forced model-level vapor [kg kg-1].
            boundary_temperature: Input boundary-layer-forced temperature [K].
            boundary_vapor: Input boundary-layer-forced vapor [kg kg-1].
            work_bl: Input/output boundary-layer forcing work.
            work_fa: Input/output free-atmosphere work.
            work_zero_bl: Input/output second boundary-layer forcing work.
        """
        # 6.1 Cloud work function (AA0, AA1) and CIN.
        self._cloud_work_and_inhibition(
            plume,
            updraft_origin,
            cloud_base,
            cloud_top,
            height,
            forced_height,
            mass_flux,
            forced_mass_flux,
            buoyancy,
            forced_buoyancy,
            gamma,
            forced_gamma,
            temperature,
            forced_cloud_temperature,
            velocity_scale,
            error,
            work,
            forced_work,
            inhibition,
            forced_inhibition,
        )
        self._downdraft_temperature(
            plume,
            error,
            downdraft_energy,
            forced_height,
            downdraft_vapor,
            forced_cloud_temperature,
            downdraft_temperature,
        )

        # 6.2 Diurnal cycle & time-scales (Bechtold / Zhang / GF).
        self._closure_timescales(
            plume,
            error,
            cloud_base,
            cloud_top,
            ocean_fraction,
            topography,
            forced_height,
            u,
            v,
            grid_length,
            mean_velocity,
            scale_dependence,
            tau_bl,
            tau_ecmwf,
            output_tau_bl,
            output_tau_deep,
            output_tau_mid,
        )

        # 6.3 Diurnal cycle (DICYCLE) closure formulations.
        if self._config.DICYCLE == 1 or self._config.DICYCLE == 6 or (self._config.DICYCLE == 0 and plume == constants.MID):
            self._boundary_layer_work(
                plume,
                error,
                pbl_level,
                forced_height,
                model_temperature,
                model_vapor,
                forced_model_temperature,
                forced_model_vapor,
                boundary_temperature,
                boundary_vapor,
                tau_bl,
                work_bl,
                work_fa,
                work_zero_bl,
            )

        # 6.4 Xie et al 2019 advective trigger is not implemented.
