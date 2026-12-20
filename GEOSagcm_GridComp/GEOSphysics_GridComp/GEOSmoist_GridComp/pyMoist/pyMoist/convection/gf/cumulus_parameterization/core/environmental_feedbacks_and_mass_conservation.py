import dataclasses

from ndsl import Local, LocalState, NDSLRuntime, QuantityFactory, StencilFactory, ndsl_log
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import BACKWARD, FORWARD, K, PARALLEL, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int

from pyMoist.constants import MAPL_GRAV
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldIJPlume, FloatFieldPlume, IntFieldIJPlume


@dataclasses.dataclass
class EnvironmentalFeedbackLocals(LocalState):
    """Temporary profiles used by the implicit momentum solve."""

    rhs_u: Local = dataclasses.field(metadata={"name": "feedback_rhs_u", "dims": [I_DIM, J_DIM, K_DIM], "units": "m s-1", "dtype": Float})
    rhs_v: Local = dataclasses.field(metadata={"name": "feedback_rhs_v", "dims": [I_DIM, J_DIM, K_DIM], "units": "m s-1", "dtype": Float})
    upper: Local = dataclasses.field(metadata={"name": "feedback_upper", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})


def _downdraft_efficiency(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    u: FloatField,
    v: FloatField,
    height: FloatField,
    pressure: FloatField,
    updraft_precipitation: FloatFieldIJPlume,
    downdraft_evaporation: FloatFieldIJ,
    minimum: FloatFieldIJ,
    maximum: FloatFieldIJ,
    scale: FloatFieldIJ,
    efficiency: FloatFieldIJ,
    ensemble_efficiency: FloatFieldIJ,
    scaled_efficiency: FloatFieldIJPlume,
) -> None:
    """Calculate the single-member downdraft evaporation efficiency.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_top: Input zero-based cloud top by plume.
        u: Input model-level zonal wind [m s-1].
        v: Input model-level meridional wind [m s-1].
        height: Input model-level height [m].
        pressure: Input model-level pressure [hPa].
        updraft_precipitation: Input integrated precipitation by plume.
        downdraft_evaporation: Input integrated normalized evaporation.
        minimum: Input minimum efficiency.
        maximum: Input maximum efficiency.
        scale: Input downdraft scale factor.
        efficiency: Output scaled downdraft efficiency.
        ensemble_efficiency: Output unscaled ensemble efficiency.
        scaled_efficiency: Input/output scaled efficiency by plume; unchanged for error columns.
    """
    from __externals__ import SHALLOW

    with computation(FORWARD), interval(0, 1):
        efficiency = 0.0
        ensemble_efficiency = 0.0
        if plume != SHALLOW and error[0, 0][plume] == 0:
            level = cloud_base[0, 0][plume]
            top = cloud_top[0, 0][plume]
            shear_sum = 0.0
            pressure_sum = 0.0
            while level <= top:
                dp = pressure.at(K=level) - pressure.at(K=level + 1)
                dz = height.at(K=level + 1) - height.at(K=level)
                shear_sum += (abs((u.at(K=level + 1) - u.at(K=level)) / dz) + abs((v.at(K=level + 1) - v.at(K=level)) / dz)) * dp
                pressure_sum += dp
                level += 1
            shear = 1.0e3 * shear_sum / pressure_sum
            pef = 1.591 - 0.639 * shear + 0.0953 * shear ** 2 - 0.00496 * shear ** 3
            pef = max(min(pef, 0.9), 0.1)
            base_height = height.at(K=cloud_base[0, 0][plume]) * 3.281e-3
            prezk = 0.02
            if base_height > 3.0:
                prezk = 0.96729352 + base_height * (-0.70034167 + base_height * (0.162179896 + base_height * (-1.2569798e-2 + base_height * (4.2772e-4 - base_height * 5.44e-6))))
            if base_height > 25.0:
                prezk = 2.4
            pefb = max(min(1.0 / (1.0 + prezk), 0.9), 0.1)
            raw = 1.0 - 0.5 * (pefb + pef)
            increment = 0.2 * raw
            ensemble_efficiency = -(raw - increment) * updraft_precipitation[0, 0][plume] / downdraft_evaporation
            ensemble_efficiency = max(min(ensemble_efficiency, maximum), minimum)
        if error[0, 0][plume] == 0:
            scaled_efficiency[0, 0][plume] = scale * ensemble_efficiency
            efficiency = scaled_efficiency[0, 0][plume]


def _environmental_mass_flux(
    plume: Int,
    error: IntFieldIJPlume,
    updraft_flux: FloatField,
    downdraft_flux: FloatFieldPlume,
    efficiency: FloatFieldIJPlume,
    environment_flux: FloatField,
) -> None:
    """Calculate the net environmental mass flux.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        updraft_flux: Input normalized forced updraft mass flux.
        downdraft_flux: Input normalized forced downdraft mass flux by plume.
        efficiency: Input scaled downdraft efficiency by plume.
        environment_flux: Output normalized net environmental mass flux.
    """
    with computation(PARALLEL), interval(...):
        environment_flux = 0.0
        if error[0, 0][plume] == 0:
            environment_flux = updraft_flux - efficiency[0, 0][plume] * downdraft_flux[0, 0, 0][plume]


def _explicit_feedbacks(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    efficiency_by_plume: FloatFieldIJPlume,
    cloud_pressure: FloatField,
    cloud_height: FloatField,
    updraft_flux: FloatField,
    downdraft_flux: FloatFieldPlume,
    updraft_u: FloatField,
    updraft_v: FloatField,
    downdraft_u: FloatField,
    downdraft_v: FloatField,
    cloud_u: FloatField,
    cloud_v: FloatField,
    updraft_energy: FloatField,
    downdraft_energy: FloatField,
    environment_energy: FloatField,
    updraft_vapor: FloatField,
    downdraft_vapor: FloatField,
    environment_vapor: FloatField,
    updraft_condensate: FloatFieldPlume,
    updraft_rain: FloatFieldPlume,
    downdraft_rain: FloatFieldPlume,
    updraft_detrainment: FloatField,
    downdraft_detrainment: FloatFieldPlume,
    downdraft_buoyancy: FloatField,
    c1d: FloatField,
    melting: FloatField,
    tendency_u: FloatField,
    tendency_v: FloatField,
    tendency_energy: FloatField,
    tendency_vapor: FloatField,
    tendency_condensate: FloatField,
    tendency_buoyancy: FloatField,
    subsidence_energy: FloatField,
    subsidence_vapor: FloatField,
) -> None:
    """Calculate section 7.1 explicit flux-divergence feedbacks.

    Args:
        plume: Plume index.
        error: Input error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        efficiency_by_plume: Input scaled downdraft efficiency by plume.
        cloud_pressure: Input cloud-level pressure [hPa].
        cloud_height: Input cloud-level height [m].
        updraft_flux: Input forced updraft mass flux.
        downdraft_flux: Input forced downdraft mass flux by plume.
        updraft_u: Input updraft zonal wind [m s-1].
        updraft_v: Input updraft meridional wind [m s-1].
        downdraft_u: Input downdraft zonal wind [m s-1].
        downdraft_v: Input downdraft meridional wind [m s-1].
        cloud_u: Input cloud-level zonal wind [m s-1].
        cloud_v: Input cloud-level meridional wind [m s-1].
        updraft_energy: Input forced updraft moist static energy [J kg-1].
        downdraft_energy: Input downdraft moist static energy [J kg-1].
        environment_energy: Input cloud-level environmental energy [J kg-1].
        updraft_vapor: Input updraft vapor [kg kg-1].
        downdraft_vapor: Input downdraft vapor [kg kg-1].
        environment_vapor: Input cloud-level environmental vapor [kg kg-1].
        updraft_condensate: Input retained condensate by plume [kg kg-1].
        updraft_rain: Input normalized updraft precipitation by plume.
        downdraft_rain: Input normalized downdraft evaporation by plume.
        updraft_detrainment: Input forced updraft detrainment.
        downdraft_detrainment: Input forced downdraft detrainment by plume.
        downdraft_buoyancy: Input downdraft energy excess [J kg-1].
        c1d: Input lateral shedding coefficient [m-1].
        melting: Input normalized melting profile.
        tendency_u: Output normalized zonal wind tendency.
        tendency_v: Output normalized meridional wind tendency.
        tendency_energy: Output normalized moist static energy tendency.
        tendency_vapor: Output normalized vapor tendency.
        tendency_condensate: Output normalized condensate tendency.
        tendency_buoyancy: Output normalized buoyancy tendency.
        subsidence_energy: Output energy subsidence tendency.
        subsidence_vapor: Output vapor subsidence tendency.
    """
    from __externals__ import ALP1, GRAV, XLF

    with computation(PARALLEL), interval(...):
        tendency_u = 0.0
        tendency_v = 0.0
        tendency_energy = 0.0
        tendency_vapor = 0.0
        tendency_condensate = 0.0
        tendency_buoyancy = 0.0
        subsidence_energy = 0.0
        subsidence_vapor = 0.0
    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            efficiency = efficiency_by_plume[0, 0][plume]
            dp = 100.0 * (cloud_pressure - cloud_pressure[0, 0, 1])
            zu = updraft_flux
            zu_next = updraft_flux[0, 0, 1]
            zd = downdraft_flux[0, 0, 0][plume]
            zd_next = downdraft_flux[0, 0, 1][plume]
            if ALP1 == 0.0:
                tendency_u = (
                    -(zu_next * (updraft_u[0, 0, 1] - cloud_u[0, 0, 1]) - zu * (updraft_u - cloud_u)) * GRAV / dp
                    + (zd_next * (downdraft_u[0, 0, 1] - cloud_u[0, 0, 1]) - zd * (downdraft_u - cloud_u)) * GRAV / dp * efficiency
                )
                tendency_v = (
                    -(zu_next * (updraft_v[0, 0, 1] - cloud_v[0, 0, 1]) - zu * (updraft_v - cloud_v)) * GRAV / dp
                    + (zd_next * (downdraft_v[0, 0, 1] - cloud_v[0, 0, 1]) - zd * (downdraft_v - cloud_v)) * GRAV / dp * efficiency
                )
            tendency_energy = (
                -(zu_next * (updraft_energy[0, 0, 1] - environment_energy[0, 0, 1]) - zu * (updraft_energy - environment_energy)) * GRAV / dp
                + (zd_next * (downdraft_energy[0, 0, 1] - environment_energy[0, 0, 1]) - zd * (downdraft_energy - environment_energy)) * GRAV / dp * efficiency
            )
            tendency_energy = tendency_energy - XLF * melting * GRAV / dp
            subsidence_energy = (
                -(zu_next * (-environment_energy[0, 0, 1]) - zu * (-environment_energy)) * GRAV / dp
                + (zd_next * (-environment_energy[0, 0, 1]) - zd * (-environment_energy)) * GRAV / dp * efficiency
            )
            condensate = updraft_condensate[0, 0, 0][plume]
            condensate_next = updraft_condensate[0, 0, 1][plume]
            if c1d > 0.0 and K < cloud_top[0, 0][plume]:
                dz = cloud_height[0, 0, 1] - cloud_height
                tendency_condensate = zu * c1d * condensate * dz / dp * GRAV
            else:
                tendency_condensate = updraft_detrainment * 0.5 * (condensate_next + condensate) * GRAV / dp
            rain = 0.5 * (updraft_rain[0, 0, 0][plume] + updraft_rain[0, 0, 1][plume]) * GRAV / dp
            evaporation = -0.5 * (downdraft_rain[0, 0, 0][plume] + downdraft_rain[0, 0, 1][plume]) * GRAV / dp * efficiency
            condensation = tendency_condensate + (zu_next * condensate_next - zu * condensate) * GRAV / dp + rain
            tendency_vapor = (
                -(zu_next * updraft_vapor[0, 0, 1] - zu * updraft_vapor) * GRAV / dp
                + (zd_next * downdraft_vapor[0, 0, 1] - zd * downdraft_vapor) * GRAV / dp * efficiency
                - condensation + evaporation
            )
            tendency_buoyancy = efficiency * downdraft_detrainment[0, 0, 0][plume] * 0.5 * (downdraft_buoyancy[0, 0, 1] + downdraft_buoyancy) * GRAV / dp
            subsidence_vapor = (
                -(zu_next * (-environment_vapor[0, 0, 1]) - zu * (-environment_vapor)) * GRAV / dp
                + (zd_next * (-environment_vapor[0, 0, 1]) - zd * (-environment_vapor)) * GRAV / dp * efficiency
            )
            tendency_vapor = tendency_vapor + subsidence_vapor


def _implicit_momentum(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    efficiency_by_plume: FloatFieldIJPlume,
    pressure: FloatField,
    environment_flux: FloatField,
    updraft_flux: FloatField,
    downdraft_flux: FloatFieldPlume,
    updraft_u: FloatField,
    updraft_v: FloatField,
    downdraft_u: FloatField,
    downdraft_v: FloatField,
    u: FloatField,
    v: FloatField,
    rhs_u: FloatField,
    rhs_v: FloatField,
    upper: FloatField,
    tendency_u: FloatField,
    tendency_v: FloatField,
) -> None:
    """Solve the implicit tridiagonal environmental momentum equations.

    Args:
        plume: Plume index.
        error: Input error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        efficiency_by_plume: Input scaled downdraft efficiency by plume.
        pressure: Input cloud-level pressure [hPa].
        environment_flux: Input net normalized environmental mass flux.
        updraft_flux: Input forced updraft mass flux.
        downdraft_flux: Input forced downdraft mass flux by plume.
        updraft_u: Input updraft zonal wind [m s-1].
        updraft_v: Input updraft meridional wind [m s-1].
        downdraft_u: Input downdraft zonal wind [m s-1].
        downdraft_v: Input downdraft meridional wind [m s-1].
        u: Input model-level zonal wind [m s-1].
        v: Input model-level meridional wind [m s-1].
        rhs_u: Output tridiagonal solution scratch [m s-1].
        rhs_v: Output tridiagonal solution scratch [m s-1].
        upper: Output modified upper-diagonal scratch.
        tendency_u: Input/output normalized zonal wind tendency.
        tendency_v: Input/output normalized meridional wind tendency.
    """
    from __externals__ import ALP1, DTIME, GRAV

    with computation(PARALLEL), interval(...):
        rhs_u = 0.0
        rhs_v = 0.0
        upper = 0.0
    with computation(FORWARD), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            efficiency = efficiency_by_plume[0, 0][plume]
            dp = 100.0 * (pressure - pressure[0, 0, 1])
            beta = DTIME * GRAV / dp
            fp = 0.5 * (environment_flux + abs(environment_flux))
            fm = 0.5 * (environment_flux - abs(environment_flux))
            fp_next = 0.5 * (environment_flux[0, 0, 1] + abs(environment_flux[0, 0, 1]))
            fm_next = 0.5 * (environment_flux[0, 0, 1] - abs(environment_flux[0, 0, 1]))
            a = ALP1 * beta * fm
            b = 1.0 + ALP1 * beta * (fp - fm_next)
            c = -ALP1 * beta * fp_next
            if K == cloud_top[0, 0][plume]:
                c = 0.0
            prev_u = u.at(K=max(0, K - 1))
            prev_v = v.at(K=max(0, K - 1))
            rhs_u = (
                u - (updraft_flux[0, 0, 1] * updraft_u[0, 0, 1] - updraft_flux * updraft_u) * beta
                + (downdraft_flux[0, 0, 1][plume] * downdraft_u[0, 0, 1] - downdraft_flux[0, 0, 0][plume] * downdraft_u) * beta * efficiency
                + (1.0 - ALP1) * beta * (-fm * prev_u + (fm_next - fp) * u + fp_next * u[0, 0, 1])
            )
            rhs_v = (
                v - (updraft_flux[0, 0, 1] * updraft_v[0, 0, 1] - updraft_flux * updraft_v) * beta
                + (downdraft_flux[0, 0, 1][plume] * downdraft_v[0, 0, 1] - downdraft_flux[0, 0, 0][plume] * downdraft_v) * beta * efficiency
                + (1.0 - ALP1) * beta * (-fm * prev_v + (fm_next - fp) * v + fp_next * v[0, 0, 1])
            )
            if K == 0:
                upper = -c / b
                rhs_u = rhs_u / b
                rhs_v = rhs_v / b
            else:
                inverse = 1.0 / (b + a * upper.at(K=K - 1))
                upper = -c * inverse
                rhs_u = inverse * (rhs_u - a * rhs_u.at(K=K - 1))
                rhs_v = inverse * (rhs_v - a * rhs_v.at(K=K - 1))
    with computation(BACKWARD), interval(0, -1):
        if error[0, 0][plume] == 0 and K < cloud_top[0, 0][plume]:
            rhs_u = rhs_u + upper * rhs_u[0, 0, 1]
            rhs_v = rhs_v + upper * rhs_v[0, 0, 1]
    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            tendency_u = (rhs_u - u) / DTIME
            tendency_v = (rhs_v - v) / DTIME


def _update_environment(
    plume: Int,
    error: IntFieldIJPlume,
    mass_flux_factor: FloatFieldIJ,
    energy: FloatField,
    vapor: FloatField,
    temperature: FloatField,
    liquid_fraction: FloatField,
    tendency_energy: FloatField,
    tendency_vapor: FloatField,
    tendency_condensate: FloatField,
    subsidence_energy: FloatField,
    subsidence_vapor: FloatField,
    tendency_temperature: FloatField,
    subsidence_temperature: FloatField,
    modified_energy: FloatField,
    modified_vapor: FloatField,
    modified_temperature: FloatField,
) -> None:
    """Apply the feedback tendencies to the forced environmental profiles.

    The final model level is restored to the original forced environment as in
    the Fortran; the last allocated level lies above that level.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        mass_flux_factor: Input normalized mass-flux factor.
        energy: Input forced environmental energy [J kg-1].
        vapor: Input forced environmental vapor [kg kg-1].
        temperature: Input forced environmental temperature [K].
        liquid_fraction: Input liquid fraction of convective condensate.
        tendency_energy: Input normalized energy tendency.
        tendency_vapor: Input normalized vapor tendency.
        tendency_condensate: Input normalized condensate tendency.
        subsidence_energy: Input normalized energy subsidence tendency.
        subsidence_vapor: Input normalized vapor subsidence tendency.
        tendency_temperature: Output normalized temperature tendency.
        subsidence_temperature: Output normalized temperature subsidence tendency.
        modified_energy: Input/output modified energy [J kg-1].
        modified_vapor: Input/output modified vapor [kg kg-1].
        modified_temperature: Input/output modified temperature [K].
    """
    from __externals__ import CP, XLF, XLV

    with computation(PARALLEL), interval(...):
        tendency_temperature = 0.0
        subsidence_temperature = 0.0
    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0:
            modified_energy = tendency_energy * mass_flux_factor + energy
            modified_vapor = (tendency_vapor + tendency_condensate) * mass_flux_factor + vapor
            if modified_vapor <= 0.0:
                modified_vapor = 1.0e-8
            tendency_temperature = (1.0 / CP) * (tendency_energy - XLV * tendency_vapor)
            modified_temperature = ((1.0 / CP) * tendency_energy - (XLV / CP) * (tendency_vapor + tendency_condensate * (1.0 + (XLF / XLV) * (1.0 - liquid_fraction)))) * mass_flux_factor + temperature
            subsidence_temperature = (1.0 / CP) * (subsidence_energy - XLV * subsidence_vapor)
    with computation(PARALLEL), interval(-2, -1):
        if error[0, 0][plume] == 0:
            modified_energy = energy
            modified_vapor = vapor
            if modified_vapor <= 0.0:
                modified_vapor = 1.0e-8
            modified_temperature = temperature


class EnvironmentalFeedbacksAndMassConservation(NDSLRuntime):
    """Section 7 environmental feedbacks, currently under construction."""

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory, config: GFConfig, scheme_config: CumulusParameterizationConfig) -> None:
        """Allocate scratch and compile the implemented feedback stencils.

        Args:
            stencil_factory: Factory used to compile stencils.
            quantity_factory: Factory used to allocate scratch.
            config: GF interface and shared-physics settings.
            scheme_config: GF2020 scheme controls.
        """
        super().__init__(stencil_factory)
        self._config = config
        self._locals = EnvironmentalFeedbackLocals.make_locals(quantity_factory)
        self._downdraft_efficiency = stencil_factory.from_dims_halo(
            func=_downdraft_efficiency, compute_dims=[I_DIM, J_DIM, K_DIM], externals={"SHALLOW": constants.SHALLOW}
        )
        self._environmental_mass_flux = stencil_factory.from_dims_halo(func=_environmental_mass_flux, compute_dims=[I_DIM, J_DIM, K_DIM])
        self._explicit_feedbacks = stencil_factory.from_dims_halo(
            func=_explicit_feedbacks, compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"ALP1": config.ALP1, "GRAV": MAPL_GRAV, "XLF": constants.XLF},
        )
        self._implicit_momentum = stencil_factory.from_dims_halo(
            func=_implicit_momentum, compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"ALP1": config.ALP1, "DTIME": config.DTIME, "GRAV": MAPL_GRAV},
        )
        self._update_environment = stencil_factory.from_dims_halo(
            func=_update_environment, compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"CP": constants.CP, "XLF": constants.XLF, "XLV": constants.XLV},
        )
        ndsl_log.warning("GF2020 section 7 cloud closure and mass conservation diagnostics are not implemented.")

    def __call__(
        self,
        plume: Int,
        error: Local,
        cloud_base: Local,
        cloud_top: Local,
        u: Local,
        v: Local,
        height: Local,
        pressure: Local,
        updraft_precipitation: Local,
        downdraft_evaporation: Local,
        minimum_efficiency: Local,
        maximum_efficiency: Local,
        downdraft_scale: Local,
        efficiency: Local,
        ensemble_efficiency: Local,
        scaled_efficiency: Local,
        updraft_flux: Local,
        downdraft_flux: Local,
        environment_flux: Local,
        cloud_pressure: Local,
        cloud_height: Local,
        updraft_u: Local,
        updraft_v: Local,
        downdraft_u: Local,
        downdraft_v: Local,
        cloud_u: Local,
        cloud_v: Local,
        updraft_energy: Local,
        downdraft_energy: Local,
        environment_energy: Local,
        updraft_vapor: Local,
        downdraft_vapor: Local,
        environment_vapor: Local,
        updraft_condensate: Local,
        updraft_rain: Local,
        downdraft_rain: Local,
        updraft_detrainment: Local,
        downdraft_detrainment: Local,
        downdraft_buoyancy: Local,
        c1d: Local,
        melting: Local,
        tendency_u: Local,
        tendency_v: Local,
        tendency_energy: Local,
        tendency_vapor: Local,
        tendency_condensate: Local,
        tendency_buoyancy: Local,
        subsidence_energy: Local,
        subsidence_vapor: Local,
        mass_flux_factor: Local,
        model_energy: Local,
        model_vapor: Local,
        model_temperature: Local,
        liquid_fraction: Local,
        tendency_temperature: Local,
        subsidence_temperature: Local,
        modified_energy: Local,
        modified_vapor: Local,
        modified_temperature: Local,
    ) -> None:
        """Run downdraft efficiency and supported vertical feedbacks.

        Column fields have axes [I, J], profiles [I, J, K], and plume-indexed
        fields have a final plume axis. Profiles run bottom to top.

        Args:
            plume: Plume index.
            error: Input column error codes by plume.
            cloud_base: Input zero-based cloud base by plume.
            cloud_top: Input zero-based cloud top by plume.
            u: Input model-level zonal wind [m s-1].
            v: Input model-level meridional wind [m s-1].
            height: Input model-level height [m].
            pressure: Input model-level pressure [hPa].
            updraft_precipitation: Input integrated precipitation by plume.
            downdraft_evaporation: Input integrated downdraft evaporation.
            minimum_efficiency: Input minimum downdraft efficiency.
            maximum_efficiency: Input maximum downdraft efficiency.
            downdraft_scale: Input downdraft scale factor.
            efficiency: Output scaled downdraft efficiency.
            ensemble_efficiency: Output ensemble efficiency.
            scaled_efficiency: Input/output scaled efficiency by plume.
            updraft_flux: Input forced updraft mass flux.
            downdraft_flux: Input forced downdraft mass flux by plume.
            environment_flux: Output net environmental mass flux.
            cloud_pressure: Input cloud-level pressure [hPa].
            cloud_height: Input cloud-level height [m].
            updraft_u: Input updraft zonal wind [m s-1].
            updraft_v: Input updraft meridional wind [m s-1].
            downdraft_u: Input downdraft zonal wind [m s-1].
            downdraft_v: Input downdraft meridional wind [m s-1].
            cloud_u: Input cloud-level zonal wind [m s-1].
            cloud_v: Input cloud-level meridional wind [m s-1].
            updraft_energy: Input forced updraft energy [J kg-1].
            downdraft_energy: Input downdraft energy [J kg-1].
            environment_energy: Input cloud-level environmental energy [J kg-1].
            updraft_vapor: Input updraft vapor [kg kg-1].
            downdraft_vapor: Input downdraft vapor [kg kg-1].
            environment_vapor: Input cloud-level environmental vapor [kg kg-1].
            updraft_condensate: Input retained condensate by plume [kg kg-1].
            updraft_rain: Input updraft precipitation by plume.
            downdraft_rain: Input downdraft evaporation by plume.
            updraft_detrainment: Input forced updraft detrainment.
            downdraft_detrainment: Input forced downdraft detrainment by plume.
            downdraft_buoyancy: Input downdraft energy excess [J kg-1].
            c1d: Input lateral shedding coefficient [m-1].
            melting: Input melting profile.
            tendency_u: Output normalized zonal wind tendency.
            tendency_v: Output normalized meridional wind tendency.
            tendency_energy: Output normalized moist static energy tendency.
            tendency_vapor: Output normalized vapor tendency.
            tendency_condensate: Output normalized condensate tendency.
            tendency_buoyancy: Output normalized buoyancy tendency.
            subsidence_energy: Output energy subsidence tendency.
            subsidence_vapor: Output vapor subsidence tendency.
            mass_flux_factor: Input normalized mass-flux factor. Shape: [I, J].
            model_energy: Input forced model-level energy [J kg-1].
            model_vapor: Input forced model-level vapor [kg kg-1].
            model_temperature: Input forced model-level temperature [K].
            liquid_fraction: Input liquid fraction of convective condensate.
            tendency_temperature: Output normalized temperature tendency.
            subsidence_temperature: Output temperature subsidence tendency.
            modified_energy: Input/output modified model-level energy [J kg-1].
            modified_vapor: Input/output modified model-level vapor [kg kg-1].
            modified_temperature: Input/output modified model-level temperature [K].
        """
        self._downdraft_efficiency(
            plume, error, cloud_base, cloud_top, u, v, height, pressure, updraft_precipitation,
            downdraft_evaporation, minimum_efficiency, maximum_efficiency, downdraft_scale,
            efficiency, ensemble_efficiency, scaled_efficiency,
        )
        self._environmental_mass_flux(plume, error, updraft_flux, downdraft_flux, scaled_efficiency, environment_flux)

        # 7.1 Vertical discretization feedback forms.
        self._explicit_feedbacks(
            plume, error, cloud_top, scaled_efficiency, cloud_pressure, cloud_height, updraft_flux, downdraft_flux,
            updraft_u, updraft_v, downdraft_u, downdraft_v, cloud_u, cloud_v, updraft_energy, downdraft_energy,
            environment_energy, updraft_vapor, downdraft_vapor, environment_vapor, updraft_condensate, updraft_rain,
            downdraft_rain, updraft_detrainment, downdraft_detrainment, downdraft_buoyancy, c1d, melting,
            tendency_u, tendency_v, tendency_energy, tendency_vapor, tendency_condensate, tendency_buoyancy,
            subsidence_energy, subsidence_vapor,
        )
        if self._config.ALP1 > 0.0:
            self._implicit_momentum(
                plume, error, cloud_top, scaled_efficiency, cloud_pressure, environment_flux, updraft_flux,
                downdraft_flux, updraft_u, updraft_v, downdraft_u, downdraft_v, u, v,
                self._locals.rhs_u, self._locals.rhs_v, self._locals.upper, tendency_u, tendency_v,
            )
        self._update_environment(
            plume, error, mass_flux_factor, model_energy, model_vapor, model_temperature, liquid_fraction,
            tendency_energy, tendency_vapor, tendency_condensate, subsidence_energy, subsidence_vapor,
            tendency_temperature, subsidence_temperature, modified_energy, modified_vapor, modified_temperature,
        )
