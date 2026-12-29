import dataclasses

from ndsl import Local, LocalState, NDSLRuntime, QuantityFactory, StencilFactory
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.gt4py import FORWARD, PARALLEL, K, computation, interval
from ndsl.dsl.typing import Float, FloatField, FloatFieldIJ, Int, IntFieldIJ

from pyMoist.constants import MAPL_GRAV
from pyMoist.convection.gf.config import GFConfig
from pyMoist.convection.gf.cumulus_parameterization import constants
from pyMoist.convection.gf.cumulus_parameterization.config import GF2020CumulusParameterizationConfig
from pyMoist.convection.gf.cumulus_parameterization.core.scheme_parameters_and_initialization import FloatFieldIJEnsemble
from pyMoist.convection.gf.cumulus_parameterization.core.shared import cloud_buoyancy, cloud_work, cup_env, cup_env_clev, get_cloud_bc, tridiag
from pyMoist.convection.gf.cumulus_parameterization.preprocessing import FloatFieldIJPlume, FloatFieldPlume, IntFieldIJPlume


@dataclasses.dataclass
class EnvironmentalFeedbackLocals(LocalState):
    """Temporary profiles used by the implicit momentum solve."""

    rhs_u: Local = dataclasses.field(metadata={"name": "feedback_rhs_u", "dims": [I_DIM, J_DIM, K_DIM], "units": "m s-1", "dtype": Float})
    rhs_v: Local = dataclasses.field(metadata={"name": "feedback_rhs_v", "dims": [I_DIM, J_DIM, K_DIM], "units": "m s-1", "dtype": Float})
    lower: Local = dataclasses.field(metadata={"name": "feedback_lower", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    diagonal: Local = dataclasses.field(metadata={"name": "feedback_diagonal", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    upper: Local = dataclasses.field(metadata={"name": "feedback_upper", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})
    factor: Local = dataclasses.field(metadata={"name": "feedback_factor", "dims": [I_DIM, J_DIM, K_DIM], "units": "1", "dtype": Float})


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
            pef = 1.591 - 0.639 * shear + 0.0953 * shear**2 - 0.00496 * shear**3
            pef = max(min(pef, 0.9), 0.1)
            base_height = height.at(K=cloud_base[0, 0][plume]) * 3.281e-3
            prezk = 0.02
            if base_height > 3.0:
                prezk = 0.96729352 + base_height * (
                    -0.70034167 + base_height * (0.162179896 + base_height * (-1.2569798e-2 + base_height * (4.2772e-4 - base_height * 5.44e-6)))
                )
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
                - condensation
                + evaporation
            )
            tendency_buoyancy = efficiency * downdraft_detrainment[0, 0, 0][plume] * 0.5 * (downdraft_buoyancy[0, 0, 1] + downdraft_buoyancy) * GRAV / dp
            subsidence_vapor = (
                -(zu_next * (-environment_vapor[0, 0, 1]) - zu * (-environment_vapor)) * GRAV / dp
                + (zd_next * (-environment_vapor[0, 0, 1]) - zd * (-environment_vapor)) * GRAV / dp * efficiency
            )
            tendency_vapor = tendency_vapor + subsidence_vapor


def _implicit_momentum_coefficients(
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
    lower: FloatField,
    diagonal: FloatField,
    upper: FloatField,
) -> None:
    """Build the implicit tridiagonal environmental momentum equations.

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
        rhs_u: Output zonal wind right-hand side [m s-1].
        rhs_v: Output meridional wind right-hand side [m s-1].
        lower: Output lower diagonal.
        diagonal: Output main diagonal.
        upper: Output upper diagonal.
    """
    from __externals__ import ALP1, DTIME, GRAV

    with computation(PARALLEL), interval(...):
        rhs_u = 0.0
        rhs_v = 0.0
        lower = 0.0
        diagonal = 0.0
        upper = 0.0
    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0 and K <= cloud_top[0, 0][plume]:
            efficiency = efficiency_by_plume[0, 0][plume]
            dp = 100.0 * (pressure - pressure[0, 0, 1])
            beta = DTIME * GRAV / dp
            fp = 0.5 * (environment_flux + abs(environment_flux))
            fm = 0.5 * (environment_flux - abs(environment_flux))
            fp_next = 0.5 * (environment_flux[0, 0, 1] + abs(environment_flux[0, 0, 1]))
            fm_next = 0.5 * (environment_flux[0, 0, 1] - abs(environment_flux[0, 0, 1]))
            lower = ALP1 * beta * fm
            diagonal = 1.0 + ALP1 * beta * (fp - fm_next)
            upper = -ALP1 * beta * fp_next
            prev_u = u.at(K=max(0, K - 1))
            prev_v = v.at(K=max(0, K - 1))
            rhs_u = (
                u
                - (updraft_flux[0, 0, 1] * updraft_u[0, 0, 1] - updraft_flux * updraft_u) * beta
                + (downdraft_flux[0, 0, 1][plume] * downdraft_u[0, 0, 1] - downdraft_flux[0, 0, 0][plume] * downdraft_u) * beta * efficiency
                + (1.0 - ALP1) * beta * (-fm * prev_u + (fm_next - fp) * u + fp_next * u[0, 0, 1])
            )
            rhs_v = (
                v
                - (updraft_flux[0, 0, 1] * updraft_v[0, 0, 1] - updraft_flux * updraft_v) * beta
                + (downdraft_flux[0, 0, 1][plume] * downdraft_v[0, 0, 1] - downdraft_flux[0, 0, 0][plume] * downdraft_v) * beta * efficiency
                + (1.0 - ALP1) * beta * (-fm * prev_v + (fm_next - fp) * v + fp_next * v[0, 0, 1])
            )


def _implicit_momentum_tendency(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    u: FloatField,
    v: FloatField,
    rhs_u: FloatField,
    rhs_v: FloatField,
    tendency_u: FloatField,
    tendency_v: FloatField,
) -> None:
    """Convert solved momentum profiles to normalized tendencies.

    Args:
        plume: Plume index.
        error: Input error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        u: Input model-level zonal wind [m s-1].
        v: Input model-level meridional wind [m s-1].
        rhs_u: Input solved zonal wind profile [m s-1].
        rhs_v: Input solved meridional wind profile [m s-1].
        tendency_u: Input/output normalized zonal wind tendency.
        tendency_v: Input/output normalized meridional wind tendency.
    """
    from __externals__ import DTIME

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
            modified_temperature = (
                (1.0 / CP) * tendency_energy - (XLV / CP) * (tendency_vapor + tendency_condensate * (1.0 + (XLF / XLV) * (1.0 - liquid_fraction)))
            ) * mass_flux_factor + temperature
            subsidence_temperature = (1.0 / CP) * (subsidence_energy - XLV * subsidence_vapor)
    with computation(PARALLEL), interval(-2, -1):
        if error[0, 0][plume] == 0:
            modified_energy = energy
            modified_vapor = vapor
            if modified_vapor <= 0.0:
                modified_vapor = 1.0e-8
            modified_temperature = temperature


def _modified_cloud_source(
    plume: Int,
    error: IntFieldIJPlume,
    updraft_origin: IntFieldIJPlume,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    tendency_energy: FloatField,
    mass_flux_factor: FloatFieldIJ,
    forced_source_energy: FloatFieldIJ,
    modified_source_energy: FloatFieldIJ,
) -> None:
    """Calculate the source energy of the modified cloud.

    Args:
        plume: Plume index.
        layer_depth: Source-layer averaging depth [hPa].
        error: Input column error codes by plume.
        updraft_origin: Input zero-based updraft origin by plume.
        ocean_fraction: Input ocean fraction.
        pressure: Input model-level pressure [hPa].
        tendency_energy: Input normalized environmental energy tendency.
        mass_flux_factor: Input normalized mass-flux factor.
        forced_source_energy: Input forced source energy [J kg-1].
        modified_source_energy: Input/output modified source energy [J kg-1].
    """
    from __externals__ import AVE_LAYER_DP, AVE_LAYER_MD, BC_METH, k_end

    with computation(FORWARD), interval(0, 1):
        if plume == constants.DEEP:
            layer_depth = AVE_LAYER_DP
        else:
            layer_depth = AVE_LAYER_MD

        if error[0, 0][plume] == 0:
            average = get_cloud_bc(
                tendency_energy,
                pressure,
                tendency_energy,
                updraft_origin[0, 0][plume],
                ocean_fraction,
                BC_METH,
                layer_depth,
                k_end,
                0.0,
                False,
            )
            modified_source_energy = average * mass_flux_factor + forced_source_energy


def _modified_cloud_energy(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    start_level: IntFieldIJ,
    source_energy: FloatFieldIJ,
    modified_flux: FloatField,
    entrainment: FloatField,
    detrainment: FloatField,
    environment_energy: FloatField,
    saturated_energy: FloatField,
    liquid_fraction: FloatField,
    condensate: FloatFieldPlume,
    cloud_energy: FloatField,
) -> None:
    """Integrate the modified-cloud energy recurrence.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        start_level: Input zero-based integration start level.
        source_energy: Input modified source energy [J kg-1].
        modified_flux: Input/output normalized modified updraft flux.
        entrainment: Input updraft entrainment.
        detrainment: Input updraft detrainment.
        environment_energy: Input modified model-level energy [J kg-1].
        saturated_energy: Input modified cloud-level saturation energy [J kg-1].
        liquid_fraction: Input condensate liquid fraction.
        condensate: Input retained condensate by plume [kg kg-1].
        cloud_energy: Output modified updraft energy [J kg-1].
    """
    from __externals__ import XLF, k_end

    with computation(FORWARD), interval(0, 1):
        cloud_energy = 0.0
        if error[0, 0][plume] == 0:
            cloud_energy = source_energy
    with computation(FORWARD), interval(1, None):
        cloud_energy = 0.0
        if error[0, 0][plume] == 0:
            if K <= start_level:
                cloud_energy = source_energy
            elif K <= cloud_top[0, 0][plume] + 1:
                denominator = modified_flux[0, 0, -1] - 0.5 * detrainment[0, 0, -1] + entrainment[0, 0, -1]
                if denominator == 0.0:
                    cloud_energy = cloud_energy[0, 0, -1]
                else:
                    cloud_energy = (
                        cloud_energy[0, 0, -1] * modified_flux[0, 0, -1]
                        - 0.5 * detrainment[0, 0, -1] * cloud_energy[0, 0, -1]
                        + entrainment[0, 0, -1] * environment_energy[0, 0, -1]
                    ) / denominator
                cloud_energy = cloud_energy + XLF * (1.0 - liquid_fraction) * condensate[0, 0, 0][plume]
            elif K <= k_end - 1:
                cloud_energy = saturated_energy
                modified_flux = 0.0


def _modified_cloud_work(
    plume: Int,
    error: IntFieldIJPlume,
    lcl: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    cloud_energy: FloatField,
    environment_energy: FloatField,
    saturated_energy: FloatField,
    height: FloatField,
    mass_flux: FloatField,
    gamma: FloatField,
    temperature: FloatField,
    buoyancy: FloatField,
    work: FloatFieldIJ,
) -> None:
    """Calculate modified updraft buoyancy and cloud work.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        lcl: Input zero-based lifting-condensation level by plume.
        cloud_base: Input zero-based cloud base by plume.
        cloud_top: Input zero-based cloud top by plume.
        cloud_energy: Input modified updraft energy [J kg-1].
        environment_energy: Input modified cloud-level environment energy [J kg-1].
        saturated_energy: Input modified cloud-level saturation energy [J kg-1].
        height: Input modified cloud-level height [m].
        mass_flux: Input normalized modified updraft flux.
        gamma: Input modified cloud-level thermodynamic coefficient.
        temperature: Input modified cloud-level temperature [K].
        buoyancy: Output modified updraft energy excess [J kg-1].
        work: Output modified cloud work [J kg-1].
    """
    from __externals__ import CP, GRAV

    with computation(PARALLEL), interval(...):
        buoyancy = 0.0
        if error[0, 0][plume] == 0:
            buoyancy = cloud_buoyancy(lcl[0, 0][plume], cloud_top[0, 0][plume], cloud_energy, environment_energy, saturated_energy)
    with computation(FORWARD), interval(0, 1):
        work = 0.0
        if error[0, 0][plume] == 0:
            work = cloud_work(height, mass_flux, buoyancy, gamma, temperature, cloud_base[0, 0][plume], cloud_top[0, 0][plume] + 1, GRAV, CP)


def _precipitation_ensemble(
    plume: Int,
    error: IntFieldIJPlume,
    cloud_top: IntFieldIJPlume,
    efficiency: FloatFieldIJPlume,
    autoconversion: FloatFieldIJ,
    updraft_rain: FloatFieldPlume,
    downdraft_rain: FloatFieldPlume,
    precipitation_ensemble: FloatFieldIJEnsemble,
    error2: IntFieldIJ,
    error3: IntFieldIJ,
) -> None:
    """Accumulate normalized precipitation and set closure error codes.

    Args:
        plume: Plume index.
        error: Input/output column error codes by plume.
        cloud_top: Input zero-based cloud top by plume.
        efficiency: Input scaled downdraft efficiency by plume.
        autoconversion: Input plume autoconversion coefficient.
        updraft_rain: Input normalized updraft precipitation by plume.
        downdraft_rain: Input normalized downdraft evaporation by plume.
        precipitation_ensemble: Input/output normalized precipitation ensemble.
        error2: Output copy of the current error code.
        error3: Output copy of the current error code.
    """
    with computation(FORWARD), interval(0, 1):
        if error[0, 0][plume] == 0:
            level = 0
            while level <= cloud_top[0, 0][plume]:
                updraft = updraft_rain.at(K=level, ddim=[plume])
                downdraft = efficiency[0, 0][plume] * downdraft_rain.at(K=level, ddim=[plume])
                member = 0
                while member < 16:
                    # Summation order must match Fortran (not reproducible if the rain terms are added first)
                    precipitation_ensemble[0, 0][member] = precipitation_ensemble[0, 0][member] + updraft + downdraft
                    member += 1
                level += 1
            if precipitation_ensemble[0, 0][6] < 1.0e-6 and autoconversion > 0.0:
                error[0, 0][plume] = 18
                member = 0
                while member < 16:
                    precipitation_ensemble[0, 0][member] = 0.0
                    member += 1
            member = 0
            while member < 16:
                if precipitation_ensemble[0, 0][member] < 1.0e-5:
                    precipitation_ensemble[0, 0][member] = 0.0
                member += 1
        error2 = error[0, 0][plume]
        error3 = error[0, 0][plume]


def _deep_and_mid_closure(
    plume: Int,
    error: IntFieldIJPlume,
    updraft_origin: IntFieldIJPlume,
    cloud_base: IntFieldIJPlume,
    pbl_level: IntFieldIJ,
    ocean_fraction: FloatFieldIJ,
    pressure: FloatField,
    omega: FloatField,
    vapor: FloatField,
    energy_tendency: FloatField,
    forced_cloud_energy: FloatField,
    forced_environment_energy: FloatField,
    velocity_scale: FloatFieldIJ,
    work: FloatFieldIJ,
    forced_work: FloatFieldIJ,
    modified_work: FloatFieldIJ,
    boundary_work: FloatFieldIJ,
    mass_flux_factor: FloatFieldIJ,
    adjustment_time: FloatFieldIJ,
    precipitation_ensemble: FloatFieldIJEnsemble,
    deep_ensemble: FloatFieldIJEnsemble,
    mid_ensemble: FloatFieldIJEnsemble,
    moisture_convergence: FloatFieldIJ,
    diurnal_adjustment: FloatFieldIJ,
) -> None:
    """Calculate deep or congestus closure ensembles.

    Args:
        plume: Deep or congestus plume index.
        choice: Fortran one-based closure selector, or zero for ensemble closure.
        error: Input column error codes by plume.
        updraft_origin: Input zero-based updraft origin by plume.
        cloud_base: Input zero-based cloud base by plume.
        pbl_level: Input zero-based boundary-layer top.
        ocean_fraction: Input ocean fraction.
        pressure: Input cloud-level pressure [hPa].
        omega: Input model pressure velocity [Pa s-1].
        vapor: Input forced environmental vapor [kg kg-1].
        energy_tendency: Input grid-scale energy forcing [J kg-1 s-1].
        forced_cloud_energy: Input forced updraft energy [J kg-1].
        forced_environment_energy: Input forced cloud-level energy [J kg-1].
        velocity_scale: Input boundary-layer velocity scale [m s-1].
        work: Input initial cloud work [J kg-1].
        forced_work: Input forced cloud work [J kg-1].
        modified_work: Input modified cloud work [J kg-1].
        boundary_work: Input boundary-layer cloud work [J kg-1].
        mass_flux_factor: Input normalized mass-flux factor.
        adjustment_time: Input convective adjustment time [s].
        precipitation_ensemble: Input normalized precipitation ensemble.
        deep_ensemble: Input/output 16-member deep closure ensemble.
        mid_ensemble: Input/output 16-member congestus closure ensemble.
        moisture_convergence: Input/output moisture convergence.
        diurnal_adjustment: Output diurnal mass-flux adjustment.
    """
    from __externals__ import CLOSURE_CONGESTUS, CLOSURE_DEEP, DEEP, DICYCLE, DTIME, GRAV

    with computation(FORWARD), interval(0, 1):
        if plume == constants.DEEP:
            choice = CLOSURE_DEEP
        else:
            choice = CLOSURE_CONGESTUS

        member = 0
        while member < 16:
            if plume == DEEP:
                deep_ensemble[0, 0][member] = 0.0
            else:
                mid_ensemble[0, 0][member] = 0.0
            member += 1
        diurnal_adjustment = 0.0
        if error[0, 0][plume] == 0:
            xk = (modified_work - forced_work) / mass_flux_factor
            if xk <= 0.0 and xk > -0.1 * mass_flux_factor:
                xk = -0.1 * mass_flux_factor
            if xk > 0.0 and xk < 1.0e-2:
                xk = 1.0e-2
            if plume == DEEP:
                forcing = (forced_work - work) / DTIME
                stability = max(0.0, forcing)
                base = cloud_base[0, 0][plume]
                level = max(0, base - 1)
                omega_sum = 0.0
                count = 0
                while level <= base + 1:
                    omega_sum = omega_sum - omega.at(K=level) / GRAV
                    count += 1
                    level += 1
                omega_flux = max(0.0, omega_sum / float(count))
                moisture_convergence = max(0.0, -omega.at(K=base) * vapor.at(K=base) / GRAV)
                betts = forced_work / adjustment_time
                if choice == 0 and forcing < 0.0:
                    betts = 0.0
                if xk < 0.0:
                    stability = max(0.0, -stability / xk)
                    betts = max(0.0, -betts / xk)
                else:
                    stability = 0.0
                    betts = 0.0
                deep_ensemble[0, 0][0] = stability
                deep_ensemble[0, 0][1] = stability
                deep_ensemble[0, 0][2] = stability
                deep_ensemble[0, 0][15] = stability
                deep_ensemble[0, 0][3] = omega_flux
                deep_ensemble[0, 0][4] = omega_flux
                deep_ensemble[0, 0][5] = omega_flux
                deep_ensemble[0, 0][13] = omega_flux
                deep_ensemble[0, 0][6] = max(0.0, moisture_convergence / max(1.0e-3, precipitation_ensemble[0, 0][6]))
                deep_ensemble[0, 0][7] = max(0.0, moisture_convergence / max(1.0e-3, precipitation_ensemble[0, 0][7]))
                deep_ensemble[0, 0][8] = max(0.0, moisture_convergence / max(1.0e-3, precipitation_ensemble[0, 0][8]))
                deep_ensemble[0, 0][14] = max(0.0, moisture_convergence / max(1.0e-3, precipitation_ensemble[0, 0][14]))
                deep_ensemble[0, 0][9] = betts
                deep_ensemble[0, 0][10] = betts
                deep_ensemble[0, 0][11] = betts
                deep_ensemble[0, 0][12] = betts
                if choice != 0:
                    selected = deep_ensemble[0, 0][choice - 1]
                    member = 0
                    while member < 16:
                        deep_ensemble[0, 0][member] = selected
                        member += 1
                else:
                    member = 0
                    while member < 16:
                        deep_ensemble[0, 0][member] = (1.0 - ocean_fraction) * betts + ocean_fraction * deep_ensemble[0, 0][member]
                        member += 1
                if DICYCLE == 1 or DICYCLE == 6:
                    if xk < 0.0:
                        diurnal_adjustment = max(0.0, -(forced_work - boundary_work) / adjustment_time / xk)
                    diurnal_adjustment = deep_ensemble[0, 0][9] - diurnal_adjustment
                elif DICYCLE == 3:
                    if xk < 0.0:
                        diurnal_adjustment = max(0.0, -5.0 * max(0.0, -(forced_work - work) / DTIME) / xk)
                    member = 0
                    while member < 16:
                        deep_ensemble[0, 0][member] = diurnal_adjustment
                        member += 1
                    diurnal_adjustment = 0.0
            else:
                if DICYCLE == 0 or DICYCLE == 1 or DICYCLE == 6:
                    diurnal_adjustment = max(0.0, -(boundary_work / adjustment_time) / xk)
                if xk < 0.0:
                    mid_ensemble[0, 0][2] = max(0.0, -(forced_work / adjustment_time) / xk)
                    mid_ensemble[0, 0][3] = diurnal_adjustment
                if updraft_origin[0, 0][plume] <= pbl_level:
                    level = 0
                    blqe = 0.0
                    while level <= cloud_base[0, 0][plume]:
                        blqe = blqe + 100.0 * energy_tendency.at(K=level) * (pressure.at(K=level) - pressure.at(K=level + 1)) / GRAV
                        level += 1
                    base = cloud_base[0, 0][plume]
                    excess = max(forced_cloud_energy.at(K=base) - forced_environment_energy.at(K=base), 10.0)
                    mid_ensemble[0, 0][1] = max(0.0, blqe / excess)
                mid_ensemble[0, 0][0] = 0.03 * velocity_scale
                if choice == 4 and DICYCLE > 0:
                    diurnal_adjustment = 0.0
                if choice == 5:
                    mid_ensemble[0, 0][4] = 0.05 * mid_ensemble[0, 0][3]
                    diurnal_adjustment = 0.0


def _effective_precipitation(
    plume: Int,
    error: IntFieldIJPlume,
    efficiency: FloatFieldIJPlume,
    updraft_rain: FloatFieldPlume,
    downdraft_rain: FloatFieldPlume,
    effective_rain: FloatField,
) -> None:
    """Combine normalized updraft rain and downdraft evaporation.

    Args:
        plume: Plume index.
        error: Input column error codes by plume.
        efficiency: Input scaled downdraft efficiency by plume.
        updraft_rain: Input normalized updraft precipitation by plume.
        downdraft_rain: Input normalized downdraft evaporation by plume.
        effective_rain: Input/output normalized effective precipitation.
    """
    with computation(PARALLEL), interval(0, -1):
        if error[0, 0][plume] == 0:
            effective_rain = updraft_rain[0, 0, 0][plume] + efficiency[0, 0][plume] * downdraft_rain[0, 0, 0][plume]


class EnvironmentalFeedbacksAndMassConservation(NDSLRuntime):
    """Section 7 environmental feedbacks and cloud closure."""

    def __init__(self, stencil_factory: StencilFactory, quantity_factory: QuantityFactory, config: GFConfig, scheme_config: GF2020CumulusParameterizationConfig) -> None:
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
            func=_explicit_feedbacks,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"ALP1": config.ALP1, "GRAV": MAPL_GRAV, "XLF": constants.XLF},
        )
        self._implicit_momentum_coefficients = stencil_factory.from_dims_halo(
            func=_implicit_momentum_coefficients,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"ALP1": config.ALP1, "DTIME": config.DTIME, "GRAV": MAPL_GRAV},
        )
        self._tridiag = stencil_factory.from_dims_halo(func=tridiag, compute_dims=[I_DIM, J_DIM, K_DIM])
        self._implicit_momentum_tendency = stencil_factory.from_dims_halo(
            func=_implicit_momentum_tendency, compute_dims=[I_DIM, J_DIM, K_DIM], externals={"DTIME": config.DTIME}
        )
        self._update_environment = stencil_factory.from_dims_halo(
            func=_update_environment,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"CP": constants.CP, "XLF": constants.XLF, "XLV": constants.XLV},
        )
        self._modified_cloud_source = stencil_factory.from_dims_halo(
            func=_modified_cloud_source,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "AVE_LAYER_DP": config.AVE_LAYER_DP,
                "AVE_LAYER_MD": config.AVE_LAYER_MD,
                "BC_METH": config.BC_METH,
            },
        )
        thermodynamics = {"CP": constants.CP, "GRAV": MAPL_GRAV, "XLV": constants.XLV, "MAX_QSAT": constants.MAX_QSAT}
        self._cup_env = stencil_factory.from_dims_halo(
            func=cup_env,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={**thermodynamics, "SATUR_CALC": scheme_config.general.SATUR_CALC},
        )
        self._cup_env_clev = stencil_factory.from_dims_halo(
            func=cup_env_clev,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={**thermodynamics, "CLEV_GRID": scheme_config.general.CLEV_GRID},
        )
        self._modified_cloud_energy = stencil_factory.from_dims_halo(
            func=_modified_cloud_energy,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"XLF": constants.XLF},
        )
        self._modified_cloud_work = stencil_factory.from_dims_halo(
            func=_modified_cloud_work,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"CP": constants.CP, "GRAV": MAPL_GRAV},
        )
        self._precipitation_ensemble = stencil_factory.from_dims_halo(
            func=_precipitation_ensemble,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )
        self._deep_and_mid_closure = stencil_factory.from_dims_halo(
            func=_deep_and_mid_closure,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={
                "CLOSURE_CONGESTUS": config.CLOSURE_CONGESTUS,
                "CLOSURE_DEEP": config.CLOSURE_DEEP,
                "DEEP": constants.DEEP,
                "DICYCLE": config.DICYCLE,
                "DTIME": config.DTIME,
                "GRAV": MAPL_GRAV,
            },
        )
        self._effective_precipitation = stencil_factory.from_dims_halo(
            func=_effective_precipitation,
            compute_dims=[I_DIM, J_DIM, K_DIM],
        )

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
            plume,
            error,
            cloud_base,
            cloud_top,
            u,
            v,
            height,
            pressure,
            updraft_precipitation,
            downdraft_evaporation,
            minimum_efficiency,
            maximum_efficiency,
            downdraft_scale,
            efficiency,
            ensemble_efficiency,
            scaled_efficiency,
        )
        self._environmental_mass_flux(plume, error, updraft_flux, downdraft_flux, scaled_efficiency, environment_flux)

        # 7.1 Vertical discretization feedback forms.
        self._explicit_feedbacks(
            plume,
            error,
            cloud_top,
            scaled_efficiency,
            cloud_pressure,
            cloud_height,
            updraft_flux,
            downdraft_flux,
            updraft_u,
            updraft_v,
            downdraft_u,
            downdraft_v,
            cloud_u,
            cloud_v,
            updraft_energy,
            downdraft_energy,
            environment_energy,
            updraft_vapor,
            downdraft_vapor,
            environment_vapor,
            updraft_condensate,
            updraft_rain,
            downdraft_rain,
            updraft_detrainment,
            downdraft_detrainment,
            downdraft_buoyancy,
            c1d,
            melting,
            tendency_u,
            tendency_v,
            tendency_energy,
            tendency_vapor,
            tendency_condensate,
            tendency_buoyancy,
            subsidence_energy,
            subsidence_vapor,
        )
        if self._config.ALP1 > 0.0:
            self._implicit_momentum_coefficients(
                plume,
                error,
                cloud_top,
                scaled_efficiency,
                cloud_pressure,
                environment_flux,
                updraft_flux,
                downdraft_flux,
                updraft_u,
                updraft_v,
                downdraft_u,
                downdraft_v,
                u,
                v,
                self._locals.rhs_u,
                self._locals.rhs_v,
                self._locals.lower,
                self._locals.diagonal,
                self._locals.upper,
            )
            self._tridiag(plume, error, cloud_top, self._locals.lower, self._locals.diagonal, self._locals.upper, self._locals.factor, self._locals.rhs_u)
            self._tridiag(plume, error, cloud_top, self._locals.lower, self._locals.diagonal, self._locals.upper, self._locals.factor, self._locals.rhs_v)
            self._implicit_momentum_tendency(plume, error, cloud_top, u, v, self._locals.rhs_u, self._locals.rhs_v, tendency_u, tendency_v)
        self._update_environment(
            plume,
            error,
            mass_flux_factor,
            model_energy,
            model_vapor,
            model_temperature,
            liquid_fraction,
            tendency_energy,
            tendency_vapor,
            tendency_condensate,
            subsidence_energy,
            subsidence_vapor,
            tendency_temperature,
            subsidence_temperature,
            modified_energy,
            modified_vapor,
            modified_temperature,
        )

    def complete_closure(
        self,
        plume: Int,
        error: Local,
        updraft_origin: Local,
        start_level: Local,
        lcl: Local,
        cloud_base: Local,
        cloud_top: Local,
        pbl_level: Local,
        ocean_fraction: Local,
        pressure: Local,
        surface_pressure: Local,
        topography: Local,
        u: Local,
        v: Local,
        tendency_energy: Local,
        mass_flux_factor: Local,
        forced_source_energy: Local,
        modified_source_energy: Local,
        modified_height: Local,
        modified_temperature: Local,
        modified_vapor: Local,
        modified_saturation: Local,
        modified_energy: Local,
        modified_saturated_energy: Local,
        cloud_saturation: Local,
        cloud_vapor: Local,
        cloud_energy: Local,
        cloud_saturated_energy: Local,
        cloud_height: Local,
        cloud_pressure: Local,
        cloud_gamma: Local,
        cloud_temperature: Local,
        cloud_u: Local,
        cloud_v: Local,
        modified_flux: Local,
        updraft_entrainment: Local,
        updraft_detrainment: Local,
        liquid_fraction: Local,
        condensate: Local,
        modified_cloud_energy: Local,
        modified_buoyancy: Local,
        modified_work: Local,
        efficiency: Local,
        autoconversion: Local,
        updraft_rain: Local,
        downdraft_rain: Local,
        precipitation_ensemble: Local,
        error2: Local,
        error3: Local,
        deep_ensemble: Local,
        mid_ensemble: Local,
        omega: Local,
        forced_vapor: Local,
        forcing_energy: Local,
        forced_cloud_energy: Local,
        forced_cloud_environment_energy: Local,
        velocity_scale: Local,
        work: Local,
        forced_work: Local,
        boundary_work: Local,
        adjustment_time: Local,
        moisture_convergence: Local,
        diurnal_adjustment: Local,
        effective_rain: Local,
    ) -> None:
        """Complete the modified-cloud and deep/congestus closure calculations.

        Args:
            plume: Deep or congestus plume index.
            error: Input/output column error codes by plume.
            updraft_origin: Input zero-based updraft origin by plume.
            start_level: Input zero-based cloud integration start.
            lcl: Input zero-based lifting-condensation level by plume.
            cloud_base: Input zero-based cloud base by plume.
            cloud_top: Input zero-based cloud top by plume.
            pbl_level: Input zero-based boundary-layer top.
            ocean_fraction: Input ocean fraction.
            pressure: Input model-level pressure [hPa].
            surface_pressure: Input surface pressure [hPa].
            topography: Input surface height [m].
            u: Input model-level zonal wind [m s-1].
            v: Input model-level meridional wind [m s-1].
            tendency_energy: Input normalized environmental energy tendency.
            mass_flux_factor: Input normalized mass-flux factor.
            forced_source_energy: Input forced source energy [J kg-1].
            modified_source_energy: Input/output modified source energy [J kg-1].
            modified_height: Input fixed model-level height [m].
            modified_temperature: Input modified model-level temperature [K].
            modified_vapor: Input modified model-level vapor [kg kg-1].
            modified_saturation: Output modified model-level saturation vapor [kg kg-1].
            modified_energy: Input/output modified model-level energy [J kg-1].
            modified_saturated_energy: Output modified model-level saturation energy [J kg-1].
            cloud_saturation: Output modified cloud-level saturation vapor [kg kg-1].
            cloud_vapor: Output modified cloud-level vapor [kg kg-1].
            cloud_energy: Output modified cloud-level environmental energy [J kg-1].
            cloud_saturated_energy: Output modified cloud-level saturation energy [J kg-1].
            cloud_height: Output modified cloud-level height [m].
            cloud_pressure: Output cloud-level pressure [hPa].
            cloud_gamma: Output modified cloud-level thermodynamic coefficient.
            cloud_temperature: Output modified cloud-level temperature [K].
            cloud_u: Output cloud-level zonal wind [m s-1].
            cloud_v: Output cloud-level meridional wind [m s-1].
            modified_flux: Input/output modified updraft mass-flux profile.
            updraft_entrainment: Input updraft entrainment profile.
            updraft_detrainment: Input updraft detrainment profile.
            liquid_fraction: Input condensate liquid fraction.
            condensate: Input retained condensate by plume [kg kg-1].
            modified_cloud_energy: Output modified updraft energy [J kg-1].
            modified_buoyancy: Output modified updraft energy excess [J kg-1].
            modified_work: Output modified cloud work [J kg-1].
            efficiency: Input scaled downdraft efficiency by plume.
            autoconversion: Input plume autoconversion coefficient.
            updraft_rain: Input normalized updraft precipitation by plume.
            downdraft_rain: Input normalized downdraft evaporation by plume.
            precipitation_ensemble: Input/output normalized precipitation ensemble.
            error2: Output copy of the current error code.
            error3: Output copy of the current error code.
            deep_ensemble: Input/output 16-member deep closure ensemble.
            mid_ensemble: Input/output 16-member congestus closure ensemble.
            omega: Input model pressure velocity [Pa s-1].
            forced_vapor: Input forced environmental vapor [kg kg-1].
            forcing_energy: Input grid-scale energy forcing [J kg-1 s-1].
            forced_cloud_energy: Input forced updraft energy [J kg-1].
            forced_cloud_environment_energy: Input forced cloud-level energy [J kg-1].
            velocity_scale: Input boundary-layer velocity scale [m s-1].
            work: Input initial cloud work [J kg-1].
            forced_work: Input forced cloud work [J kg-1].
            boundary_work: Input boundary-layer cloud work [J kg-1].
            adjustment_time: Input convective adjustment time [s].
            moisture_convergence: Input/output moisture convergence.
            diurnal_adjustment: Output diurnal mass-flux adjustment.
            effective_rain: Input/output normalized effective precipitation.
        """

        self._modified_cloud_source(
            plume,
            error,
            updraft_origin,
            ocean_fraction,
            pressure,
            tendency_energy,
            mass_flux_factor,
            forced_source_energy,
            modified_source_energy,
        )
        self._cup_env(
            plume,
            error,
            modified_temperature,
            modified_vapor,
            pressure,
            modified_height,
            modified_saturation,
            modified_energy,
            modified_saturated_energy,
        )
        self._cup_env_clev(
            plume,
            error,
            modified_temperature,
            modified_saturation,
            modified_vapor,
            modified_energy,
            modified_saturated_energy,
            modified_height,
            pressure,
            u,
            v,
            surface_pressure,
            topography,
            cloud_saturation,
            cloud_vapor,
            cloud_energy,
            cloud_saturated_energy,
            cloud_height,
            cloud_pressure,
            cloud_gamma,
            cloud_temperature,
            cloud_u,
            cloud_v,
        )
        self._modified_cloud_energy(
            plume,
            error,
            cloud_top,
            start_level,
            modified_source_energy,
            modified_flux,
            updraft_entrainment,
            updraft_detrainment,
            modified_energy,
            cloud_saturated_energy,
            liquid_fraction,
            condensate,
            modified_cloud_energy,
        )
        self._modified_cloud_work(
            plume,
            error,
            lcl,
            cloud_base,
            cloud_top,
            modified_cloud_energy,
            cloud_energy,
            cloud_saturated_energy,
            cloud_height,
            modified_flux,
            cloud_gamma,
            cloud_temperature,
            modified_buoyancy,
            modified_work,
        )
        self._precipitation_ensemble(
            plume,
            error,
            cloud_top,
            efficiency,
            autoconversion,
            updraft_rain,
            downdraft_rain,
            precipitation_ensemble,
            error2,
            error3,
        )
        self._deep_and_mid_closure(
            plume,
            error,
            updraft_origin,
            cloud_base,
            pbl_level,
            ocean_fraction,
            cloud_pressure,
            omega,
            forced_vapor,
            forcing_energy,
            forced_cloud_energy,
            forced_cloud_environment_energy,
            velocity_scale,
            work,
            forced_work,
            modified_work,
            boundary_work,
            mass_flux_factor,
            adjustment_time,
            precipitation_ensemble,
            deep_ensemble,
            mid_ensemble,
            moisture_convergence,
            diurnal_adjustment,
        )
        self._effective_precipitation(plume, error, efficiency, updraft_rain, downdraft_rain, effective_rain)
