from dataclasses import dataclass, field

from ndsl.dsl.typing import Bool, Float, Int


@dataclass
class GF2020Config:
    """Configuration from the GF2020 entry in ConvPar_GF2020.F90.

    Values in this module are source-module defaults. A host namelist must
    override them before production use.
    """

    dt_moist: Float = Float(0.0)

    # General scheme toggles and numerics (Fortran lines 19-26).
    downdraft: Bool = True
    fix_negatives: Bool = False
    vertical_discretization: Int = Int(1)
    cloud_level_grid: Int = Int(1)
    saturation_calculation: Int = Int(1)
    use_inversion_layers: Bool = False
    use_smooth_tend: Int = Int(0)
    max_tendency: Float = Float(100.0)
    output_sound: Int = Int(0)

    # Momentum and plume tuning (Fortran lines 29-65).
    use_momentum_transport: Int = Int(1)
    lambda_deep: Float = Float(0.0)
    lambda_mid: Float = Float(0.0)
    lambda_shallow: Float = Float(2.0)
    min_entrainment_rate: Float = Float(1.0 / 40000.0)
    sgs_vertical_velocity_timescale: Float = Float(0.0)

    # Triggers, memory, and microphysics (Fortran lines 68-91).
    moist_trigger: Int = Int(0)
    adv_trigger: Int = Int(0)
    autoconv: Int = Int(1)
    use_memory: Int = Int(-1)
    convection_tracer: Int = Int(0)
    ocean_cold_pool_tau: Float = Float(6.0 * 3600.0)
    land_cold_pool_tau: Float = Float(6.0 * 3600.0)
    apply_subgrid_microphysics: Int = Int(0)
    use_rain_evaporation_below_cloud_base: Int = Int(1)
    evaporation_fix: Int = Int(1)
    frac_modis: Int = Int(0)
    use_wetbulb: Int = Int(0)
    lightning_diagnostic: Int = Int(0)
    overshoot: Float = Float(0.0)
    use_cloud_dissipation: Float = Float(0.0)
    use_gustiness: Float = Float(0.0)
    use_random_number: Float = Float(0.0)
    dcape_threshold: Float = Float(0.0)
    beta_shallow: Float = Float(2.2)
    use_linear_subcloud_mass_flux: Int = Int(1)

    # Thermodynamic constants used by cup_env/cup_env_clev.
    gravity: Float = Float(9.80665)
    gas_constant_dry_air: Float = Float(287.04)
    gas_constant_water_vapor: Float = Float(461.5)
    specific_heat_dry_air: Float = Float(1004.64)
    latent_heat_vaporization: Float = Float(2.5e6)
    epsilon_vapor: Float = Float(0.622)
    minimum_saturation_mixing_ratio: Float = Float(1.0e-8)
    max_saturation_mixing_ratio: Float = Float(0.05)

    # Zero-difference stability/debug switches (Fortran lines 104-107).
    zero_diff_entrainment: Int = Int(0)
    zero_diff_land: Int = Int(0)
    zero_diff_vertical_velocity: Int = Int(0)

    # Plume order and dimensions from the source (Fortran lines 33-52).
    deep: Int = Int(1)
    shallow: Int = Int(2)
    mid: Int = Int(3)

    cap_maximum: tuple[Float, Float, Float] = field(
        default=(Float(150.0), Float(50.0), Float(150.0))
    )
    mass_flux_adjustment: tuple[Float, Float, Float] = field(
        default=(Float(1.0), Float(1.0), Float(1.0))
    )
    use_excess: tuple[Int, Int, Int] = field(default=(Int(1), Int(1), Int(1)))
