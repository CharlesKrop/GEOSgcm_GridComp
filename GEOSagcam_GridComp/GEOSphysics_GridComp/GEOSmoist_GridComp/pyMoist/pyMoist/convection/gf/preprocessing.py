def prepare_gf2020_interface_fields(
    p_interface: FloatField,
    z_interface: FloatField,
    gf_interface_pressure_mb: FloatField,
    gf_interface_height: FloatField,
) -> None:
    """Map host interface pressure/height fields to GF units (Fortran 322-440)."""
    with computation(PARALLEL), interval(...):
        gf_interface_pressure_mb = p_interface * 0.01
        gf_interface_height = z_interface


def prepare_gf2020_midpoint_fields(
    p_interface: FloatField,
    z_interface: FloatField,
    gf_pressure: FloatField,
    gf_pressure_mb: FloatField,
    gf_height: FloatField,
) -> None:
    """Derive 0-based mid-level GF pressure and height fields."""
    with computation(PARALLEL), interval(0, -1):
        gf_pressure = 0.5 * (p_interface + p_interface[0, 0, 1])
        gf_pressure_mb = gf_pressure * 0.01
        gf_height = 0.5 * (z_interface + z_interface[0, 0, 1])


def prepare_gf2020_2d_fields(
    surface_pressure: FloatFieldIJ,
    gf_surface_pressure_mb: FloatFieldIJ,
    land_fraction: FloatFieldIJ,
    gf_land_fraction_ocean_form: FloatFieldIJ,
    active_column: IntFieldIJ,
) -> None:
    """Initialize source 2D surface and control fields."""
    with computation(PARALLEL), interval(0, 1):
        gf_surface_pressure_mb = surface_pressure * 0.01
        gf_land_fraction_ocean_form = 1.0 - land_fraction
        active_column = 0
