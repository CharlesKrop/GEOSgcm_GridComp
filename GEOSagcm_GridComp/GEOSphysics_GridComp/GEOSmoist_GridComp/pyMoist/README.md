# pyMoist

`pyMoist` is the [NDSL](https://github.com/NOAA-GFDL/NDSL) version of the NASA GMAO's GEOS Moist physics and it's required interface to GEOS.

The status of the ported schemes goes as follows:

- GFDL One Moment Microphysics (GFDL 1M): [ported](https://github.com/FlorianDeconinck/GEOSgcm_GridComp/tree/develop/UW_and_GFDL1M/GEOSagcm_GridComp/GEOSphysics_GridComp/GEOSmoist_GridComp/pyMoist/pyMoist/microphysics/GFDL_1M), [numerical regression done](https://github.com/FlorianDeconinck/GEOSgcm_GridComp/tree/develop/UW_and_GFDL1M/GEOSagcm_GridComp/GEOSphysics_GridComp/GEOSmoist_GridComp/pyMoist/tests/translate_tests/microphysics/GFDL_1M), scientific validation on single column in progress.

- University of Washington Shallow Convection (UW): [ported](https://github.com/FlorianDeconinck/GEOSgcm_GridComp/tree/develop/UW_and_GFDL1M/GEOSagcm_GridComp/GEOSphysics_GridComp/GEOSmoist_GridComp/pyMoist/pyMoist/convection/UW), [numerical regression done](https://github.com/FlorianDeconinck/GEOSgcm_GridComp/tree/develop/UW_and_GFDL1M/GEOSagcm_GridComp/GEOSphysics_GridComp/GEOSmoist_GridComp/pyMoist/tests/translate_tests/convection/UW), scientific validationon single column in progress.

- Greil-Freitas Deep Convection (GF2020): porting done, integration ongoing.

We have no plans of porting the BACM_1M, MGB2_3M, RAS or THOM_1M schemes.

## Testing

The `tests/savepoint` folder contains the numerical regression testing that served to port the code from the original Fortran. It tests that the difference from original Fortran is minimal.

Note: bit to bit equivalence is not possible considering the targeted hardware and the change of compiled language (NDSL uses C).

## Interface to Fortran

The `fortran/param_interfaces` contains the hook to the MAPL-powered Fortan-Python bridge

### Physics state

[`PhysicsState`](pyMoist/state.py) is composed of substates rather than
holding quantities directly. Each substate groups related fields; scheme-specific
states are nested under their process state:

```text
PhysicsState
|-- atmos, grid_data, surface, boundary_layer, dynamics_input, forcing
|-- mixing_ratio, cloud_fraction, concentration
|-- convection_state: ConvectionState
|   |-- deep_tendencies, deep_cloud, deep_precipitation, deep_fill_tendencies
|   `-- gf_state: GFState (plume, closure, convection_tracer)
`-- microphysics_state: MicrophysicsState
    |-- surface, vertical_motion, liquid_water_static_energy, total_water
    |-- cloud, radar, radiation_field, cloud_particle_effective_radius
    |-- anvil, tendencies, mass_fraction
    |-- precipitation_at_surface, non_anvil_large_scale
    `-- gfdl1m_state: GFDL1MState
        |-- radar, fall_speed
        `-- fill_negative_tendency_cloud_macro, fill_negative_tendency_cloud_micro
```

The top-level categories hold fields written by both convection and
microphysics, along with shared inputs and related fields kept together.
[`ConvectionState`](pyMoist/convection/state.py) holds deep-convection
tendencies, cloud and precipitation exports, including fields read by
microphysics. [`GFState`](pyMoist/convection/gf/state.py) holds GF-specific
plume and closure diagnostics and the cold-pool memory. The
`grid_data` substate groups grid-cell area, the Moist prologue's convective
fraction and surface type, plus latitude and longitude.
[`MicrophysicsState`](pyMoist/microphysics/state.py) groups fields written by
multiple microphysics schemes, while
[`GFDL1MState`](pyMoist/microphysics/gfdl_1m/state.py) holds GFDL-specific
fields. Related fields remain grouped even when some members have fewer writers;
for example, all mixing ratios remain together in `PhysicsState`. Fields used by
both GFDL stages have one copy. The GFDL runtime passes a substate to a lower
stage only when that stage uses all of its fields. Each substate inherits from
NDSL's `State` class and can be allocated independently.

The new GF state follows the current `GF_Run` and `GF2020_INTERFACE` fields.
Shared environmental inputs stay in the top-level groups: `dynamics_input`
corresponds to `*_DYN_IN`, and `forcing` contains `DTDTDYN`, `DQVDTDYN`,
`RADSW`, `RADLW`, `DTDT_BL` and `DQDT_BL`. `atmos.buoyancy` corresponds to
the Moist prologue's `BYNCY`. The boundary-layer field
`boundary_layer_level_for_uw_shallow_conv` corresponds to `KPBL_SC`, including
the value passed to GF. Common fields use `t`, `p`, and `w` for
temperature, pressure, and vertical velocity; pressure velocity uses `omega`.
Derived quantities such as pressure at layer
centers, surface-relative height and precipitation-flux intermediates are
workspaces, not persistent state. Transported chemistry tracers use the
separate `ConvectionTracers` state, not `CNV_TR`.
`CNV_PRC3` and the negative-fill diagnostics use the units of the calculated
values in the new state, which differ from their MAPL export specifications.
No conversion is performed by these state definitions.

The legacy GF and UW runtimes and bridges still use their own state classes;
the new GF state is not wired into them. The GFDL bridge maps its implemented
fields to the existing MAPL states. As with other NDSL states, `empty` does not
initialize field values: a future GF bridge must populate inputs and preserve
the held tendencies on steps when its alarm does not ring.

## Contributing

Couple things to consider when contributing:

- Your branch name must contain the word `dsl`, lower case. somewhere. Good rule of thumb is to call them `dsl/xxxxxx`.
- Run `pre-commit run --all-files` before committing for code guidelines coherency.
- The convention for PR names is `[DSL] xxxx` to distinguish from other/general GEOS PRs.
