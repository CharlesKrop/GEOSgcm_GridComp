# Fortran Port Mapping: ConvPar GF2020

Source of truth: `ConvPar_GF2020.F90`.

This document records the first from-scratch GF2020 port baseline.  It does not
reference or reuse `pyMoist/convection/GF_2020_old`.

## Routine boundaries

- `GF2020_INTERFACE`, lines 172-713: GEOS host mapping, vertical/state conversion,
  driver call, feedback/tendency export, and diagnostic mapping.
- `GF2020_DRV`, lines 714-1271: column setup, surface/PBL forcing, deep/mid/shallow
  plume loop, moisture limiting, and tendency aggregation.
- `CUP_gf`, lines 1272-3471: one-column one-plume convective calculation.

The host dispatch calls the native routine through `GEOS_GF_InterfaceMod.F90`.
The `USE_PYMOIST_GF2020` Python bridge path also dispatches to
`pyMoist.fortran.param_interfaces.convection.GF2020_interface`; the new runtime
under `pyMoist/convection/gf` must remain independent of that bridge's old
implementation state.

## NDSL package boundary

- `pyMoist/convection/gf/gf.py`: top-level interface orchestration.
- `pyMoist/convection/gf/preprocessing.py`: maps the GEOS/GF interface inputs
  and derives GF pressure/height fields.
- `pyMoist/convection/gf/cumulus_parameterization/gf2020.py`: GF2020_DRV and
  three-plume orchestration boundary.
- `pyMoist/convection/gf/cumulus_parameterization/driver/`: pre-plume, plume
  configuration/reset, and post-plume stages.
- `pyMoist/convection/gf/cumulus_parameterization/postprocessing.py`: aggregate
  plume outputs and feed host tendencies.
- `pyMoist/convection/gf/postprocessing.py`: final GF2020_INTERFACE export.

## Level and plume indexing

- NDSL fields use 0-based K.  Fortran 1-based level `k` maps to `k-1`.
- GF vertical work arrays are oriented top-to-bottom in the source.  The
  `flip` vector in `GF2020_INTERFACE` is the boundary for reversing host levels
  and must be represented explicitly in the Python interface/translator.
- Interface fields use `K_INTERFACE_DIM` and require interface-domain handling.
- Source plume indices are named deep=1, shallow=2, mid=3 by
  `ConvPar_GF2020.F90` module comments.  Processing order is shallow/mid/deep
  or shallow/deep/mid according to `SH_MD_DP`.

## First implementation mapping

- GF module defaults: source lines 19-159.
- Host mapping: source lines 322-440.
- Vertical and PBL setup: source lines 930-1023.
- Three-plume loop and CUP call: source lines 1026-1107.
- Negative moisture and aggregate feedback: source lines 1113-1176.
- Momentum, microphysics, and tracer feedback: source lines 1178-1228.
- CUP initialization and plume limits: source lines 1272-1568.
- Environment/thermodynamics: source lines 1570-1690.
- Trigger/cloud base/LCL: source lines 1691-1799.
- Updraft/downdraft and buoyancy: source lines 1800-2324.
- Closure and forcing: source lines 2335-2603.
- Ensemble closure and operator feedback: source lines 2932-3054.
- Grid-scale tendency and precipitation: source lines 3064-3180.
- Lightning and diagnostics: source lines 3200 onward.
- Chemistry/tracer handling: source lines 2680-2890 and 3051-3335.

## Direct CUP helper subroutines

The direct helper inventory for `CUP_gf` includes, in source order:
`gen_random`, `cup_env`, `cup_env_clev`, `SOUND`, `get_partition_liq_ice`,
`precip_cwv_factor`, `get_cloud_bc`, `get_lcl`, `cup_cloud_limits`,
`cup_minimi`, `rates_up_pdf`, `get_inversion_layers`, `get_zu_zd_pdf`,
`get_lateral_massflux`, `get_buoyancy`, `cup_up_moisture_light`,
`cup_up_vvel`, `cup_up_moisture_2M`, `cup_up_moisture`,
`get_melting_profile`, `get_delmix`, `cup_dd_moisture`, `cup_up_aa0`,
`cup_up_aa1bl`, `cup_dd_edt`, `tridiag`, `fct1d3`, `bidiag`,
`apply_cup_up_detrain_operator`, `enforce_2m_split_tendency_conservation`,
`ke_to_heating`, `cup_output_ens_3d`, `rain_evap_below_cloudbase`,
`get_precip_fluxes`, `cup_up_lightning`, `cup_up_rain`,
`cup_forcing_ens_3d`, `cup_forcing_ens_3d_mid`, `cup_up_cape`,
`cup_forcing_ens_3d_shal`, and chemistry/diagnostic helpers.

## Configuration gates

- `GF_ENV_SETTING`: CURRENT or DYNAMICS.
- `ADV_TRIGGER`: 0, 2 uses an additional perturbation profile.
- `DOWNDRAFT`, `VERT_DISCR`, `USE_INV_LAYERS`, `FIX_NEGATIVES`.
- `USE_MOMENTUM_TRANSP`, `USE_TRACER_TRANSP`, `CONVECTION_TRACER`.
- `APPLY_SUB_MP`, `USE_REBCB`, `LIGHTNING_DIAG`, `OUTPUT_SOUND`.
- `USE_CUP_2M_MOISTURE`, `FRAC_MODIS`, `USE_WETBULB`, `EVAP_FIX`.
- `SH_MD_DP` controls plume processing order.
- Deep/mid/shallow active switches and closure choices from `icumulus_gf`,
  `cumulus_type`, `closure_choice`, `cum_entr_rate`, and `cum_cap_maxs`.

## Initial error-prone boundaries

1. Host/K inversion and PBL level conversion.
2. Interface pressure/height midpoint and surface writes.
3. Plume axis ordering versus source 1,2,3 indices.
4. `SH_MD_DP` processing order and aggregate output.
5. 2D versus 3D field-domain mismatches in stencils.
6. Read-after-write and offset reads in CUP helper routines.
7. Cumulated precipitation and mass-flux profiles require split stencils.
8. 2M tendency conservation and optional aerosol number/mass outputs.
9. Negative moisture/tracer scaling must happen after all active plume sums.
