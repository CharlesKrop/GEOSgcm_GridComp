# Fortran Port Mapping: ConvPar GF2020

Source of truth: `ConvPar_GF2020.F90`.

This document records the from-scratch GF2020 port. It does not reference or reuse `pyMoist/convection/GF_2020_old`.

## Implementation mapping table

| Content | File in Fortran | Lines in Fortran | File in Python | Translated lines in Python |
|---|---|---:|---|---:|
| General scheme defaults and numerics | `ConvPar_GF2020.F90` | 19-26 | `pyMoist/convection/gf/config.py` | 16-25 |
| Plume tuning and momentum defaults | `ConvPar_GF2020.F90` | 29-65 | `pyMoist/convection/gf/config.py` | 27-33 |
| Trigger, memory, and microphysics defaults | `ConvPar_GF2020.F90` | 68-91 | `pyMoist/convection/gf/config.py` | 35-55 |
| Thermodynamic constants used by `cup_env`/`cup_env_clev` | `ConvPar_GF2020.F90` | module constants and CUP declarations around 1272-1351 | `pyMoist/convection/gf/config.py` | 57-65 |
| Zero-difference/debug switches | `ConvPar_GF2020.F90` | 104-107 | `pyMoist/convection/gf/config.py` | 67-70 |
| Deep/shallow/mid plume indices and ensemble arrays | `ConvPar_GF2020.F90` | 33-52, 102-104 | `pyMoist/convection/gf/config.py` | 72-83 |
| Top-level runtime composition | `ConvPar_GF2020.F90` | 172-711 | `pyMoist/convection/gf/gf.py` | 11-54 |
| Interface pressure/height conversion | `ConvPar_GF2020.F90` | 322-440 | `pyMoist/convection/gf/preprocessing.py` | 11-20 |
| Mid-level pressure/height derivation | `ConvPar_GF2020.F90` | 322-440 | `pyMoist/convection/gf/preprocessing.py` | 23-34 |
| Surface pressure and land-fraction 2D initialization | `ConvPar_GF2020.F90` | 322-440 | `pyMoist/convection/gf/preprocessing.py` | 37-48 |
| Interface/midpoint/2D preprocessing construction | `GF2020_INTERFACE` setup | 322-440 | `pyMoist/convection/gf/preprocessing.py` | 51-99 |
| GF2020 state allocation and host-state boundary | `GF2020_INTERFACE`, declarations | 185-260 | `pyMoist/convection/gf/state.py` | 6 onward |
| GF2020 workspace allocation | `GF2020_DRV`/`CUP_gf` local arrays | 800-805, 1354-1351 | `pyMoist/convection/gf/locals.py` | 6 onward |
| GF2020 driver setup and plume boundary | `GF2020_DRV` | 714-1268 | `pyMoist/convection/gf/cumulus_parameterization/driver/driver.py` | 12-50 |
| Pre-plume environmental setup and saturation-table initialization | `GF2020_DRV` 930-1023; `CUP_gf` 1570-1607 | `ConvPar_GF2020.F90` 930-1023, 1570-1607 | `pyMoist/convection/gf/cumulus_parameterization/driver/pre_plume_loop.py` | 14-91 |
| Environmental saturation, MSE, and saturated MSE (`SATUR_CALC=1`) | `cup_env`, `itest=-1` | 3752-3887 | `pyMoist/convection/gf/cumulus_parameterization/cup_environment.py` | 10-49 |
| CLEV_GRID=1 surface and midpoint cloud-state preparation | `cup_env_clev`, Tiedtke branch | 3889-4118 | `pyMoist/convection/gf/cumulus_parameterization/cup_environment.py` | 52-83 |
| Cloud saturation, static energies, and gamma | `cup_env_clev`, derived cloud profiles | 3889-4118 | `pyMoist/convection/gf/cumulus_parameterization/cup_environment.py` | 86-123 |
| Stencil construction and config scalar arguments | `cup_env`/`cup_env_clev` call boundaries | 1591-1607 | `pyMoist/convection/gf/cumulus_parameterization/driver/pre_plume_loop.py` | 30-46, 48-91 |

## Routine boundaries

- `GF2020_INTERFACE`, lines 172-711: GEOS host mapping, vertical/state conversion, `GF2020_DRV` call, feedback export, and diagnostics.
- `GF2020_DRV`, lines 714-1268: column setup, surface/PBL forcing, plume loop, moisture limiting, and tendency aggregation.
- `CUP_gf`, lines 1272-3469: one-column one-plume convective calculation.

The host dispatch is in `GEOS_GF_InterfaceMod.F90`; the active native call path is separate from the new `pyMoist/convection/gf` implementation.

## Direct CUP helper subroutines

| Helper/subroutine | Fortran lines | Python status |
|---|---:|---|
| `cup_env` | 3752-3887 | Environment saturation/MSE port present |
| `cup_env_clev` | 3889-4118 | Tiedtke cloud-level state and derived fields port present |
| `get_lcl` | 6146-6217 | Not yet ported |
| `cup_cloud_limits` | 6933-7117 | Not yet ported |
| `get_buoyancy` | within shared CUP region | Not yet ported |
| `rates_up_pdf`, `get_zu_zd_pdf`, `get_lateral_massflux` | 5314 onward | Not yet ported |
| `cup_up_moisture*`, `cup_up_vvel` | 1886-2103 | Not yet ported |
| `cup_dd_moisture`, `cup_dd_edt` | 2178-2324 | Not yet ported |
| Closure and forcing routines | 2335-2603, 4121 onward | Not yet ported |
| Ensemble feedback/output routines | 2932-3068 | Not yet ported |
| Chemistry, precipitation, lightning, and diagnostics | 3064-3458 | Not yet ported |

## Level and plume indexing

- NDSL levels are 0-based. Fortran level `k` maps to `k-1`.
- Interface fields use `K_INTERFACE_DIM` and require `domain add=(2,2,1)` for writes.
- The Fortran plume indices are deep=1, shallow=2, mid=3; the processing loop may be shallow/mid/deep or shallow/deep/mid according to `SH_MD_DP`.
- `GF2020_INTERFACE` vertical fields are top-to-bottom through the `flip` mapping and must retain explicit host/GF orientation conversion.

## Configuration gates

- `GF_ENV_SETTING`: CURRENT or DYNAMICS.
- `ADV_TRIGGER`: 0, 1, 2, and 3 paths.
- `DOWNDRAFT`, `VERT_DISCR`, `USE_INV_LAYERS`, `FIX_NEGATIVES`.
- `USE_MOMENTUM_TRANSP`, `USE_TRACER_TRANSP`, `CONVECTION_TRACER`.
- `APPLY_SUB_MP`, `USE_REBCB`, `LIGHTNING_DIAG`, `OUTPUT_SOUND`.
- `USE_CUP_2M_MOISTURE`, `FRAC_MODIS`, `USE_WETBULB`, `EVAP_FIX`.
- `SH_MD_DP` controls plume processing order.
- Deep/mid/shallow active switches and closure choices come from `icumulus_gf`, `cumulus_type`, `closure_choice`, `cum_entr_rate`, and `cum_cap_maxs`.

## Error-prone translation boundaries

1. Host/K inversion and PBL level conversion.
2. Interface pressure/height midpoint and surface writes.
3. Plume axis ordering versus source 1/2/3 indices.
4. `SH_MD_DP` processing order and aggregate outputs.
5. 2D versus 3D field domains.
6. Read-after-write and offset reads in CUP helper routines.
7. Cumulative precipitation and mass-flux profiles.
8. 2M tendency conservation and aerosol outputs.
9. Negative moisture/tracer scaling after all active plume sums.
