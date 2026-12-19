import dataclasses

from ndsl import Local, LocalState
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.typing import Float, Int

from pyMoist.convection_tracers import CONVECTION_TRACER_DIM


IJ = [I_DIM, J_DIM]
IJK = [I_DIM, J_DIM, K_DIM]
ENSEMBLE_DIM = "gf_closure_ensemble"
FORCING_ENSEMBLE_DIM = "gf_forcing_ensemble"
SHALLOW_ENSEMBLE_DIM = "gf_shallow_closure_ensemble"
TENDENCY_DIM = "gf_tendency_component"


@dataclasses.dataclass
class EnvironmentLocals:
    """Parameterization environment, including cloud-level and forced profiles."""

    he: Local = dataclasses.field(
        metadata={
            "name": "he",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    hes: Local = dataclasses.field(
        metadata={
            "name": "hes",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    qes: Local = dataclasses.field(
        metadata={
            "name": "qes",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    z: Local = dataclasses.field(
        metadata={
            "name": "z",
            "dims": IJK,
            "units": "m",
            "dtype": Float,
        }
    )
    heo: Local = dataclasses.field(
        metadata={
            "name": "heo",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    heso: Local = dataclasses.field(
        metadata={
            "name": "heso",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    qeso: Local = dataclasses.field(
        metadata={
            "name": "qeso",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    zo: Local = dataclasses.field(
        metadata={
            "name": "zo",
            "dims": IJK,
            "units": "m",
            "dtype": Float,
        }
    )
    qes_cup: Local = dataclasses.field(
        metadata={
            "name": "qes_cup",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    q_cup: Local = dataclasses.field(
        metadata={
            "name": "q_cup",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    he_cup: Local = dataclasses.field(
        metadata={
            "name": "he_cup",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    hes_cup: Local = dataclasses.field(
        metadata={
            "name": "hes_cup",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    z_cup: Local = dataclasses.field(
        metadata={
            "name": "z_cup",
            "dims": IJK,
            "units": "m",
            "dtype": Float,
        }
    )
    p_cup: Local = dataclasses.field(
        metadata={
            "name": "p_cup",
            "dims": IJK,
            "units": "hPa",
            "dtype": Float,
        }
    )
    po_cup: Local = dataclasses.field(
        metadata={
            "name": "po_cup",
            "dims": IJK,
            "units": "hPa",
            "dtype": Float,
        }
    )
    gamma_cup: Local = dataclasses.field(
        metadata={
            "name": "gamma_cup",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    t_cup: Local = dataclasses.field(
        metadata={
            "name": "t_cup",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    qeso_cup: Local = dataclasses.field(
        metadata={
            "name": "qeso_cup",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    qo_cup: Local = dataclasses.field(
        metadata={
            "name": "qo_cup",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    heo_cup: Local = dataclasses.field(
        metadata={
            "name": "heo_cup",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    heso_cup: Local = dataclasses.field(
        metadata={
            "name": "heso_cup",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    zo_cup: Local = dataclasses.field(
        metadata={
            "name": "zo_cup",
            "dims": IJK,
            "units": "m",
            "dtype": Float,
        }
    )
    gammao_cup: Local = dataclasses.field(
        metadata={
            "name": "gammao_cup",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    tn_cup: Local = dataclasses.field(
        metadata={
            "name": "tn_cup",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    u_cup: Local = dataclasses.field(
        metadata={
            "name": "u_cup",
            "dims": IJK,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    v_cup: Local = dataclasses.field(
        metadata={
            "name": "v_cup",
            "dims": IJK,
            "units": "m s-1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class PlumeForcingLocals:
    """Driver-loop thermodynamic forcing and plume-specific surface excess."""

    temperature: Local = dataclasses.field(
        metadata={
            "name": "temperature",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    vapor: Local = dataclasses.field(
        metadata={
            "name": "vapor",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    boundary_layer_temperature: Local = dataclasses.field(
        metadata={
            "name": "boundary_layer_temperature",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    boundary_layer_vapor: Local = dataclasses.field(
        metadata={
            "name": "boundary_layer_vapor",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    moist_static_energy_tendency: Local = dataclasses.field(
        metadata={
            "name": "moist_static_energy_tendency",
            "dims": IJK,
            "units": "J kg-1 s-1",
            "dtype": Float,
        }
    )
    minimum_tendency: Local = dataclasses.field(
        metadata={
            "name": "minimum_tendency",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    distance: Local = dataclasses.field(
        metadata={
            "name": "distance",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    temperature_excess: Local = dataclasses.field(
        metadata={
            "name": "temperature_excess",
            "dims": IJ,
            "units": "K",
            "dtype": Float,
        }
    )
    vapor_excess: Local = dataclasses.field(
        metadata={
            "name": "vapor_excess",
            "dims": IJ,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    timescale: Local = dataclasses.field(
        metadata={
            "name": "timescale",
            "dims": IJ,
            "units": "s",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class ModifiedEnvironmentLocals:
    """Modified (x-prefixed) environment and cloud-level profiles."""

    xhe: Local = dataclasses.field(
        metadata={
            "name": "xhe",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xhes: Local = dataclasses.field(
        metadata={
            "name": "xhes",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xqes: Local = dataclasses.field(
        metadata={
            "name": "xqes",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    xz: Local = dataclasses.field(
        metadata={
            "name": "xz",
            "dims": IJK,
            "units": "m",
            "dtype": Float,
        }
    )
    xt: Local = dataclasses.field(
        metadata={
            "name": "xt",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    xq: Local = dataclasses.field(
        metadata={
            "name": "xq",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    xqes_cup: Local = dataclasses.field(
        metadata={
            "name": "xqes_cup",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    xq_cup: Local = dataclasses.field(
        metadata={
            "name": "xq_cup",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    xhe_cup: Local = dataclasses.field(
        metadata={
            "name": "xhe_cup",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xhes_cup: Local = dataclasses.field(
        metadata={
            "name": "xhes_cup",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xz_cup: Local = dataclasses.field(
        metadata={
            "name": "xz_cup",
            "dims": IJK,
            "units": "m",
            "dtype": Float,
        }
    )
    xt_cup: Local = dataclasses.field(
        metadata={
            "name": "xt_cup",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    tn_x: Local = dataclasses.field(
        metadata={
            "name": "tn_x",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    qo_x: Local = dataclasses.field(
        metadata={
            "name": "qo_x",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    qeso_x: Local = dataclasses.field(
        metadata={
            "name": "qeso_x",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    heo_x: Local = dataclasses.field(
        metadata={
            "name": "heo_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    heso_x: Local = dataclasses.field(
        metadata={
            "name": "heso_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    zo_cup_x: Local = dataclasses.field(
        metadata={
            "name": "zo_cup_x",
            "dims": IJK,
            "units": "m",
            "dtype": Float,
        }
    )
    qeso_cup_x: Local = dataclasses.field(
        metadata={
            "name": "qeso_cup_x",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    qo_cup_x: Local = dataclasses.field(
        metadata={
            "name": "qo_cup_x",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    heo_cup_x: Local = dataclasses.field(
        metadata={
            "name": "heo_cup_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    heso_cup_x: Local = dataclasses.field(
        metadata={
            "name": "heso_cup_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    po_cup_x: Local = dataclasses.field(
        metadata={
            "name": "po_cup_x",
            "dims": IJK,
            "units": "hPa",
            "dtype": Float,
        }
    )
    gammao_cup_x: Local = dataclasses.field(
        metadata={
            "name": "gammao_cup_x",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    tn_cup_x: Local = dataclasses.field(
        metadata={
            "name": "tn_cup_x",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    u_cup_x: Local = dataclasses.field(
        metadata={
            "name": "u_cup_x",
            "dims": IJK,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    v_cup_x: Local = dataclasses.field(
        metadata={
            "name": "v_cup_x",
            "dims": IJK,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    xhe_x: Local = dataclasses.field(
        metadata={
            "name": "xhe_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xhes_x: Local = dataclasses.field(
        metadata={
            "name": "xhes_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xt_x: Local = dataclasses.field(
        metadata={
            "name": "xt_x",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    xq_x: Local = dataclasses.field(
        metadata={
            "name": "xq_x",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    xqes_x: Local = dataclasses.field(
        metadata={
            "name": "xqes_x",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    xqes_cup_x: Local = dataclasses.field(
        metadata={
            "name": "xqes_cup_x",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    xq_cup_x: Local = dataclasses.field(
        metadata={
            "name": "xq_cup_x",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    xhe_cup_x: Local = dataclasses.field(
        metadata={
            "name": "xhe_cup_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xhes_cup_x: Local = dataclasses.field(
        metadata={
            "name": "xhes_cup_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    gamma_cup_x: Local = dataclasses.field(
        metadata={
            "name": "gamma_cup_x",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    xt_cup_x: Local = dataclasses.field(
        metadata={
            "name": "xt_cup_x",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class PlumeLocals:
    """Updraft and downdraft profiles for one plume."""

    z_cloud_top_min: Local = dataclasses.field(
        metadata={
            "name": "z_cloud_top_min",
            "dims": IJ,
            "units": "m",
            "dtype": Float,
        }
    )
    z_cloud_top_max: Local = dataclasses.field(
        metadata={
            "name": "z_cloud_top_max",
            "dims": IJ,
            "units": "m",
            "dtype": Float,
        }
    )
    depth_min: Local = dataclasses.field(
        metadata={
            "name": "depth_min",
            "dims": IJ,
            "units": "m",
            "dtype": Float,
        }
    )
    zkbmax: Local = dataclasses.field(
        metadata={
            "name": "zkbmax",
            "dims": IJ,
            "units": "m",
            "dtype": Float,
        }
    )
    zcutdown: Local = dataclasses.field(
        metadata={
            "name": "zcutdown",
            "dims": IJ,
            "units": "m",
            "dtype": Float,
        }
    )
    z_detr: Local = dataclasses.field(
        metadata={
            "name": "z_detr",
            "dims": IJ,
            "units": "m",
            "dtype": Float,
        }
    )
    c0: Local = dataclasses.field(
        metadata={
            "name": "c0",
            "dims": IJ,
            "units": "m-1",
            "dtype": Float,
        }
    )
    zu: Local = dataclasses.field(
        metadata={
            "name": "zu",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    zuo: Local = dataclasses.field(
        metadata={"name": "zuo", "dims": IJK, "units": "1", "dtype": Float}
    )
    zd: Local = dataclasses.field(
        metadata={
            "name": "zd",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    xzu: Local = dataclasses.field(
        metadata={
            "name": "xzu",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    xzd: Local = dataclasses.field(
        metadata={
            "name": "xzd",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    hc: Local = dataclasses.field(
        metadata={
            "name": "hc",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    hco: Local = dataclasses.field(
        metadata={
            "name": "hco",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xhc: Local = dataclasses.field(
        metadata={
            "name": "xhc",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    hcdo: Local = dataclasses.field(
        metadata={
            "name": "hcdo",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    dby: Local = dataclasses.field(
        metadata={
            "name": "dby",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    dbyo: Local = dataclasses.field(
        metadata={
            "name": "dbyo",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    dbydo: Local = dataclasses.field(
        metadata={
            "name": "dbydo",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xdby: Local = dataclasses.field(
        metadata={
            "name": "xdby",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    hco_x: Local = dataclasses.field(
        metadata={
            "name": "hco_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    dbyo_x: Local = dataclasses.field(
        metadata={
            "name": "dbyo_x",
            "dims": IJK,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    qco: Local = dataclasses.field(
        metadata={
            "name": "qco",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    qcdo: Local = dataclasses.field(
        metadata={
            "name": "qcdo",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    qrcdo: Local = dataclasses.field(
        metadata={
            "name": "qrcdo",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    uc: Local = dataclasses.field(
        metadata={
            "name": "uc",
            "dims": IJK,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    vc: Local = dataclasses.field(
        metadata={
            "name": "vc",
            "dims": IJK,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    ucd: Local = dataclasses.field(
        metadata={
            "name": "ucd",
            "dims": IJK,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    vcd: Local = dataclasses.field(
        metadata={
            "name": "vcd",
            "dims": IJK,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    up_massentr: Local = dataclasses.field(
        metadata={
            "name": "up_massentr",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    up_massentro: Local = dataclasses.field(
        metadata={"name": "up_massentro", "dims": IJK, "units": "1", "dtype": Float}
    )
    up_massdetro: Local = dataclasses.field(
        metadata={"name": "up_massdetro", "dims": IJK, "units": "1", "dtype": Float}
    )
    up_massdetr: Local = dataclasses.field(
        metadata={
            "name": "up_massdetr",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dd_massentr: Local = dataclasses.field(
        metadata={
            "name": "dd_massentr",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dd_massdetr: Local = dataclasses.field(
        metadata={
            "name": "dd_massdetr",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    up_massentru: Local = dataclasses.field(
        metadata={
            "name": "up_massentru",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    up_massdetru: Local = dataclasses.field(
        metadata={
            "name": "up_massdetru",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dd_massentru: Local = dataclasses.field(
        metadata={
            "name": "dd_massentru",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dd_massdetru: Local = dataclasses.field(
        metadata={
            "name": "dd_massdetru",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    kb: Local = dataclasses.field(
        metadata={
            "name": "kb",
            "dims": IJ,
            "units": "1",
            "dtype": Int,
        }
    )
    kdet: Local = dataclasses.field(
        metadata={
            "name": "kdet",
            "dims": IJ,
            "units": "1",
            "dtype": Int,
        }
    )
    kzdown: Local = dataclasses.field(
        metadata={
            "name": "kzdown",
            "dims": IJ,
            "units": "1",
            "dtype": Int,
        }
    )
    start_level: Local = dataclasses.field(
        metadata={
            "name": "start_level",
            "dims": IJ,
            "units": "1",
            "dtype": Int,
        }
    )
    kbmax: Local = dataclasses.field(
        metadata={
            "name": "kbmax",
            "dims": IJ,
            "units": "1",
            "dtype": Int,
        }
    )
    ierr2: Local = dataclasses.field(
        metadata={
            "name": "ierr2",
            "dims": IJ,
            "units": "1",
            "dtype": Int,
        }
    )
    ierr3: Local = dataclasses.field(
        metadata={
            "name": "ierr3",
            "dims": IJ,
            "units": "1",
            "dtype": Int,
        }
    )
    ierr_2m_save: Local = dataclasses.field(
        metadata={
            "name": "ierr_2m_save",
            "dims": IJ,
            "units": "1",
            "dtype": Int,
        }
    )
    k_inv_layers: Local = dataclasses.field(
        metadata={
            "name": "k_inv_layers",
            "dims": IJK,
            "units": "1",
            "dtype": Int,
        }
    )


@dataclasses.dataclass
class ClosureLocals:
    """Column work functions, closure and cloud-base quantities."""

    edt: Local = dataclasses.field(
        metadata={
            "name": "edt",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    edtx: Local = dataclasses.field(
        metadata={
            "name": "edtx",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa0: Local = dataclasses.field(
        metadata={
            "name": "aa0",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa1: Local = dataclasses.field(
        metadata={
            "name": "aa1",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa2: Local = dataclasses.field(
        metadata={
            "name": "aa2",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa3: Local = dataclasses.field(
        metadata={
            "name": "aa3",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    xaa0: Local = dataclasses.field(
        metadata={
            "name": "xaa0",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    xaa0_x: Local = dataclasses.field(
        metadata={
            "name": "xaa0_x",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    hkb: Local = dataclasses.field(
        metadata={
            "name": "hkb",
            "dims": IJ,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    hkbo: Local = dataclasses.field(
        metadata={
            "name": "hkbo",
            "dims": IJ,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    xhkb: Local = dataclasses.field(
        metadata={
            "name": "xhkb",
            "dims": IJ,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    hkbo_x: Local = dataclasses.field(
        metadata={
            "name": "hkbo_x",
            "dims": IJ,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    qkb: Local = dataclasses.field(
        metadata={
            "name": "qkb",
            "dims": IJ,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    pwevo: Local = dataclasses.field(
        metadata={
            "name": "pwevo",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    bu: Local = dataclasses.field(
        metadata={
            "name": "bu",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    bud: Local = dataclasses.field(
        metadata={
            "name": "bud",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    cap_max: Local = dataclasses.field(
        metadata={
            "name": "cap_max",
            "dims": IJ,
            "units": "hPa",
            "dtype": Float,
        }
    )
    cap_max_increment: Local = dataclasses.field(
        metadata={
            "name": "cap_max_increment",
            "dims": IJ,
            "units": "hPa",
            "dtype": Float,
        }
    )
    psum: Local = dataclasses.field(
        metadata={
            "name": "psum",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    psumh: Local = dataclasses.field(
        metadata={
            "name": "psumh",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    sigd: Local = dataclasses.field(
        metadata={
            "name": "sigd",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    mconv: Local = dataclasses.field(
        metadata={
            "name": "mconv",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa0_bl: Local = dataclasses.field(
        metadata={
            "name": "aa0_bl",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa1_bl: Local = dataclasses.field(
        metadata={
            "name": "aa1_bl",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    tau_bl: Local = dataclasses.field(
        metadata={
            "name": "tau_bl",
            "dims": IJ,
            "units": "s",
            "dtype": Float,
        }
    )
    tau_ecmwf: Local = dataclasses.field(
        metadata={
            "name": "tau_ecmwf",
            "dims": IJ,
            "units": "s",
            "dtype": Float,
        }
    )
    wmean: Local = dataclasses.field(
        metadata={
            "name": "wmean",
            "dims": IJ,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    aa1_fa: Local = dataclasses.field(
        metadata={
            "name": "aa1_fa",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa1_tmp: Local = dataclasses.field(
        metadata={
            "name": "aa1_tmp",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    cin0: Local = dataclasses.field(
        metadata={
            "name": "cin0",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    cin1: Local = dataclasses.field(
        metadata={
            "name": "cin1",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    edtmax: Local = dataclasses.field(
        metadata={
            "name": "edtmax",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    edtmin: Local = dataclasses.field(
        metadata={
            "name": "edtmin",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa1_lift: Local = dataclasses.field(
        metadata={
            "name": "aa1_lift",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa_tmp: Local = dataclasses.field(
        metadata={
            "name": "aa_tmp",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa_ini: Local = dataclasses.field(
        metadata={
            "name": "aa_ini",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    aa_adv: Local = dataclasses.field(
        metadata={
            "name": "aa_adv",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    daa_adv_dt: Local = dataclasses.field(
        metadata={
            "name": "daa_adv_dt",
            "dims": IJ,
            "units": "s-1",
            "dtype": Float,
        }
    )
    xk_x: Local = dataclasses.field(
        metadata={
            "name": "xk_x",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    xf_dicycle: Local = dataclasses.field(
        metadata={
            "name": "xf_dicycle",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    mbdt: Local = dataclasses.field(
        metadata={
            "name": "mbdt",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    vvel1d: Local = dataclasses.field(
        metadata={
            "name": "vvel1d",
            "dims": IJ,
            "units": "m s-1",
            "dtype": Float,
        }
    )
    x_add_buoy: Local = dataclasses.field(
        metadata={
            "name": "x_add_buoy",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    lambau_dn: Local = dataclasses.field(
        metadata={
            "name": "lambau_dn",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    lambau_dp: Local = dataclasses.field(
        metadata={
            "name": "lambau_dp",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    q_wetbulb: Local = dataclasses.field(
        metadata={
            "name": "q_wetbulb",
            "dims": IJ,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    t_wetbulb: Local = dataclasses.field(
        metadata={
            "name": "t_wetbulb",
            "dims": IJ,
            "units": "K",
            "dtype": Float,
        }
    )
    p_cwv_ave: Local = dataclasses.field(
        metadata={
            "name": "p_cwv_ave",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    cape: Local = dataclasses.field(
        metadata={
            "name": "cape",
            "dims": IJ,
            "units": "J kg-1",
            "dtype": Float,
        }
    )
    depth_neg_buoy: Local = dataclasses.field(
        metadata={
            "name": "depth_neg_buoy",
            "dims": IJ,
            "units": "m",
            "dtype": Float,
        }
    )
    frh_bcon: Local = dataclasses.field(
        metadata={
            "name": "frh_bcon",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    check_sig: Local = dataclasses.field(
        metadata={
            "name": "check_sig",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    random: Local = dataclasses.field(
        metadata={
            "name": "random",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    edtc: Local = dataclasses.field(
        metadata={
            "name": "edtc",
            "dims": IJ,
            "units": "1",
            "dtype": Float,
        }
    )
    xf_ens: Local = dataclasses.field(
        metadata={
            "name": "xf_ens",
            "dims": [I_DIM, J_DIM, ENSEMBLE_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    pr_ens: Local = dataclasses.field(
        metadata={
            "name": "pr_ens",
            "dims": [I_DIM, J_DIM, ENSEMBLE_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    xff_mid: Local = dataclasses.field(
        metadata={
            "name": "xff_mid",
            "dims": [I_DIM, J_DIM, FORCING_ENSEMBLE_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    xff_shal: Local = dataclasses.field(
        metadata={
            "name": "xff_shal",
            "dims": [I_DIM, J_DIM, SHALLOW_ENSEMBLE_DIM],
            "units": "1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class TransportLocals:
    """Transport, precipitation and two-moment work profiles."""

    mentrd_rate: Local = dataclasses.field(
        metadata={
            "name": "mentrd_rate",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    hcot: Local = dataclasses.field(
        metadata={
            "name": "hcot",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    evap_bcb: Local = dataclasses.field(
        metadata={
            "name": "evap_bcb",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    clw_all: Local = dataclasses.field(
        metadata={
            "name": "clw_all",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    cupclw: Local = dataclasses.field(
        metadata={
            "name": "cupclw",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    pwo_eff: Local = dataclasses.field(
        metadata={
            "name": "pwo_eff",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    cd: Local = dataclasses.field(
        metadata={
            "name": "cd",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    cdd: Local = dataclasses.field(
        metadata={
            "name": "cdd",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellah: Local = dataclasses.field(
        metadata={
            "name": "dellah",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellaq: Local = dataclasses.field(
        metadata={
            "name": "dellaq",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellat: Local = dataclasses.field(
        metadata={
            "name": "dellat",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellaqc: Local = dataclasses.field(
        metadata={
            "name": "dellaqc",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dsubq: Local = dataclasses.field(
        metadata={
            "name": "dsubq",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dsubh: Local = dataclasses.field(
        metadata={
            "name": "dsubh",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellabuoy: Local = dataclasses.field(
        metadata={
            "name": "dellabuoy",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellu: Local = dataclasses.field(
        metadata={
            "name": "dellu",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellv: Local = dataclasses.field(
        metadata={
            "name": "dellv",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    subten_h: Local = dataclasses.field(
        metadata={
            "name": "subten_h",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    subten_q: Local = dataclasses.field(
        metadata={
            "name": "subten_q",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    subten_t: Local = dataclasses.field(
        metadata={
            "name": "subten_t",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dtempdz: Local = dataclasses.field(
        metadata={
            "name": "dtempdz",
            "dims": IJK,
            "units": "K m-1",
            "dtype": Float,
        }
    )
    tempco: Local = dataclasses.field(
        metadata={
            "name": "tempco",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    tempcdo: Local = dataclasses.field(
        metadata={
            "name": "tempcdo",
            "dims": IJK,
            "units": "K",
            "dtype": Float,
        }
    )
    p_liq_ice: Local = dataclasses.field(
        metadata={
            "name": "p_liq_ice",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    p_liq_eff: Local = dataclasses.field(
        metadata={
            "name": "p_liq_eff",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    pice_cloud_eff: Local = dataclasses.field(
        metadata={
            "name": "pice_cloud_eff",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    melting_layer: Local = dataclasses.field(
        metadata={
            "name": "melting_layer",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    melting: Local = dataclasses.field(
        metadata={
            "name": "melting",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    c1d: Local = dataclasses.field(
        metadata={
            "name": "c1d",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    prec_flx: Local = dataclasses.field(
        metadata={
            "name": "prec_flx",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    evap_flx: Local = dataclasses.field(
        metadata={
            "name": "evap_flx",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    qrr: Local = dataclasses.field(
        metadata={
            "name": "qrr",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    massflx: Local = dataclasses.field(
        metadata={
            "name": "massflx",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    zenv: Local = dataclasses.field(
        metadata={
            "name": "zenv",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    rho_hydr: Local = dataclasses.field(
        metadata={
            "name": "rho_hydr",
            "dims": IJK,
            "units": "kg m-3",
            "dtype": Float,
        }
    )
    alpha_h: Local = dataclasses.field(
        metadata={
            "name": "alpha_h",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    alpha_q: Local = dataclasses.field(
        metadata={
            "name": "alpha_q",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dtdt: Local = dataclasses.field(
        metadata={
            "name": "dtdt",
            "dims": IJK,
            "units": "K s-1",
            "dtype": Float,
        }
    )
    dqdt: Local = dataclasses.field(
        metadata={
            "name": "dqdt",
            "dims": IJK,
            "units": "kg kg-1 s-1",
            "dtype": Float,
        }
    )
    dellampqi: Local = dataclasses.field(
        metadata={
            "name": "dellampqi",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellampql: Local = dataclasses.field(
        metadata={
            "name": "dellampql",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellampcf: Local = dataclasses.field(
        metadata={
            "name": "dellampcf",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    pice_2m: Local = dataclasses.field(
        metadata={
            "name": "pice_2m",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    qliq_up_2m: Local = dataclasses.field(
        metadata={
            "name": "qliq_up_2m",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    qice_up_2m: Local = dataclasses.field(
        metadata={
            "name": "qice_up_2m",
            "dims": IJK,
            "units": "kg kg-1",
            "dtype": Float,
        }
    )
    nliq_up_2m: Local = dataclasses.field(
        metadata={
            "name": "nliq_up_2m",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    nice_up_2m: Local = dataclasses.field(
        metadata={
            "name": "nice_up_2m",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellanliq_2m: Local = dataclasses.field(
        metadata={
            "name": "dellanliq_2m",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellaqliq_2m: Local = dataclasses.field(
        metadata={
            "name": "dellaqliq_2m",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellanice_2m: Local = dataclasses.field(
        metadata={
            "name": "dellanice_2m",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dellaqice_2m: Local = dataclasses.field(
        metadata={
            "name": "dellaqice_2m",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    nact_up_m3_2m: Local = dataclasses.field(
        metadata={
            "name": "nact_up_m3_2m",
            "dims": IJK,
            "units": "m-3",
            "dtype": Float,
        }
    )
    dummy1: Local = dataclasses.field(
        metadata={
            "name": "dummy1",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dummy2: Local = dataclasses.field(
        metadata={
            "name": "dummy2",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    aa: Local = dataclasses.field(
        metadata={
            "name": "aa",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    bb: Local = dataclasses.field(
        metadata={
            "name": "bb",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    cc: Local = dataclasses.field(
        metadata={
            "name": "cc",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    ddu: Local = dataclasses.field(
        metadata={
            "name": "ddu",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    ddv: Local = dataclasses.field(
        metadata={
            "name": "ddv",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    ddh: Local = dataclasses.field(
        metadata={
            "name": "ddh",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    ddq: Local = dataclasses.field(
        metadata={
            "name": "ddq",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    fp: Local = dataclasses.field(
        metadata={
            "name": "fp",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    fm: Local = dataclasses.field(
        metadata={
            "name": "fm",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    dd: Local = dataclasses.field(
        metadata={
            "name": "dd",
            "dims": IJK,
            "units": "1",
            "dtype": Float,
        }
    )
    tend2d: Local = dataclasses.field(
        metadata={
            "name": "tend2d",
            "dims": [I_DIM, J_DIM, K_DIM, TENDENCY_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    tend1d: Local = dataclasses.field(
        metadata={
            "name": "tend1d",
            "dims": [I_DIM, J_DIM, TENDENCY_DIM],
            "units": "1",
            "dtype": Float,
        }
    )


@dataclasses.dataclass
class CumulusParameterizationCoreLocals(LocalState):
    """Scratch owned by the core; fields are not host-state quantities."""

    environment: EnvironmentLocals
    forcing: PlumeForcingLocals
    modified_environment: ModifiedEnvironmentLocals
    plume: PlumeLocals
    closure: ClosureLocals
    transport: TransportLocals


@dataclasses.dataclass
class CumulusParameterizationCoreTracerLocals(LocalState):
    """Chemistry work arrays for a single plume."""

    cloud_levels: Local = dataclasses.field(
        metadata={
            "name": "cloud_levels",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    updraft: Local = dataclasses.field(
        metadata={
            "name": "updraft",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    downdraft: Local = dataclasses.field(
        metadata={
            "name": "downdraft",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    precipitation_updraft: Local = dataclasses.field(
        metadata={
            "name": "precipitation_updraft",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    precipitation_downdraft: Local = dataclasses.field(
        metadata={
            "name": "precipitation_downdraft",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    total_precipitation_updraft: Local = dataclasses.field(
        metadata={
            "name": "total_precipitation_updraft",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    total_precipitation_downdraft: Local = dataclasses.field(
        metadata={
            "name": "total_precipitation_downdraft",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    flux_input: Local = dataclasses.field(
        metadata={
            "name": "flux_input",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    subsidence_tendency: Local = dataclasses.field(
        metadata={
            "name": "subsidence_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    downdraft_tendency: Local = dataclasses.field(
        metadata={
            "name": "downdraft_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    updated_downdraft_tendency: Local = dataclasses.field(
        metadata={
            "name": "updated_downdraft_tendency",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    environment_difference: Local = dataclasses.field(
        metadata={
            "name": "environment_difference",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    flux_positive: Local = dataclasses.field(
        metadata={
            "name": "flux_positive",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    flux_negative: Local = dataclasses.field(
        metadata={
            "name": "flux_negative",
            "dims": [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    minimum_tendency: Local = dataclasses.field(
        metadata={
            "name": "minimum_tendency",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    dummy: Local = dataclasses.field(
        metadata={
            "name": "dummy",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    delta_updraft: Local = dataclasses.field(
        metadata={
            "name": "delta_updraft",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    delta_downdraft: Local = dataclasses.field(
        metadata={
            "name": "delta_downdraft",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    environment_subsidence: Local = dataclasses.field(
        metadata={
            "name": "environment_subsidence",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    output: Local = dataclasses.field(
        metadata={
            "name": "output",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    evaporation: Local = dataclasses.field(
        metadata={
            "name": "evaporation",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    wet_deposition: Local = dataclasses.field(
        metadata={
            "name": "wet_deposition",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    scratch: Local = dataclasses.field(
        metadata={
            "name": "scratch",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    scratch2: Local = dataclasses.field(
        metadata={
            "name": "scratch2",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
    residual: Local = dataclasses.field(
        metadata={
            "name": "residual",
            "dims": [I_DIM, J_DIM, CONVECTION_TRACER_DIM],
            "units": "1",
            "dtype": Float,
        }
    )
