import dataclasses

from ndsl import Local, LocalState
from ndsl.constants import I_DIM, J_DIM, K_DIM
from ndsl.dsl.typing import Int

from pyMoist.convection.gf.cumulus_parameterization.locals import _field
from pyMoist.convection_tracers import CONVECTION_TRACER_DIM

IJ = [I_DIM, J_DIM]
IJK = [I_DIM, J_DIM, K_DIM]
ENSEMBLE_DIM = "gf_closure_ensemble"
FORCING_ENSEMBLE_DIM = "gf_forcing_ensemble"
SHALLOW_ENSEMBLE_DIM = "gf_shallow_closure_ensemble"
TENDENCY_DIM = "gf_tendency_component"


@dataclasses.dataclass
class EnvironmentLocals:
    """CUP_gf environment, including cloud-level and forced profiles."""

    he: Local = _field("he", IJK, "J kg-1")
    hes: Local = _field("hes", IJK, "J kg-1")
    qes: Local = _field("qes", IJK, "kg kg-1")
    z: Local = _field("z", IJK, "m")
    heo: Local = _field("heo", IJK, "J kg-1")
    heso: Local = _field("heso", IJK, "J kg-1")
    qeso: Local = _field("qeso", IJK, "kg kg-1")
    zo: Local = _field("zo", IJK, "m")
    qes_cup: Local = _field("qes_cup", IJK, "kg kg-1")
    q_cup: Local = _field("q_cup", IJK, "kg kg-1")
    he_cup: Local = _field("he_cup", IJK, "J kg-1")
    hes_cup: Local = _field("hes_cup", IJK, "J kg-1")
    z_cup: Local = _field("z_cup", IJK, "m")
    p_cup: Local = _field("p_cup", IJK, "hPa")
    gamma_cup: Local = _field("gamma_cup", IJK, "1")
    t_cup: Local = _field("t_cup", IJK, "K")
    qeso_cup: Local = _field("qeso_cup", IJK, "kg kg-1")
    qo_cup: Local = _field("qo_cup", IJK, "kg kg-1")
    heo_cup: Local = _field("heo_cup", IJK, "J kg-1")
    heso_cup: Local = _field("heso_cup", IJK, "J kg-1")
    zo_cup: Local = _field("zo_cup", IJK, "m")
    gammao_cup: Local = _field("gammao_cup", IJK, "1")
    tn_cup: Local = _field("tn_cup", IJK, "K")
    u_cup: Local = _field("u_cup", IJK, "m s-1")
    v_cup: Local = _field("v_cup", IJK, "m s-1")


@dataclasses.dataclass
class PlumeForcingLocals:
    """Driver-loop thermodynamic forcing and plume-specific surface excess."""

    temperature: Local = _field("temperature", IJK, "K")
    vapor: Local = _field("vapor", IJK, "kg kg-1")
    boundary_layer_temperature: Local = _field("boundary_layer_temperature", IJK, "K")
    boundary_layer_vapor: Local = _field("boundary_layer_vapor", IJK, "kg kg-1")
    moist_static_energy_tendency: Local = _field("moist_static_energy_tendency", IJK, "J kg-1 s-1")
    minimum_tendency: Local = _field("minimum_tendency", IJK, "1")
    distance: Local = _field("distance", IJK, "1")
    temperature_excess: Local = _field("temperature_excess", IJ, "K")
    vapor_excess: Local = _field("vapor_excess", IJ, "kg kg-1")
    timescale: Local = _field("timescale", IJ, "s")


@dataclasses.dataclass
class ModifiedEnvironmentLocals:
    """CUP_gf modified (x-prefixed) environment and cloud-level profiles."""

    xhe: Local = _field("xhe", IJK, "J kg-1")
    xhes: Local = _field("xhes", IJK, "J kg-1")
    xqes: Local = _field("xqes", IJK, "kg kg-1")
    xz: Local = _field("xz", IJK, "m")
    xt: Local = _field("xt", IJK, "K")
    xq: Local = _field("xq", IJK, "kg kg-1")
    xqes_cup: Local = _field("xqes_cup", IJK, "kg kg-1")
    xq_cup: Local = _field("xq_cup", IJK, "kg kg-1")
    xhe_cup: Local = _field("xhe_cup", IJK, "J kg-1")
    xhes_cup: Local = _field("xhes_cup", IJK, "J kg-1")
    xz_cup: Local = _field("xz_cup", IJK, "m")
    xt_cup: Local = _field("xt_cup", IJK, "K")
    tn_x: Local = _field("tn_x", IJK, "K")
    qo_x: Local = _field("qo_x", IJK, "kg kg-1")
    qeso_x: Local = _field("qeso_x", IJK, "kg kg-1")
    heo_x: Local = _field("heo_x", IJK, "J kg-1")
    heso_x: Local = _field("heso_x", IJK, "J kg-1")
    zo_cup_x: Local = _field("zo_cup_x", IJK, "m")
    qeso_cup_x: Local = _field("qeso_cup_x", IJK, "kg kg-1")
    qo_cup_x: Local = _field("qo_cup_x", IJK, "kg kg-1")
    heo_cup_x: Local = _field("heo_cup_x", IJK, "J kg-1")
    heso_cup_x: Local = _field("heso_cup_x", IJK, "J kg-1")
    po_cup_x: Local = _field("po_cup_x", IJK, "hPa")
    gammao_cup_x: Local = _field("gammao_cup_x", IJK, "1")
    tn_cup_x: Local = _field("tn_cup_x", IJK, "K")
    u_cup_x: Local = _field("u_cup_x", IJK, "m s-1")
    v_cup_x: Local = _field("v_cup_x", IJK, "m s-1")
    xhe_x: Local = _field("xhe_x", IJK, "J kg-1")
    xhes_x: Local = _field("xhes_x", IJK, "J kg-1")
    xt_x: Local = _field("xt_x", IJK, "K")
    xq_x: Local = _field("xq_x", IJK, "kg kg-1")
    xqes_x: Local = _field("xqes_x", IJK, "kg kg-1")
    xqes_cup_x: Local = _field("xqes_cup_x", IJK, "kg kg-1")
    xq_cup_x: Local = _field("xq_cup_x", IJK, "kg kg-1")
    xhe_cup_x: Local = _field("xhe_cup_x", IJK, "J kg-1")
    xhes_cup_x: Local = _field("xhes_cup_x", IJK, "J kg-1")
    gamma_cup_x: Local = _field("gamma_cup_x", IJK, "1")
    xt_cup_x: Local = _field("xt_cup_x", IJK, "K")


@dataclasses.dataclass
class PlumeLocals:
    """Updraft and downdraft profiles for one plume."""

    z_cloud_top_min: Local = _field("z_cloud_top_min", IJ, "m")
    z_cloud_top_max: Local = _field("z_cloud_top_max", IJ, "m")
    depth_min: Local = _field("depth_min", IJ, "m")
    zkbmax: Local = _field("zkbmax", IJ, "m")
    zcutdown: Local = _field("zcutdown", IJ, "m")
    z_detr: Local = _field("z_detr", IJ, "m")
    c0: Local = _field("c0", IJ, "m-1")
    zu: Local = _field("zu", IJK, "1")
    zd: Local = _field("zd", IJK, "1")
    xzu: Local = _field("xzu", IJK, "1")
    xzd: Local = _field("xzd", IJK, "1")
    hc: Local = _field("hc", IJK, "J kg-1")
    hco: Local = _field("hco", IJK, "J kg-1")
    xhc: Local = _field("xhc", IJK, "J kg-1")
    hcdo: Local = _field("hcdo", IJK, "J kg-1")
    dby: Local = _field("dby", IJK, "J kg-1")
    dbyo: Local = _field("dbyo", IJK, "J kg-1")
    dbydo: Local = _field("dbydo", IJK, "J kg-1")
    xdby: Local = _field("xdby", IJK, "J kg-1")
    hco_x: Local = _field("hco_x", IJK, "J kg-1")
    dbyo_x: Local = _field("dbyo_x", IJK, "J kg-1")
    qco: Local = _field("qco", IJK, "kg kg-1")
    qcdo: Local = _field("qcdo", IJK, "kg kg-1")
    qrcdo: Local = _field("qrcdo", IJK, "kg kg-1")
    uc: Local = _field("uc", IJK, "m s-1")
    vc: Local = _field("vc", IJK, "m s-1")
    ucd: Local = _field("ucd", IJK, "m s-1")
    vcd: Local = _field("vcd", IJK, "m s-1")
    up_massentr: Local = _field("up_massentr", IJK, "1")
    up_massdetr: Local = _field("up_massdetr", IJK, "1")
    dd_massentr: Local = _field("dd_massentr", IJK, "1")
    dd_massdetr: Local = _field("dd_massdetr", IJK, "1")
    up_massentru: Local = _field("up_massentru", IJK, "1")
    up_massdetru: Local = _field("up_massdetru", IJK, "1")
    dd_massentru: Local = _field("dd_massentru", IJK, "1")
    dd_massdetru: Local = _field("dd_massdetru", IJK, "1")
    kb: Local = _field("kb", IJ, "1", Int)
    kdet: Local = _field("kdet", IJ, "1", Int)
    kzdown: Local = _field("kzdown", IJ, "1", Int)
    start_level: Local = _field("start_level", IJ, "1", Int)
    kbmax: Local = _field("kbmax", IJ, "1", Int)
    ierr2: Local = _field("ierr2", IJ, "1", Int)
    ierr3: Local = _field("ierr3", IJ, "1", Int)
    ierr_2m_save: Local = _field("ierr_2m_save", IJ, "1", Int)
    k_inv_layers: Local = _field("k_inv_layers", IJK, "1", Int)


@dataclasses.dataclass
class ClosureLocals:
    """Column work functions, closure and cloud-base quantities."""

    edt: Local = _field("edt", IJ, "1")
    edtx: Local = _field("edtx", IJ, "1")
    aa0: Local = _field("aa0", IJ, "1")
    aa1: Local = _field("aa1", IJ, "1")
    aa2: Local = _field("aa2", IJ, "1")
    aa3: Local = _field("aa3", IJ, "1")
    xaa0: Local = _field("xaa0", IJ, "1")
    xaa0_x: Local = _field("xaa0_x", IJ, "1")
    hkb: Local = _field("hkb", IJ, "J kg-1")
    hkbo: Local = _field("hkbo", IJ, "J kg-1")
    xhkb: Local = _field("xhkb", IJ, "J kg-1")
    hkbo_x: Local = _field("hkbo_x", IJ, "J kg-1")
    qkb: Local = _field("qkb", IJ, "kg kg-1")
    pwevo: Local = _field("pwevo", IJ, "1")
    bu: Local = _field("bu", IJ, "1")
    bud: Local = _field("bud", IJ, "1")
    cap_max: Local = _field("cap_max", IJ, "hPa")
    cap_max_increment: Local = _field("cap_max_increment", IJ, "hPa")
    psum: Local = _field("psum", IJ, "1")
    psumh: Local = _field("psumh", IJ, "1")
    sigd: Local = _field("sigd", IJ, "1")
    mconv: Local = _field("mconv", IJ, "1")
    aa0_bl: Local = _field("aa0_bl", IJ, "1")
    aa1_bl: Local = _field("aa1_bl", IJ, "1")
    tau_bl: Local = _field("tau_bl", IJ, "s")
    tau_ecmwf: Local = _field("tau_ecmwf", IJ, "s")
    wmean: Local = _field("wmean", IJ, "m s-1")
    aa1_fa: Local = _field("aa1_fa", IJ, "1")
    aa1_tmp: Local = _field("aa1_tmp", IJ, "1")
    cin0: Local = _field("cin0", IJ, "1")
    cin1: Local = _field("cin1", IJ, "1")
    edtmax: Local = _field("edtmax", IJ, "1")
    edtmin: Local = _field("edtmin", IJ, "1")
    aa1_lift: Local = _field("aa1_lift", IJ, "1")
    aa_tmp: Local = _field("aa_tmp", IJ, "1")
    aa_ini: Local = _field("aa_ini", IJ, "1")
    aa_adv: Local = _field("aa_adv", IJ, "1")
    daa_adv_dt: Local = _field("daa_adv_dt", IJ, "s-1")
    xk_x: Local = _field("xk_x", IJ, "1")
    xf_dicycle: Local = _field("xf_dicycle", IJ, "1")
    mbdt: Local = _field("mbdt", IJ, "1")
    vvel1d: Local = _field("vvel1d", IJ, "m s-1")
    x_add_buoy: Local = _field("x_add_buoy", IJ, "1")
    lambau_dn: Local = _field("lambau_dn", IJ, "1")
    lambau_dp: Local = _field("lambau_dp", IJ, "1")
    q_wetbulb: Local = _field("q_wetbulb", IJ, "kg kg-1")
    t_wetbulb: Local = _field("t_wetbulb", IJ, "K")
    p_cwv_ave: Local = _field("p_cwv_ave", IJ, "1")
    cape: Local = _field("cape", IJ, "J kg-1")
    depth_neg_buoy: Local = _field("depth_neg_buoy", IJ, "m")
    frh_bcon: Local = _field("frh_bcon", IJ, "1")
    check_sig: Local = _field("check_sig", IJ, "1")
    random: Local = _field("random", IJ, "1")
    edtc: Local = _field("edtc", IJ, "1")
    xf_ens: Local = _field("xf_ens", [I_DIM, J_DIM, ENSEMBLE_DIM], "1")
    pr_ens: Local = _field("pr_ens", [I_DIM, J_DIM, ENSEMBLE_DIM], "1")
    xff_mid: Local = _field("xff_mid", [I_DIM, J_DIM, FORCING_ENSEMBLE_DIM], "1")
    xff_shal: Local = _field("xff_shal", [I_DIM, J_DIM, SHALLOW_ENSEMBLE_DIM], "1")


@dataclasses.dataclass
class TransportLocals:
    """CUP_gf transport, precipitation and two-moment work profiles."""

    mentrd_rate: Local = _field("mentrd_rate", IJK, "1")
    hcot: Local = _field("hcot", IJK, "1")
    evap_bcb: Local = _field("evap_bcb", IJK, "1")
    clw_all: Local = _field("clw_all", IJK, "kg kg-1")
    cupclw: Local = _field("cupclw", IJK, "kg kg-1")
    pwo_eff: Local = _field("pwo_eff", IJK, "1")
    cd: Local = _field("cd", IJK, "1")
    cdd: Local = _field("cdd", IJK, "1")
    dellah: Local = _field("dellah", IJK, "1")
    dellaq: Local = _field("dellaq", IJK, "1")
    dellat: Local = _field("dellat", IJK, "1")
    dellaqc: Local = _field("dellaqc", IJK, "1")
    dsubq: Local = _field("dsubq", IJK, "1")
    dsubh: Local = _field("dsubh", IJK, "1")
    dellabuoy: Local = _field("dellabuoy", IJK, "1")
    dellu: Local = _field("dellu", IJK, "1")
    dellv: Local = _field("dellv", IJK, "1")
    subten_h: Local = _field("subten_h", IJK, "1")
    subten_q: Local = _field("subten_q", IJK, "1")
    subten_t: Local = _field("subten_t", IJK, "1")
    dtempdz: Local = _field("dtempdz", IJK, "K m-1")
    tempco: Local = _field("tempco", IJK, "K")
    tempcdo: Local = _field("tempcdo", IJK, "K")
    p_liq_ice: Local = _field("p_liq_ice", IJK, "1")
    p_liq_eff: Local = _field("p_liq_eff", IJK, "1")
    pice_cloud_eff: Local = _field("pice_cloud_eff", IJK, "1")
    melting_layer: Local = _field("melting_layer", IJK, "1")
    melting: Local = _field("melting", IJK, "1")
    c1d: Local = _field("c1d", IJK, "1")
    prec_flx: Local = _field("prec_flx", IJK, "1")
    evap_flx: Local = _field("evap_flx", IJK, "1")
    qrr: Local = _field("qrr", IJK, "kg kg-1")
    massflx: Local = _field("massflx", IJK, "1")
    zenv: Local = _field("zenv", IJK, "1")
    rho_hydr: Local = _field("rho_hydr", IJK, "kg m-3")
    alpha_h: Local = _field("alpha_h", IJK, "1")
    alpha_q: Local = _field("alpha_q", IJK, "1")
    dtdt: Local = _field("dtdt", IJK, "K s-1")
    dqdt: Local = _field("dqdt", IJK, "kg kg-1 s-1")
    dellampqi: Local = _field("dellampqi", IJK, "1")
    dellampql: Local = _field("dellampql", IJK, "1")
    dellampcf: Local = _field("dellampcf", IJK, "1")
    pice_2m: Local = _field("pice_2m", IJK, "1")
    qliq_up_2m: Local = _field("qliq_up_2m", IJK, "kg kg-1")
    qice_up_2m: Local = _field("qice_up_2m", IJK, "kg kg-1")
    nliq_up_2m: Local = _field("nliq_up_2m", IJK, "1")
    nice_up_2m: Local = _field("nice_up_2m", IJK, "1")
    dellanliq_2m: Local = _field("dellanliq_2m", IJK, "1")
    dellaqliq_2m: Local = _field("dellaqliq_2m", IJK, "1")
    dellanice_2m: Local = _field("dellanice_2m", IJK, "1")
    dellaqice_2m: Local = _field("dellaqice_2m", IJK, "1")
    nact_up_m3_2m: Local = _field("nact_up_m3_2m", IJK, "m-3")
    dummy1: Local = _field("dummy1", IJK, "1")
    dummy2: Local = _field("dummy2", IJK, "1")
    aa: Local = _field("aa", IJK, "1")
    bb: Local = _field("bb", IJK, "1")
    cc: Local = _field("cc", IJK, "1")
    ddu: Local = _field("ddu", IJK, "1")
    ddv: Local = _field("ddv", IJK, "1")
    ddh: Local = _field("ddh", IJK, "1")
    ddq: Local = _field("ddq", IJK, "1")
    fp: Local = _field("fp", IJK, "1")
    fm: Local = _field("fm", IJK, "1")
    dd: Local = _field("dd", IJK, "1")
    tend2d: Local = _field("tend2d", [I_DIM, J_DIM, K_DIM, TENDENCY_DIM], "1")
    tend1d: Local = _field("tend1d", [I_DIM, J_DIM, TENDENCY_DIM], "1")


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
    """CUP_gf chemistry work arrays for a single plume."""

    cloud_levels: Local = _field("cloud_levels", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    updraft: Local = _field("updraft", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    downdraft: Local = _field("downdraft", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    precipitation_updraft: Local = _field("precipitation_updraft", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    precipitation_downdraft: Local = _field("precipitation_downdraft", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    total_precipitation_updraft: Local = _field("total_precipitation_updraft", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    total_precipitation_downdraft: Local = _field("total_precipitation_downdraft", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    flux_input: Local = _field("flux_input", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    subsidence_tendency: Local = _field("subsidence_tendency", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    downdraft_tendency: Local = _field("downdraft_tendency", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    updated_downdraft_tendency: Local = _field("updated_downdraft_tendency", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    environment_difference: Local = _field("environment_difference", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    flux_positive: Local = _field("flux_positive", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    flux_negative: Local = _field("flux_negative", [I_DIM, J_DIM, K_DIM, CONVECTION_TRACER_DIM], "1")
    minimum_tendency: Local = _field("minimum_tendency", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    dummy: Local = _field("dummy", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    delta_updraft: Local = _field("delta_updraft", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    delta_downdraft: Local = _field("delta_downdraft", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    environment_subsidence: Local = _field("environment_subsidence", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    output: Local = _field("output", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    evaporation: Local = _field("evaporation", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    wet_deposition: Local = _field("wet_deposition", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    scratch: Local = _field("scratch", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    scratch2: Local = _field("scratch2", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
    residual: Local = _field("residual", [I_DIM, J_DIM, CONVECTION_TRACER_DIM], "1")
