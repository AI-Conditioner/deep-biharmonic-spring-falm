"""Path 2 Verification Suite: Nonlinear Semilinear Cubic Biharmonic PDE & Zero-Teacher Cold Start.

Pure functional JAX (float64) + Optax suite implementing:
  1. Semilinear cubic biharmonic PDE on the unit disk (nonlinear_disk):
       Delta^2 u + alpha_nl * u^3 = f,   alpha_nl = 40.0,
       u*(x, y) = (1 - r^2)(3 - r^2) / 4, Navier BCs u = Delta u = 0 on dB_1,
       variational energy E(u) = int (0.5 (Delta u)^2 + (alpha_nl/4) u^4 - f u) dx + beta1 int (u - g_k)^2 ds.
     Evaluates Subspace SPRING-QMC, Neural Functional Variational ALM (F-ALM), L-BFGS, Muon, Adam, and ConFIG
     from pure random Xavier cold start (prestep=0). (Single-shot linear SVD Frozen-ALM does not apply to u^4.)
  2. Zero-teacher cold-start ablation (prestep=0, Xavier random init, ZERO rough teacher)
     on Disk Navier (beta=1e4) and 3-Term Clamped Disk (beta1=1e4, beta2=1e3).

Strictly zero NumPy/SciPy/PyTorch dependencies and strictly disjoint 40,000-pt i.i.d. test set.
"""

import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
import optax

REPO_DIR = os.environ.get("DEEPRITZ_REPO_DIR", os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.environ.get("DEEPRITZ_EXP_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"))
for p in (REPO_DIR, EXP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import generateData
from jax_functional import pure_jax_lbfgs
from pde_core import _init_linear, exact, load_params, rough, save_params
from run import GpuMemoryMonitor
from trainers import _get_at, _set_at
from spring_suite import (
    _build_spring_regimes,
    _make_safe_varpro,
    sample_rqmc_disk,
    sample_rqmc_surface,
)
from spring_v3_suite import _solve_nystrom_woodbury, get_act_ext
from clamped_pde3_suite import cl_disk_exact, cl_disk_normals, cl_disk_rhs, cl_disk_rough
from sota_suite import _newton_schulz_5
from sota_v4_suite import _make_svd_varpro_solver, init_v4_params


# ---------------------------------------------------------------------------
# Nonlinear Semilinear Cubic Biharmonic Exact Solution & RHS (alpha_nl = 40.0)
# ---------------------------------------------------------------------------

def nl_disk_exact(pts: jnp.ndarray) -> jnp.ndarray:
    """u*(r) = (1 - r^2)(3 - r^2) / 4 = 16 * u*_disk(r)."""
    r2 = jnp.sum(jnp.square(pts), axis=1, keepdims=True)
    return 0.25 * (1.0 - r2) * (3.0 - r2)


def nl_disk_rhs(pts: jnp.ndarray, alpha_nl: float = 40.0) -> jnp.ndarray:
    """f = Delta^2 u* + alpha_nl * (u*)^3 = 16 + alpha_nl * (u*)^3."""
    u = nl_disk_exact(pts)[:, 0]
    return 16.0 + float(alpha_nl) * (u ** 3)


def make_path2_ops(
    problem: str,
    act_fn,
    beta1: float = 1e4,
    beta2: float = 1e3,
    alpha_nl: float = 40.0,
    dual_snaps=None,
):
    """Build pure-JAX differential operators for nonlinear_disk, disk_navier, and clamped_disk."""
    area = math.pi
    perim = 2.0 * math.pi
    normal_fn = cl_disk_normals
    samp_int_iid = lambda k, n: generateData.sampleFromDisk(k, 1.0, n)
    samp_bd_iid = lambda k, n: generateData.sampleFromSurface(k, 1.0, n)
    samp_int_rq = lambda k, n: sample_rqmc_disk(k, 1.0, n)
    samp_bd_rq = lambda k, n: sample_rqmc_surface(k, 1.0, n)

    if problem == "nonlinear_disk":
        form = "navier"
        nl_coef = float(alpha_nl)
        exact_fn = nl_disk_exact
        rhs_fn = lambda pts: nl_disk_rhs(pts, alpha_nl=nl_coef)
        rough_fn = lambda pts: 0.75 * (1.0 - jnp.sum(jnp.square(pts), axis=1, keepdims=True))
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
    elif problem == "disk_navier":
        form = "navier"
        nl_coef = 0.0
        exact_fn = lambda pts: exact(1.0, pts)
        rhs_fn = lambda pts: jnp.ones((pts.shape[0],), dtype=jnp.float64)
        rough_fn = lambda pts: rough(1.0, pts)
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
    elif problem == "clamped_disk":
        form = "clamped"
        nl_coef = 0.0
        exact_fn, rhs_fn, rough_fn = cl_disk_exact, cl_disk_rhs, cl_disk_rough
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
    else:
        raise ValueError(f"Unsupported path2 problem: {problem}")

    def base_hidden(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        y = act_fn(jnp.asarray(x_pt, dtype=jnp.float64) @ net_params["linearIn"]["w"] + net_params["linearIn"]["b"])
        for lay in net_params["hidden"]:
            y = act_fn(y @ lay["w"] + lay["b"])
        return y

    def layer_specs(net_params: dict):
        specs = [("linearIn", ("linearIn",))]
        for j in range(len(net_params["hidden"])):
            specs.append((f"h{j}", ("hidden", j)))
        specs.append(("linearOut", ("linearOut",)))
        return specs

    def forward_scalar(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        y = base_hidden(net_params, x_pt)
        return (y @ net_params["linearOut"]["w"] + net_params["linearOut"]["b"])[0]

    def forward_batch(net_params: dict, data: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, data)[:, None]

    def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray):
        u_fn = lambda pt: forward_scalar(net_params, pt)
        return u_fn(x_pt), jnp.trace(jax.hessian(u_fn)(x_pt))

    def point_normal_deriv(net_params: dict, x_pt: jnp.ndarray, n_pt: jnp.ndarray) -> jnp.ndarray:
        return jnp.dot(jax.grad(lambda pt: forward_scalar(net_params, pt))(x_pt), n_pt)

    dual_list = tuple(dual_snaps) if dual_snaps else ()

    def eff_bdry_target_fn(pts: jnp.ndarray) -> jnp.ndarray:
        g_raw = bdry_target_fn(pts)
        if not dual_list or float(beta1) <= 0.0:
            return g_raw
        lam_u = jnp.zeros_like(g_raw)
        for w_u_j, _, snap_p in dual_list:
            if float(w_u_j) != 0.0:
                u_j = jax.lax.stop_gradient(jax.vmap(forward_scalar, in_axes=(None, 0))(snap_p, pts))
                lam_u = lam_u + float(w_u_j) * (u_j - g_raw)
        return g_raw - lam_u / max(float(beta1), 1e-12)

    def eff_bdry_dn_target_fn(pts: jnp.ndarray, n_b: jnp.ndarray) -> jnp.ndarray:
        lam_dn = jnp.zeros((pts.shape[0],), dtype=jnp.float64)
        if not dual_list or float(beta2) <= 0.0:
            return lam_dn
        for _, w_dn_j, snap_p in dual_list:
            if float(w_dn_j) != 0.0:
                dn_j = jax.lax.stop_gradient(jax.vmap(point_normal_deriv, in_axes=(None, 0, 0))(snap_p, pts, n_b))
                lam_dn = lam_dn + float(w_dn_j) * dn_j
        return -lam_dn / max(float(beta2), 1e-12)

    def int_loss_fn(net_params: dict, x_int: jnp.ndarray) -> jnp.ndarray:
        u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
        base_int = 0.5 * lap * lap - rhs_fn(x_int) * u_int
        if nl_coef != 0.0:
            base_int = base_int + 0.25 * nl_coef * (u_int ** 4)
        return jnp.mean(base_int) * area

    def bc_loss_fn(net_params: dict, x_bdry: jnp.ndarray) -> jnp.ndarray:
        u_b = jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, x_bdry)
        g_b = eff_bdry_target_fn(x_bdry)
        loss_u = jnp.mean(jnp.square(u_b - g_b)) * float(beta1) * perim
        if form == "navier":
            return loss_u
        n_b = normal_fn(x_bdry)
        dn_b = jax.vmap(point_normal_deriv, in_axes=(None, 0, 0))(net_params, x_bdry, n_b)
        g_dn_b = eff_bdry_dn_target_fn(x_bdry, n_b)
        loss_dn = jnp.mean(jnp.square(dn_b - g_dn_b)) * float(beta2) * perim
        return loss_u + loss_dn

    def energy_bc_loss(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray = None) -> jnp.ndarray:
        return int_loss_fn(net_params, x_int) + bc_loss_fn(net_params, x_bdry)

    return {
        "problem": problem,
        "arch": "plain_mlp",
        "dim": 2,
        "form": form,
        "area": area,
        "perim": perim,
        "beta1": float(beta1),
        "beta2": float(beta2),
        "alpha_nl": nl_coef,
        "dist_fn": None,
        "exact_fn": exact_fn,
        "rhs_fn": rhs_fn,
        "rough_fn": rough_fn,
        "bdry_target_fn": bdry_target_fn,
        "eff_bdry_target_fn": eff_bdry_target_fn,
        "eff_bdry_dn_target_fn": eff_bdry_dn_target_fn,
        "normal_fn": normal_fn,
        "samp_int_iid": samp_int_iid,
        "samp_bd_iid": samp_bd_iid,
        "samp_int_rq": samp_int_rq,
        "samp_bd_rq": samp_bd_rq,
        "base_hidden": base_hidden,
        "hidden_features": base_hidden,
        "layer_specs": layer_specs,
        "forward_scalar": forward_scalar,
        "forward_batch": forward_batch,
        "point_u_and_laplacian": point_u_and_laplacian,
        "point_normal_deriv": point_normal_deriv,
        "int_loss_fn": int_loss_fn,
        "bc_loss_fn": bc_loss_fn,
        "energy_bc_loss": energy_bc_loss,
    }


def make_eval_fns(ops: dict):
    fb, ex = ops["forward_batch"], ops["exact_fn"]
    btgt = ops["bdry_target_fn"]
    form, perim = ops["form"], ops["perim"]
    pt_dn, nrm_fn = ops["point_normal_deriv"], ops["normal_fn"]

    @jax.jit
    def _eval_err(p, pts):
        out, tgt = fb(p, pts), ex(pts)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def _eval_bc(p, xb):
        bu = jnp.mean(jnp.square(fb(p, xb)[:, 0] - btgt(xb))) * perim
        if form == "clamped":
            dn = jax.vmap(pt_dn, in_axes=(None, 0, 0))(p, xb, nrm_fn(xb))
            return bu, jnp.mean(jnp.square(dn)) * perim
        return bu, jnp.asarray(0.0, dtype=jnp.float64)

    return _eval_err, _eval_bc


def _build_all_layer_regimes(specs):
    """Overlapping 3-unit sliding regimes covering all layers including linearOut (for nonlinear u^4 PDE)."""
    L = len(specs)
    cand = []
    for i in range(max(1, L - 2)):
        tup = tuple(range(i, min(L, i + 3)))
        cand.append(tup)
    if L >= 4:
        cand.append((0, 1, L - 2, L - 1))
    seen, regimes = set(), []
    for tup in cand:
        if tup not in seen:
            seen.add(tup)
            regimes.append((f"R{len(regimes)}_{'_'.join(specs[k][0] for k in tup)}", tup))
    return regimes


# ---------------------------------------------------------------------------
# Subspace SPRING-QMC Engine (Round-Robin Cycling + Tail Guard + Optional VarPro)
# ---------------------------------------------------------------------------

def train_spring_path2(
    ops: dict,
    net_params: dict,
    rng_key,
    params: dict,
    outdir: str,
    use_varpro: bool = True,
    vp_warmup: int = 100,
    damp_min: float = 1e-5,
    max_step_norm: float = 5.0,
    lbfgs_polish: int = 0,
    lbfgs_ni: int = 8192,
    lbfgs_nb: int = 2048,
    return_last_also: bool = False,
):
    """Subspace Woodbury/Primal SPRING-QMC supporting nonlinear PDEs and cold-start VarPro warmup."""
    kind = "spring_qmc_path2"
    form, area, perim = ops["form"], ops["area"], ops["perim"]
    beta1, beta2 = ops["beta1"], ops["beta2"]
    alpha_nl = float(ops.get("alpha_nl", 0.0))
    width = int(params["width"])
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    if (alpha_nl != 0.0) or (not use_varpro):
        regimes = _build_all_layer_regimes(specs)
    else:
        regimes = _build_spring_regimes(ops, specs, width, full_network=False)
        # During cold start, also include linearOut in an I/O bridge or update via warmup
        if vp_warmup > 0 and all((L - 1) not in r[1] for r in regimes):
            regimes = list(regimes) + [(f"R{len(regimes)}_io_head", (0, max(1, L - 2), L - 1))]
    M = len(regimes)

    pt_ulap, fs, pt_dn, nrm_fn = (
        ops["point_u_and_laplacian"], ops["forward_scalar"], ops["point_normal_deriv"], ops["normal_fn"]
    )
    ebc = ops["energy_bc_loss"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    def _mk_kernel(reg_idx_tuple):
        ap = [paths[i] for i in reg_idx_tuple]

        @jax.jit
        def _k(p, mf, xi, xb, gxi, gxb, damp, aceil, mu_t, probe_active):
            ap_v = [_get_at(p, pt) for pt in ap]
            th0, unravel = ravel_pytree(ap_v)
            psub = int(th0.shape[0])
            mp_v = [_get_at(mf, pt) for pt in ap]
            pp, _ = ravel_pytree(mp_v)

            def _put(th):
                np = p
                for pt, v in zip(ap, unravel(th)):
                    np = _set_at(np, pt, v)
                return np

            def _loss(th):
                return ebc(_put(th), xi, xb)

            def _gloss(th):
                return ebc(_put(th), gxi, gxb)

            lv, grad = jax.value_and_grad(_loss)(th0)

            ni_b, nb_b = int(xi.shape[0]), int(xb.shape[0])
            c_int = math.sqrt(area / float(ni_b))
            c_u = math.sqrt(2.0 * beta1 * perim / float(nb_b))

            if alpha_nl != 0.0:
                c_nl = math.sqrt(3.0 * alpha_nl * area / float(ni_b))
                def _u_and_lap_vec(th, x_c):
                    np = _put(th)
                    return jax.vmap(lambda pt: pt_ulap(np, pt))(x_c)

                def _jac_int_chunk(x_c):
                    # Both J_u and J_lap in a single chunked jacrev
                    (ju_c, jlap_c), (u_vals, _) = jax.jacrev(
                        lambda th: _u_and_lap_vec(th, x_c), has_aux=True
                    )(th0)
                    # Wait: jacrev with has_aux returns (grads, aux) where grads matches output pytree
                    return jlap_c * c_int, (c_nl * u_vals[:, None]) * ju_c

                # Note: make clean 256-pt chunked interior Jacobian
                def _jac_nl_pair(x_c):
                    np_ref = p
                    u_vals = jax.vmap(lambda pt: fs(np_ref, pt))(x_c)
                    j_u, j_lap = jax.jacrev(lambda th: _u_and_lap_vec(th, x_c))(th0)
                    return j_lap * c_int, (c_nl * jax.lax.stop_gradient(u_vals)[:, None]) * j_u

                if ni_b >= 256 and (ni_b % 256) == 0:
                    jl_ch, jnl_ch = jax.lax.map(_jac_nl_pair, xi.reshape((ni_b // 256, 256, 2)))
                    Oi = jl_ch.reshape((ni_b, psub))
                    Onl = jnl_ch.reshape((ni_b, psub))
                else:
                    Oi, Onl = _jac_nl_pair(xi)
                Ou = jax.jacrev(lambda th: jax.vmap(lambda pt: fs(_put(th), pt))(xb))(th0) * c_u
                O = jnp.concatenate([Oi, Onl, Ou], axis=0)
            else:
                def _jac_lap_chunk(x_c):
                    return jax.jacrev(lambda th: jax.vmap(lambda pt: pt_ulap(_put(th), pt)[1])(x_c))(th0) * c_int

                if ni_b >= 256 and (ni_b % 256) == 0:
                    Oi = jax.lax.map(_jac_lap_chunk, xi.reshape((ni_b // 256, 256, 2))).reshape((ni_b, psub))
                else:
                    Oi = _jac_lap_chunk(xi)
                Ou = jax.jacrev(lambda th: jax.vmap(lambda pt: fs(_put(th), pt))(xb))(th0) * c_u
                if form == "clamped":
                    nb_vec = nrm_fn(xb)
                    c_dn = math.sqrt(2.0 * beta2 * perim / float(nb_b))
                    Odn = jax.jacrev(lambda th: jax.vmap(lambda q, nq: pt_dn(_put(th), q, nq))(xb, nb_vec))(th0) * c_dn
                    O = jnp.concatenate([Oi, Ou, Odn], axis=0)
                else:
                    O = jnp.concatenate([Oi, Ou], axis=0)

            ntot = int(O.shape[0])
            reg = damp * jnp.maximum(jnp.mean(jnp.square(O)), 1e-6) + 1e-8
            rhs = -grad + reg * mu_t * pp
            if psub <= ntot:
                G = O.T @ O + reg * jnp.eye(psub, dtype=jnp.float64)
                raw_phi = jnp.linalg.solve(G, rhs)
            else:
                K = O @ O.T + reg * jnp.eye(ntot, dtype=jnp.float64)
                raw_phi = (rhs - (O.T @ jnp.linalg.solve(K, O @ rhs))) / reg

            raw_phi = jnp.where(jnp.isfinite(raw_phi), raw_phi, 0.0)
            phi_nrm = jnp.sqrt(jnp.sum(jnp.square(raw_phi)) + 1e-24)
            sdir = raw_phi * jnp.minimum(1.0, float(max_step_norm) / jnp.maximum(phi_nrm, 1e-12))

            alphas = aceil * base_alphas
            cl = jax.lax.map(lambda a: _loss(th0 + a * sdir), alphas)
            cl = jnp.where(jnp.isfinite(cl), cl, jnp.inf)
            bidx = jnp.argmin(cl)
            bok = cl[bidx] < lv
            ba = jnp.where(bok, alphas[bidx], 0.0)

            def _guard(_):
                cg = _gloss(th0)
                ca = ba * jnp.array([1.0, 0.5, 0.25, 0.1], dtype=jnp.float64)
                gl_raw = jax.lax.map(lambda a: _gloss(th0 + a * sdir), ca)
                gl = jnp.where(jnp.isfinite(gl_raw), gl_raw, jnp.inf)
                gi = jnp.argmin(gl)
                gok = jnp.logical_and(bok, gl[gi] < cg)
                chs = jnp.where(gok, ca[gi], 0.0)
                cbl = jnp.where(gok, _loss(th0 + chs * sdir), lv)
                return chs, jnp.minimum(lv, cbl)

            best_a, final_l = jax.lax.cond(probe_active, _guard, lambda _: (ba, jnp.minimum(lv, cl[bidx])), None)
            acc = best_a > 0.0
            nmf = jax.tree_util.tree_map(lambda x: mu_t * x, mf)
            for pt, v in zip(ap, unravel(jnp.where(acc, sdir, 0.25 * mu_t * pp))):
                nmf = _set_at(nmf, pt, v)
            return _put(th0 + best_a * sdir), nmf, final_l, best_a

        return _k

    kernels = [_mk_kernel(ri) for _, ri in regimes]

    @jax.jit
    def _det_loss(p, xi, xb):
        return ebc(p, xi, xb)

    en_i = 1024 if (form == "clamped" or alpha_nl != 0.0) else 1024
    en_b = 512

    @jax.jit
    def _esamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, en_i), ops["samp_bd_rq"](k2, en_b), kn

    @jax.jit
    def _vsamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, 4096), ops["samp_bd_rq"](k2, 1024), kn

    @jax.jit
    def _ema(ep, cp):
        return jax.tree_util.tree_map(lambda e, x: 0.90 * e + 0.10 * x, ep, cp)

    eval_err, eval_bc = make_eval_fns(ops)
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    vk1, vk2, pk, gk, tk, vpk = jax.random.split(rng_key, 6)
    vd = ops["samp_int_iid"](vk1, 8192)
    vb = ops["samp_bd_iid"](vk2, 2048)
    pk1, pk2 = jax.random.split(pk, 2)
    probe_xi = ops["samp_int_rq"](pk1, 2048)
    probe_xb = ops["samp_bd_rq"](pk2, 1024 if form == "clamped" else 512)
    gk1, gk2 = jax.random.split(gk, 2)
    guard_xi = ops["samp_int_rq"](gk1, 2048)
    guard_xb = ops["samp_bd_rq"](gk2, 1024 if form == "clamped" else 512)

    vp_att, vp_acc = 0, 0
    if use_varpro and alpha_nl == 0.0:
        vp_solver = _make_svd_varpro_solver(ops, tau=1e-10, chunk_size=512)
        svp_e = _make_safe_varpro(
            vp_solver, _det_loss, _vsamp, probe_xi, probe_xb,
            require_basin=False, blend_alpha=1.0, min_norm_ratio=0.05, max_norm_ratio=20.0,
        )
        svp_t = _make_safe_varpro(
            vp_solver, _det_loss, _vsamp, guard_xi, guard_xb,
            require_basin=False, blend_alpha=0.5, min_norm_ratio=0.05, max_norm_ratio=20.0,
        )
    else:
        svp_e = svp_t = None

    d1, d2, key = _esamp(tk)
    mf = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_err, damp = float("inf"), max(1e-3, float(damp_min))
    ema_params = None
    cur_reg = 0
    total_steps, write_step = int(params["trainStep"]), int(params["writeStep"])
    tail_start = int(0.60 * total_steps)
    taper_start, ema_start = int(0.85 * total_steps), int(0.80 * total_steps)

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        aceil = 0.03 + 0.5 * 0.97 * (1.0 + math.cos(math.pi * prog))
        is_tail = step >= tail_start
        mu_cur = (
            0.80 * (1.0 - 0.5 * (step - taper_start) / float(max(1, total_steps - 1 - taper_start)))
            if step >= taper_start else 0.80
        )
        net_params, mf, la, aa = kernels[cur_reg](
            net_params, mf, d1, d2, guard_xi, guard_xb,
            jnp.asarray(damp, dtype=jnp.float64),
            jnp.asarray(aceil, dtype=jnp.float64),
            jnp.asarray(mu_cur, dtype=jnp.float64),
            jnp.asarray(is_tail, dtype=jnp.bool_),
        )
        al = float(aa)
        if al >= 0.45 * aceil:
            damp = max(float(damp_min), damp * 0.85)
        elif al <= 0.01:
            damp = min(10.0, damp * (1.5 if is_tail else 2.5))

        if svp_e is not None and (step + 1 >= vp_warmup) and (((step + 1) % 5 == 0) or (step + 1 == total_steps)):
            vp_att += 1
            net_params, vpk, _, ok = (svp_t if is_tail else svp_e)(net_params, vpk)
            vp_acc += int(ok)

        if (step + 1) % 10 == 0:
            cur_reg = (cur_reg + 1) % M

        if step >= ema_start:
            ema_params = net_params if ema_params is None else _ema(ema_params, net_params)

        if (step + 1) % write_step == 0:
            err = float(eval_err(net_params, vd))
            bu, _ = (float(v) for v in eval_bc(net_params, vb))
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {float(la)} {err} {bu}\n")
            if math.isfinite(err) and err < best_err:
                best_err = err
                save_params(net_params, best_path)

        if (step + 1) % 3 == 0:
            d1, d2, key = _esamp(key)

        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0*(step+1)/total_steps))}% regime={regimes[cur_reg][0]} damp={damp:.2e} bestVal={best_err:.4e} VP={vp_acc}/{vp_att}")

    if svp_t is not None:
        net_params, vpk, _, _ = svp_t(net_params, vpk)
    if ema_params is not None and svp_t is not None:
        ema_params, vpk, _, _ = svp_t(ema_params, vpk)
        save_params(ema_params, os.path.join(outdir, f"ema_model_{kind}.pkl"))

    if lbfgs_polish > 0:
        sk = jax.random.fold_in(rng_key, 1000)
        lp_k1, lp_k2 = jax.random.split(sk, 2)
        fix_xi = ops["samp_int_rq"](lp_k1, int(lbfgs_ni))
        fix_xb = ops["samp_bd_rq"](lp_k2, int(lbfgs_nb))
        start_p = load_params(best_path) if os.path.exists(best_path) else net_params
        theta0, unravel = ravel_pytree(start_p)

        @jax.jit
        def _vg(th):
            return jax.value_and_grad(lambda c: ebc(unravel(c), fix_xi, fix_xb))(th)

        st_l = {"best_err": best_err}

        def _cb(xk_vec, f_val, nit):
            p_cur = unravel(xk_vec)
            e_cur = float(eval_err(p_cur, vd))
            bu_cur, _ = (float(v) for v in eval_bc(p_cur, vb))
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{total_steps + int(nit)} {float(f_val)} {e_cur} {bu_cur}\n")
            if math.isfinite(e_cur) and e_cur < st_l["best_err"]:
                st_l["best_err"] = e_cur
                save_params(p_cur, best_path)

        res = pure_jax_lbfgs(_vg, theta0, maxiter=int(lbfgs_polish), maxcor=50, ftol=1e-14, gtol=1e-11, callback=_cb, callback_every=25)
        polished_p = unravel(res["x"])
        e_pol = float(eval_err(polished_p, vd))
        if math.isfinite(e_pol) and e_pol < st_l["best_err"]:
            st_l["best_err"] = e_pol
            save_params(polished_p, best_path)
        net_params = polished_p
        print(f"[{kind}+lbfgs] nit={res['nit']} valErr={e_pol:.4e} bestVal={st_l['best_err']:.4e}")

    save_params(net_params, last_path)
    best_ret = load_params(best_path) if os.path.exists(best_path) else net_params
    return (best_ret, net_params) if return_last_also else best_ret


# ---------------------------------------------------------------------------
# Baseline Solvers Using Exact Same Pure-JAX ops (Adam / Muon / ConFIG / L-BFGS)
# ---------------------------------------------------------------------------

def train_adam_path2(ops: dict, net_params: dict, rng_key, params: dict, outdir: str):
    kind = "adam"
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    lr = float(params.get("lr", 1e-3))
    sched = optax.cosine_decay_schedule(init_value=lr, decay_steps=max(1, total_steps), alpha=1e-2)
    opt = optax.adam(learning_rate=sched)
    ost = opt.init(net_params)
    ebc = ops["energy_bc_loss"]
    eval_err, eval_bc = make_eval_fns(ops)

    @jax.jit
    def _step(p, s, d1, d2):
        lv, g = jax.value_and_grad(lambda c: ebc(c, d1, d2))(p)
        up, ns = opt.update(g, s, p)
        return optax.apply_updates(p, up), ns, lv

    @jax.jit
    def _samp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_iid"](k1, int(params["bodyBatch"])), ops["samp_bd_iid"](k2, int(params["bdryBatch"])), kn

    vk1, vk2, tk = jax.random.split(rng_key, 3)
    vd, vb = ops["samp_int_iid"](vk1, 8192), ops["samp_bd_iid"](vk2, 2048)
    d1, d2, key = _samp(tk)
    best_err, best_p = float("inf"), net_params
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    open(log_path, "w", encoding="utf-8").close()

    for step in range(total_steps):
        net_params, ost, lv = _step(net_params, ost, d1, d2)
        if (step + 1) % write_step == 0:
            err = float(eval_err(net_params, vd))
            bu, _ = (float(v) for v in eval_bc(net_params, vb))
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {float(lv)} {err} {bu}\n")
            if math.isfinite(err) and err < best_err:
                best_err, best_p = err, net_params
        if (step + 1) % 10 == 0:
            d1, d2, key = _samp(key)
    return best_p, net_params


def train_muon_path2(ops: dict, net_params: dict, rng_key, params: dict, outdir: str):
    kind = "muon"
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    lr_init = float(params.get("lr", 1e-3))
    mu_muon, b1, b2, eps = 0.95, 0.90, 0.999, 1e-8
    ebc = ops["energy_bc_loss"]
    eval_err, eval_bc = make_eval_fns(ops)

    leaves, treedef = jax.tree_util.tree_flatten(net_params)
    is_m_mask = [arr.ndim == 2 and min(arr.shape) >= 4 for arr in leaves]
    opt_state = tuple(
        {"B": jnp.zeros_like(arr)} if ism else {"m": jnp.zeros_like(arr), "v": jnp.zeros_like(arr)}
        for arr, ism in zip(leaves, is_m_mask)
    )

    @jax.jit
    def _step(p, st_t, d1, d2, lr_t, st1):
        lv, g_tree = jax.value_and_grad(lambda c: ebc(c, d1, d2))(p)
        p_l, g_l = jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(g_tree)
        # Global norm clip 1.0 matching legacy muon
        sq = sum(jnp.sum(jnp.square(g)) for g in g_l)
        gn = jnp.sqrt(sq + 1e-24)
        sc = jnp.minimum(1.0, 1.0 / jnp.maximum(gn, 1e-12))
        bc1, bc2 = 1.0 - (b1 ** st1), 1.0 - (b2 ** st1)
        np_l, nst = [], []
        for w, g, s, ism in zip(p_l, g_l, st_t, is_m_mask):
            g = g * sc
            if ism:
                B = mu_muon * s["B"] + g
                orth = _newton_schulz_5(g + mu_muon * B)
                np_l.append(w - (lr_t * 0.2 * math.sqrt(float(max(w.shape)))) * orth)
                nst.append({"B": B})
            else:
                m = b1 * s["m"] + (1.0 - b1) * g
                v = b2 * s["v"] + (1.0 - b2) * jnp.square(g)
                np_l.append(w - lr_t * ((m / bc1) / (jnp.sqrt(v / bc2) + eps)))
                nst.append({"m": m, "v": v})
        return jax.tree_util.tree_unflatten(treedef, np_l), tuple(nst), lv

    @jax.jit
    def _samp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_iid"](k1, int(params["bodyBatch"])), ops["samp_bd_iid"](k2, int(params["bdryBatch"])), kn

    vk1, vk2, tk = jax.random.split(rng_key, 3)
    vd, vb = ops["samp_int_iid"](vk1, 8192), ops["samp_bd_iid"](vk2, 2048)
    d1, d2, key = _samp(tk)
    best_err, best_p = float("inf"), net_params
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    open(log_path, "w", encoding="utf-8").close()

    for step in range(total_steps):
        lr_t = 1e-5 + 0.5 * (lr_init - 1e-5) * (1.0 + math.cos(math.pi * step / max(1, total_steps - 1)))
        net_params, opt_state, lv = _step(
            net_params, opt_state, d1, d2, jnp.asarray(lr_t, dtype=jnp.float64), jnp.asarray(step + 1, dtype=jnp.int64)
        )
        if (step + 1) % write_step == 0:
            err = float(eval_err(net_params, vd))
            bu, _ = (float(v) for v in eval_bc(net_params, vb))
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {float(lv)} {err} {bu}\n")
            if math.isfinite(err) and err < best_err:
                best_err, best_p = err, net_params
        if (step + 1) % 10 == 0:
            d1, d2, key = _samp(key)
    return best_p, net_params


def train_config_path2(ops: dict, net_params: dict, rng_key, params: dict, outdir: str):
    kind = "config"
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    lr_init = float(params.get("lr", 1e-3))
    b1, b2, eps = 0.90, 0.999, 1e-8
    intl, bcl = ops["int_loss_fn"], ops["bc_loss_fn"]
    eval_err, eval_bc = make_eval_fns(ops)

    theta0, unravel = ravel_pytree(net_params)
    m_st, v_st = jnp.zeros_like(theta0), jnp.zeros_like(theta0)

    @jax.jit
    def _step(p, ms, vs, d1, d2, lr_t, st1):
        li, gi_t = jax.value_and_grad(lambda c: intl(c, d1))(p)
        lb, gb_t = jax.value_and_grad(lambda c: bcl(c, d2))(p)
        th, _ = ravel_pytree(p)
        gi, _ = ravel_pytree(gi_t)
        gb, _ = ravel_pytree(gb_t)
        ni, nb = jnp.linalg.norm(gi) + 1e-12, jnp.linalg.norm(gb) + 1e-12
        cos_ib = jnp.dot(gi, gb) / (ni * nb)
        u1, u2 = gi / ni, gb / nb
        bis = u1 + u2
        bn = jnp.linalg.norm(bis)
        uv = jnp.where(bn > 1e-12, bis / (bn + 1e-12), u1)
        g_cfg = jnp.maximum(0.0, jnp.dot(gi + gb, uv)) * uv
        g_comb = jnp.where(cos_ib < 0.0, g_cfg, gi + gb)
        gn = jnp.linalg.norm(g_comb) + 1e-24
        g_comb = g_comb * jnp.minimum(1.0, 1.0 / jnp.maximum(gn, 1e-12))
        nms = b1 * ms + (1.0 - b1) * g_comb
        nvs = b2 * vs + (1.0 - b2) * jnp.square(g_comb)
        bc1, bc2 = 1.0 - (b1 ** st1), 1.0 - (b2 ** st1)
        upd = (nms / bc1) / (jnp.sqrt(nvs / bc2) + eps)
        return unravel(th - lr_t * upd), nms, nvs, li + lb, cos_ib

    @jax.jit
    def _samp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_iid"](k1, int(params["bodyBatch"])), ops["samp_bd_iid"](k2, int(params["bdryBatch"])), kn

    vk1, vk2, tk = jax.random.split(rng_key, 3)
    vd, vb = ops["samp_int_iid"](vk1, 8192), ops["samp_bd_iid"](vk2, 2048)
    d1, d2, key = _samp(tk)
    best_err, best_p = float("inf"), net_params
    cos_hist = []
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    open(log_path, "w", encoding="utf-8").close()

    for step in range(total_steps):
        lr_t = 1e-5 + 0.5 * (lr_init - 1e-5) * (1.0 + math.cos(math.pi * step / max(1, total_steps - 1)))
        net_params, m_st, v_st, lv, cos_arr = _step(
            net_params, m_st, v_st, d1, d2, jnp.asarray(lr_t, dtype=jnp.float64), jnp.asarray(step + 1, dtype=jnp.int64)
        )
        if (step + 1) % 50 == 0:
            cos_hist.append(float(cos_arr))
        if (step + 1) % write_step == 0:
            err = float(eval_err(net_params, vd))
            bu, _ = (float(v) for v in eval_bc(net_params, vb))
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {float(lv)} {err} {bu}\n")
            if math.isfinite(err) and err < best_err:
                best_err, best_p = err, net_params
        if (step + 1) % 10 == 0:
            d1, d2, key = _samp(key)
    with open(os.path.join(outdir, "config_cos.json"), "w", encoding="utf-8") as f:
        json.dump({"tail_cos": (sum(cos_hist[-20:]) / max(1, len(cos_hist[-20:])))}, f)
    return best_p, net_params


def train_lbfgs_path2(ops: dict, net_params: dict, rng_key, params: dict, outdir: str):
    kind = "lbfgs"
    maxiter = int(params["trainStep"])
    ebc = ops["energy_bc_loss"]
    eval_err, eval_bc = make_eval_fns(ops)

    vk1, vk2, qk1, qk2 = jax.random.split(rng_key, 4)
    vd, vb = ops["samp_int_iid"](vk1, 8192), ops["samp_bd_iid"](vk2, 2048)
    fix_xi, fix_xb = ops["samp_int_rq"](qk1, 8192), ops["samp_bd_rq"](qk2, 2048)
    theta0, unravel = ravel_pytree(net_params)

    @jax.jit
    def _vg(th):
        return jax.value_and_grad(lambda c: ebc(unravel(c), fix_xi, fix_xb))(th)

    st = {"best_err": float("inf"), "best_p": net_params}
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    open(log_path, "w", encoding="utf-8").close()

    def _cb(xk_vec, f_val, nit):
        p_c = unravel(xk_vec)
        err = float(eval_err(p_c, vd))
        bu, _ = (float(v) for v in eval_bc(p_c, vb))
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{int(nit)} {float(f_val)} {err} {bu}\n")
        if math.isfinite(err) and err < st["best_err"]:
            st["best_err"], st["best_p"] = err, p_c

    res = pure_jax_lbfgs(_vg, theta0, maxiter=maxiter, maxcor=50, ftol=1e-14, gtol=1e-11, callback=_cb, callback_every=25)
    last_p = unravel(res["x"])
    e_last = float(eval_err(last_p, vd))
    if math.isfinite(e_last) and e_last < st["best_err"]:
        st["best_err"], st["best_p"] = e_last, last_p
    return st["best_p"], last_p


# ---------------------------------------------------------------------------
# Verification (--verify-only)
# ---------------------------------------------------------------------------

def run_verification():
    print("Running Path 2 verification (nonlinear biharmonic & cold-start kernels)...")
    ops_nl = make_path2_ops("nonlinear_disk", jnp.tanh, beta1=1e4, alpha_nl=40.0)
    k = jax.random.PRNGKey(0)
    pts = ops_nl["samp_int_iid"](k, 512)
    bpts = ops_nl["samp_bd_iid"](jax.random.PRNGKey(1), 512)

    def _u_star(pt):
        r2 = jnp.sum(jnp.square(pt))
        return 0.25 * (1.0 - r2) * (3.0 - r2)

    def _lap_star(pt):
        return jnp.trace(jax.hessian(_u_star)(pt))

    def _bilap_star(pt):
        return jnp.trace(jax.hessian(_lap_star)(pt))

    bilap_vals = jax.vmap(_bilap_star)(pts)
    u_vals = jax.vmap(_u_star)(pts)
    nl_res = bilap_vals + 40.0 * (u_vals ** 3) - ops_nl["rhs_fn"](pts)
    max_pde_res = float(jnp.max(jnp.abs(nl_res)))
    max_bc_u = float(jnp.max(jnp.abs(jax.vmap(_u_star)(bpts))))
    max_bc_lap = float(jnp.max(jnp.abs(jax.vmap(_lap_star)(bpts))))
    print(f"  nonlinear_disk max PDE residual = {max_pde_res:.3e}, max BC u = {max_bc_u:.3e}, max BC lap = {max_bc_lap:.3e}")
    assert max_pde_res < 1e-12 and max_bc_u < 1e-13 and max_bc_lap < 1e-13

    # Exact vs linearized solution comparison (proving single-shot linear solve cannot solve alpha_nl=40)
    # Wait: if one dropped 40 u^3 and solved Delta^2 u_lin = 16 + 40(u*)^3, wait: even more directly, u*(0)=0.75 has 40*(0.75)^3=16.875 vs 16 (105.5% nonlinearity)
    nl_ratio = float(jnp.sqrt(jnp.mean(jnp.square(40.0 * (u_vals ** 3)))) / jnp.sqrt(jnp.mean(jnp.square(bilap_vals))))
    print(f"  nonlinear_disk L2 nonlinearity ratio ||40 u*^3|| / ||Delta^2 u*|| = {nl_ratio:.4f}")

    # Verify O_NL^T O_NL matches exact second variation on residual-free linear perturbations around u*
    cfg = {"width": 16, "d": 2, "dd": 1, "nHidden": 6, "nBlocks": 3}
    p_nl = init_v4_params(jax.random.PRNGKey(42), "plain_mlp", cfg, init_mode="xavier")
    xi_t = ops_nl["samp_int_iid"](jax.random.PRNGKey(2), 64)
    xb_t = ops_nl["samp_bd_iid"](jax.random.PRNGKey(3), 32)
    th0, unravel = ravel_pytree(p_nl["linearOut"])
    # On linearOut alone, u is linear in th0 so residual-curvature d^2u = 0!
    # Therefore exact Hessian of E_NL wrt linearOut MUST EQUAL O_NL^T O_NL to machine precision!
    def _e_out(th):
        return ops_nl["energy_bc_loss"]({**p_nl, "linearOut": unravel(th)}, xi_t, xb_t)

    H_exact = jax.hessian(_e_out)(th0)
    c_i = math.sqrt(ops_nl["area"] / 64.0)
    c_nl = math.sqrt(3.0 * 40.0 * ops_nl["area"] / 64.0)
    c_b = math.sqrt(2.0 * 1e4 * ops_nl["perim"] / 32.0)
    u_x = jax.vmap(lambda q: ops_nl["forward_scalar"](p_nl, q))(xi_t)
    Oi = jax.jacrev(lambda th: jax.vmap(lambda q: ops_nl["point_u_and_laplacian"]({**p_nl, "linearOut": unravel(th)}, q)[1])(xi_t))(th0) * c_i
    Ju = jax.jacrev(lambda th: jax.vmap(lambda q: ops_nl["forward_scalar"]({**p_nl, "linearOut": unravel(th)}, q))(xi_t))(th0)
    Onl = (c_nl * u_x[:, None]) * Ju
    Ob = jax.jacrev(lambda th: jax.vmap(lambda q: ops_nl["forward_scalar"]({**p_nl, "linearOut": unravel(th)}, q))(xb_t))(th0) * c_b
    O_tot = jnp.concatenate([Oi, Onl, Ob], axis=0)
    hess_diff = float(jnp.max(jnp.abs(H_exact - O_tot.T @ O_tot)))
    print(f"  nonlinear_disk ||Hess_exact(linearOut) - O_NL^T O_NL||_inf = {hess_diff:.3e}")
    assert hess_diff < 1e-9

    print("PATH2_VERIFY_OK")


def run_one(args):
    if args.verify_only:
        run_verification()
        return

    os.makedirs(args.output_dir, exist_ok=True)
    seed = int(args.seed)
    rng_key = jax.random.PRNGKey(seed)
    ik, tk, ek1, ek2 = jax.random.split(rng_key, 4)

    params = {
        "problem": args.problem,
        "arch": "plain_mlp",
        "radius": 1.0,
        "d": 2,
        "dd": 1,
        "bodyBatch": int(args.body_batch),
        "bdryBatch": int(args.bdry_batch),
        "lr": float(args.lr),
        "width": int(args.width),
        "nBlocks": int(args.n_hidden) // 2,
        "nHidden": int(args.n_hidden),
        "activation": "tanh",
        "numQuad": int(args.num_quad),
        "beta1": float(args.beta1),
        "beta2": float(args.beta2),
        "penalty": float(args.beta1),
        "writeStep": int(args.write_step),
        "trainStep": int(args.train_step),
    }

    act_fn = jnp.tanh
    ops = make_path2_ops(
        args.problem, act_fn, beta1=float(args.beta1), beta2=float(args.beta2), alpha_nl=float(args.alpha_nl)
    )
    net_params = init_v4_params(ik, "plain_mlp", params, init_mode="xavier")

    tvmon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()

    method = str(args.method).lower()
    if method == "spring_qmc":
        best_p, last_p = train_spring_path2(
            ops, net_params, tk, params, args.output_dir,
            use_varpro=(args.problem != "nonlinear_disk"),
            vp_warmup=100,
            damp_min=1e-5,
            lbfgs_polish=int(args.lbfgs_polish),
            return_last_also=True,
        )
    elif method == "f_alm":
        n_alm = int(args.alm_stages)
        h_steps = [int(x) for x in args.alm_steps.split(",") if x.strip()] if args.alm_steps else [1200, 800, 800][:n_alm]
        assert len(h_steps) == n_alm
        cur_p = net_params
        dual_snaps = []
        best_p = last_p = net_params
        for st_i, st_steps in enumerate(h_steps):
            ops_s = make_path2_ops(
                args.problem, act_fn,
                beta1=float(args.beta1), beta2=float(args.beta2), alpha_nl=float(args.alpha_nl),
                dual_snaps=tuple(dual_snaps) if dual_snaps else None,
            )
            st_dir = args.output_dir if st_i == (n_alm - 1) else os.path.join(args.output_dir, f"alm_stage{st_i}")
            os.makedirs(st_dir, exist_ok=True)
            st_params = {**params, "trainStep": int(st_steps)}
            best_s, last_s = train_spring_path2(
                ops_s, cur_p, jax.random.fold_in(tk, 100 + st_i), st_params, st_dir,
                use_varpro=(args.problem != "nonlinear_disk"),
                vp_warmup=(100 if st_i == 0 else 20),
                damp_min=1e-5,
                lbfgs_polish=int(args.alm_lbfgs_per_stage),
                return_last_also=True,
            )
            dual_snaps.append((float(args.beta1), float(args.beta2), last_s))
            cur_p = last_s
            best_p, last_p = best_s, last_s
        ops = make_path2_ops(args.problem, act_fn, beta1=float(args.beta1), beta2=float(args.beta2), alpha_nl=float(args.alpha_nl))
    elif method == "adam":
        best_p, last_p = train_adam_path2(ops, net_params, tk, params, args.output_dir)
    elif method == "muon":
        best_p, last_p = train_muon_path2(ops, net_params, tk, params, args.output_dir)
    elif method == "config":
        best_p, last_p = train_config_path2(ops, net_params, tk, params, args.output_dir)
    elif method == "lbfgs":
        best_p, last_p = train_lbfgs_path2(ops, net_params, tk, params, args.output_dir)
    else:
        raise ValueError(f"Unsupported method: {method}")

    train_sec = time.time() - t0
    peak_vram = float(tvmon.stop())

    eval_err, eval_bc = make_eval_fns(ops)
    test_pts = ops["samp_int_iid"](ek1, int(params["numQuad"]))
    test_bd = ops["samp_bd_iid"](ek2, 10000)

    err_best = float(eval_err(best_p, test_pts))
    err_last = float(eval_err(last_p, test_pts))
    bu_best, bdn_best = (float(v) for v in eval_bc(best_p, test_bd))
    bu_last, bdn_last = (float(v) for v in eval_bc(last_p, test_bd))

    metrics = {
        "tag": args.tag,
        "problem": args.problem,
        "method": method,
        "seed": seed,
        "width": int(args.width),
        "n_hidden": int(args.n_hidden),
        "beta1": float(args.beta1),
        "beta2": float(args.beta2),
        "alpha_nl": float(args.alpha_nl),
        "prestep": 0,
        "test_error": err_best,
        "test_error_last": err_last,
        "bdry_u_mse_best": bu_best,
        "bdry_dn_mse_best": bdn_best,
        "bdry_u_mse_last": bu_last,
        "bdry_dn_mse_last": bdn_last,
        "train_sec": train_sec,
        "peak_vram_mib": peak_vram,
    }
    mpath = os.path.join(args.output_dir, f"metrics_{args.tag}.json")
    with open(mpath, "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
    print(f"[RESULT] {args.tag}: best={err_best:.4e} last={err_last:.4e} time={train_sec:.1f}s vram={peak_vram:.1f}MiB")


def main():
    p = argparse.ArgumentParser(description="Path 2 Nonlinear & Cold-Start Pure-JAX Suite")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--tag", type=str, default="path2_run")
    p.add_argument("--output-dir", type=str, default="/tmp/path2_run")
    p.add_argument("--problem", type=str, default="nonlinear_disk", choices=["nonlinear_disk", "disk_navier", "clamped_disk"])
    p.add_argument("--method", type=str, default="spring_qmc", choices=["spring_qmc", "f_alm", "lbfgs", "muon", "adam", "config"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--n-hidden", type=int, default=6)
    p.add_argument("--beta1", type=float, default=10000.0)
    p.add_argument("--beta2", type=float, default=1000.0)
    p.add_argument("--alpha-nl", type=float, default=40.0)
    p.add_argument("--train-step", type=int, default=2000)
    p.add_argument("--write-step", type=int, default=50)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=256)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lbfgs-polish", type=int, default=0)
    p.add_argument("--alm-stages", type=int, default=3)
    p.add_argument("--alm-steps", type=str, default="1200,800,800")
    p.add_argument("--alm-lbfgs-per-stage", type=int, default=400)
    args = p.parse_args()
    run_one(args)


if __name__ == "__main__":
    main()
