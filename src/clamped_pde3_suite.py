"""Round 14 Suite: Benchmark 3 - Clamped Kirchhoff-Love Biharmonic Plates (u=0, dn u=0).

Covers two analytical clamped benchmarks with dual coupled boundary penalties:
  1. clamped_disk   : Unit disk B_1(0), f=1, dual penalty (beta1 ||u||^2 + beta2 ||dn u||^2)
  2. clamped_square : Non-radial multi-mode unit square [0,1]^2 with corners

Includes unified analytical penalty-floor verification, 3-term ConFIG/PCGrad conflict surgery,
dual-penalty Safe-VarPro, Muon/SOAP/L-BFGS-B/AD/Gated baselines, and Subspace Woodbury SPRING-QMC v3.
"""

import argparse
import json
import math
import os
import resource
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
from jax_functional import jnp_cond, jnp_flat_unit_grad, jnp_grad_window_stats, jnp_trapz, pure_jax_lbfgs, select_ucb_regime
from pde_core import _init_linear, init_ritz_params, load_params, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _get_at, _lr_at_step, _set_at
from adaptive_trainers import _clip_grad_tuple, _make_per_unit_adam_no_clip
from spring_suite import (
    _build_gated_regimes,
    _build_spring_regimes,
    _make_safe_varpro,
    init_mlp_params,
    sample_rqmc_disk,
    sample_rqmc_surface,
)
from sota_suite import _global_clip_tree, _newton_schulz_5
from spring_v3_suite import get_act_ext
from pde2_suite import sample_square_bdry_iid, sample_square_bdry_rqmc, sample_square_iid, sample_square_rqmc


# ---------------------------------------------------------------------------
# Problem Definitions: Clamped Disk & Non-Radial Multi-Mode Clamped Square
# ---------------------------------------------------------------------------

_SQ_AMP = 0.1


def cl_disk_exact(pts: jnp.ndarray) -> jnp.ndarray:
    r2 = jnp.sum(jnp.square(pts), axis=1)
    return (((1.0 - r2) ** 2) / 64.0)[:, None]


def cl_disk_rhs(pts: jnp.ndarray) -> jnp.ndarray:
    return jnp.ones((pts.shape[0],), dtype=jnp.float64)


def cl_disk_rough(pts: jnp.ndarray) -> jnp.ndarray:
    r2 = jnp.sum(jnp.square(pts), axis=1)
    return (0.04 * ((1.0 - r2) ** 2))[:, None]


def cl_disk_normals(x_b: jnp.ndarray) -> jnp.ndarray:
    nrm = jnp.linalg.norm(x_b, axis=1, keepdims=True)
    return x_b / jnp.maximum(nrm, 1e-12)


def _sq_phi(x, y, a: int, b: int):
    return (jnp.sin(a * math.pi * x) ** 2) * (jnp.sin(b * math.pi * y) ** 2)


def _sq_bih_phi(x, y, a: int, b: int):
    al = 2.0 * a * math.pi
    gm = 2.0 * b * math.pi
    return 0.25 * (
        -(al ** 4) * jnp.cos(al * x)
        - (gm ** 4) * jnp.cos(gm * y)
        + ((al ** 2 + gm ** 2) ** 2) * jnp.cos(al * x) * jnp.cos(gm * y)
    )


def cl_sq_exact(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    val = _sq_phi(x, y, 1, 1) + 0.35 * _sq_phi(x, y, 2, 1) - 0.25 * _sq_phi(x, y, 1, 2)
    return (_SQ_AMP * val)[:, None]


def cl_sq_rhs(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    val = _sq_bih_phi(x, y, 1, 1) + 0.35 * _sq_bih_phi(x, y, 2, 1) - 0.25 * _sq_bih_phi(x, y, 1, 2)
    return _SQ_AMP * val


def cl_sq_rough(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    return (2.5 * (x * (1.0 - x) * y * (1.0 - y)) ** 2)[:, None]


def cl_sq_normals(x_b: jnp.ndarray) -> jnp.ndarray:
    x, y = x_b[:, 0], x_b[:, 1]
    d_bot = jnp.abs(y)
    d_top = jnp.abs(1.0 - y)
    d_left = jnp.abs(x)
    d_right = jnp.abs(1.0 - x)
    dists = jnp.stack([d_bot, d_top, d_left, d_right], axis=1)
    idx = jnp.argmin(dists, axis=1)
    choices = jnp.array([[0.0, -1.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 0.0]], dtype=jnp.float64)
    return choices[idx]


def sample_sq_bdry_iid_with_normals(key, n: int):
    nb = n // 4
    rem = n - 4 * nb
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    t0 = jax.random.uniform(k1, (nb + rem,), dtype=jnp.float64)
    t1 = jax.random.uniform(k2, (nb,), dtype=jnp.float64)
    t2 = jax.random.uniform(k3, (nb,), dtype=jnp.float64)
    t3 = jax.random.uniform(k4, (nb,), dtype=jnp.float64)
    pts = jnp.concatenate([
        jnp.stack([t0, jnp.zeros_like(t0)], axis=1),
        jnp.stack([t1, jnp.ones_like(t1)], axis=1),
        jnp.stack([jnp.zeros_like(t2), t2], axis=1),
        jnp.stack([jnp.ones_like(t3), t3], axis=1),
    ], axis=0)
    return jax.random.permutation(k5, pts) if n <= 4096 else pts


def compute_clamped_disk_floor(beta1: float, beta2: float) -> dict:
    rho = jnp.linspace(0.0, 1.0, 100000, dtype=jnp.float64)
    w_rad = 2.0 * math.pi * rho
    s = jnp.square(rho)
    u_star = jnp.square(1.0 - s) / 64.0
    u_dual = u_star + (1.0 - s) / (32.0 * (1.0 + beta2)) + 1.0 / (4.0 * beta1)
    u_l2 = math.sqrt(float(jnp_trapz(w_rad * jnp.square(u_star), rho)))
    rel_floor = math.sqrt(float(jnp_trapz(w_rad * jnp.square(u_dual - u_star), rho))) / u_l2
    return {"beta1": beta1, "beta2": beta2, "u_star_l2": u_l2, "rel_l2_floor": rel_floor}


def verify_clamped_math():
    """Verify exact PDE residual Δ²u* - f and clamped BCs (u*=0, dn u*=0) via JAX autodiff."""
    def _u_disk_pt(pt):
        r2 = jnp.sum(pt * pt)
        return ((1.0 - r2) ** 2) / 64.0

    def _u_sq_pt(pt):
        x, y = pt[0], pt[1]
        return _SQ_AMP * (_sq_phi(x, y, 1, 1) + 0.35 * _sq_phi(x, y, 2, 1) - 0.25 * _sq_phi(x, y, 1, 2))

    def _bih(fn):
        def _lap(pt):
            return jnp.trace(jax.hessian(fn)(pt))
        return lambda pt: jnp.trace(jax.hessian(_lap)(pt))

    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    d_pts = generateData.sampleFromDisk(k1, 0.9, 32)
    d_res = jnp.max(jnp.abs(jax.vmap(_bih(_u_disk_pt))(d_pts) - 1.0))

    s_pts = sample_square_iid(k2, 32) * 0.8 + 0.1
    s_bih = jax.vmap(_bih(_u_sq_pt))(s_pts)
    s_rhs = cl_sq_rhs(s_pts)
    s_res = jnp.max(jnp.abs(s_bih - s_rhs))

    db_pts = generateData.sampleFromSurface(k3, 1.0, 64)
    db_u = jnp.max(jnp.abs(jax.vmap(_u_disk_pt)(db_pts)))
    db_dn = jnp.max(jnp.abs(jnp.sum(jax.vmap(jax.grad(_u_disk_pt))(db_pts) * cl_disk_normals(db_pts), axis=1)))

    sb_pts = sample_sq_bdry_iid_with_normals(k4, 64)
    sb_u = jnp.max(jnp.abs(jax.vmap(_u_sq_pt)(sb_pts)))
    sb_dn = jnp.max(jnp.abs(jnp.sum(jax.vmap(jax.grad(_u_sq_pt))(sb_pts) * cl_sq_normals(sb_pts), axis=1)))

    assert float(d_res) < 1e-12, f"Disk biharmonic check failed: {d_res}"
    assert float(s_res) < 1e-10, f"Square biharmonic check failed: {s_res}"
    assert float(db_u) < 1e-14 and float(db_dn) < 1e-14, f"Disk BC check failed: {db_u}, {db_dn}"
    assert float(sb_u) < 1e-14 and float(sb_dn) < 1e-14, f"Square BC check failed: {sb_u}, {sb_dn}"
    return {
        "disk_biharmonic_err": float(d_res),
        "square_biharmonic_err": float(s_res),
        "disk_bc_err": float(max(db_u, db_dn)),
        "square_bc_err": float(max(sb_u, sb_dn)),
    }


def make_clamped_ops(problem: str, arch: str, act_fn, beta1: float, beta2: float) -> dict:
    if problem == "clamped_disk":
        area, perim = math.pi, 2.0 * math.pi
        exact_fn, rhs_fn, rough_fn, normal_fn = cl_disk_exact, cl_disk_rhs, cl_disk_rough, cl_disk_normals
        samp_int_iid = lambda k, n: generateData.sampleFromDisk(k, 1.0, n)
        samp_bd_iid = lambda k, n: generateData.sampleFromSurface(k, 1.0, n)
        samp_int_rq = lambda k, n: sample_rqmc_disk(k, 1.0, n)
        samp_bd_rq = lambda k, n: sample_rqmc_surface(k, 1.0, n)
    elif problem == "clamped_square":
        area, perim = 1.0, 4.0
        exact_fn, rhs_fn, rough_fn, normal_fn = cl_sq_exact, cl_sq_rhs, cl_sq_rough, cl_sq_normals
        samp_int_iid = sample_square_iid
        samp_bd_iid = sample_sq_bdry_iid_with_normals
        samp_int_rq = sample_square_rqmc
        samp_bd_rq = sample_square_bdry_rqmc
    else:
        raise ValueError(problem)

    if arch == "plain_mlp":
        def hidden_features(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
            y = act_fn(jnp.asarray(x_pt, dtype=jnp.float64) @ net_params["linearIn"]["w"] + net_params["linearIn"]["b"])
            for layer in net_params["hidden"]:
                y = act_fn(y @ layer["w"] + layer["b"])
            return y

        def layer_stack(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
            y = act_fn(jnp.asarray(x_pt, dtype=jnp.float64) @ net_params["linearIn"]["w"] + net_params["linearIn"]["b"])
            outs = [y]
            for layer in net_params["hidden"]:
                y = act_fn(y @ layer["w"] + layer["b"])
                outs.append(y)
            return jnp.stack(outs, axis=0)

        def layer_specs(net_params: dict):
            return [("linearIn", ("linearIn",))] + [(f"h{j}", ("hidden", j)) for j in range(len(net_params["hidden"]))] + [("linearOut", ("linearOut",))]

        init_fn = init_mlp_params
    elif arch == "resnet":
        def hidden_features(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
            y = act_fn(jnp.asarray(x_pt, dtype=jnp.float64) @ net_params["linearIn"]["w"] + net_params["linearIn"]["b"])
            for blk in net_params["blocks"]:
                h = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"])
                h = act_fn(h @ blk["l2"]["w"] + blk["l2"]["b"])
                y = y + h
            return y

        def layer_stack(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
            y = act_fn(jnp.asarray(x_pt, dtype=jnp.float64) @ net_params["linearIn"]["w"] + net_params["linearIn"]["b"])
            outs = [y]
            for blk in net_params["blocks"]:
                h1 = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"])
                outs.append(h1)
                h2 = act_fn(h1 @ blk["l2"]["w"] + blk["l2"]["b"])
                outs.append(h2)
                y = y + h2
            return jnp.stack(outs, axis=0)

        def layer_specs(net_params: dict):
            specs = [("linearIn", ("linearIn",))]
            for j in range(len(net_params["blocks"])):
                specs.extend([(f"b{j}_l1", ("blocks", j, "l1")), (f"b{j}_l2", ("blocks", j, "l2"))])
            specs.append(("linearOut", ("linearOut",)))
            return specs

        init_fn = init_ritz_params
    else:
        raise ValueError(arch)

    def forward_scalar(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        return (hidden_features(net_params, x_pt) @ net_params["linearOut"]["w"] + net_params["linearOut"]["b"])[0]

    def forward_batch(net_params: dict, data: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, data)[:, None]

    def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray):
        u_fn = lambda pt: forward_scalar(net_params, pt)
        return u_fn(x_pt), jnp.trace(jax.hessian(u_fn)(x_pt))

    def point_normal_deriv(net_params: dict, x_pt: jnp.ndarray, n_pt: jnp.ndarray):
        return jnp.dot(jax.grad(lambda pt: forward_scalar(net_params, pt))(x_pt), n_pt)

    def energy_bc_loss(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray) -> jnp.ndarray:
        u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
        loss_int = jnp.mean(0.5 * lap * lap - rhs_fn(x_int) * u_int) * area
        u_b = jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, x_bdry)
        n_b = normal_fn(x_bdry)
        dn_b = jax.vmap(point_normal_deriv, in_axes=(None, 0, 0))(net_params, x_bdry, n_b)
        loss_u = jnp.mean(u_b ** 2) * beta1 * perim
        loss_dn = jnp.mean(dn_b ** 2) * beta2 * perim
        return loss_int + loss_u + loss_dn

    return {
        "problem": problem, "arch": arch, "area": area, "perim": perim,
        "exact_fn": exact_fn, "rhs_fn": rhs_fn, "rough_fn": rough_fn, "normal_fn": normal_fn,
        "samp_int_iid": samp_int_iid, "samp_bd_iid": samp_bd_iid,
        "samp_int_rq": samp_int_rq, "samp_bd_rq": samp_bd_rq,
        "init_fn": init_fn, "hidden_features": hidden_features, "layer_stack": layer_stack,
        "layer_specs": layer_specs, "forward_scalar": forward_scalar, "forward_batch": forward_batch,
        "point_u_and_laplacian": point_u_and_laplacian, "point_normal_deriv": point_normal_deriv,
        "energy_bc_loss": energy_bc_loss,
    }


def _make_clamped_helpers(ops, params):
    si, sb = ops["samp_int_iid"], ops["samp_bd_iid"]
    bi, bb = int(params["bodyBatch"]), int(params["bdryBatch"])
    fb, ex = ops["forward_batch"], ops["exact_fn"]
    nrm_fn, dn_fn = ops["normal_fn"], ops["point_normal_deriv"]
    perim = ops["perim"]

    @jax.jit
    def resample(k):
        k1, k2, kn = jax.random.split(k, 3)
        return si(k1, bi), sb(k2, bb), kn

    @jax.jit
    def eval_err(p, d):
        out, tgt = fb(p, d), ex(d)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def eval_bc_u(p, d):
        return jnp.mean(fb(p, d) ** 2) * perim

    @jax.jit
    def eval_bc_dn(p, d):
        nb = nrm_fn(d)
        dn = jax.vmap(dn_fn, in_axes=(None, 0, 0))(p, d, nb)
        return jnp.mean(dn ** 2) * perim

    return resample, eval_err, eval_bc_u, eval_bc_dn


def _save_cl_log(p, vd, vb, loss_val, step, best_err, log_path, best_path, eval_err, eval_bc_u):
    err = float(eval_err(p, vd))
    berr = float(eval_bc_u(p, vb))
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"{step} {loss_val} {err} {berr}\n")
    if math.isfinite(err) and err < best_err:
        best_err = err
        save_params(p, best_path)
    return best_err


def clamped_pretrain(ops, net_params, rng_key, params, log_path):
    pre_step = int(params.get("preStep", 0))
    open(log_path, "w", encoding="utf-8").close()
    if pre_step <= 0:
        return net_params
    opt = optax.adam(learning_rate=float(params.get("preLr", 0.01)))
    st = opt.init(net_params)
    fb, rough_fn, si = ops["forward_batch"], ops["rough_fn"], ops["samp_int_iid"]
    area, bb = ops["area"], int(params["bodyBatch"])

    @jax.jit
    def _pstep(p, s, k):
        k, sk = jax.random.split(k)
        x = si(sk, bb)
        loss, g = jax.value_and_grad(lambda c: jnp.mean((fb(c, x) - rough_fn(x)) ** 2) * area)(p)
        u, ns = opt.update(g, s, p)
        return optax.apply_updates(p, u), ns, k, loss

    k = rng_key
    for _ in range(pre_step):
        net_params, st, k, _ = _pstep(net_params, st, k)
    return net_params


def _make_clamped_varpro_solver(ops, beta1: float, beta2: float, ridge: float = 1e-8):
    hf = ops["hidden_features"]
    rhs_fn, nrm_fn = ops["rhs_fn"], ops["normal_fn"]
    area, perim = ops["area"], ops["perim"]

    @jax.jit
    def _solve(net_params, xi, xb):
        def _pt_int(pt):
            phi = hf(net_params, pt)
            lap = jnp.trace(jax.hessian(lambda q: hf(net_params, q))(pt), axis1=1, axis2=2)
            return phi, lap

        def _pt_bd(pt, n_pt):
            phi = hf(net_params, pt)
            jac = jax.jacobian(lambda q: hf(net_params, q))(pt)  # (w, 2)
            return phi, jac @ n_pt

        phi_i, lap_i = jax.vmap(_pt_int)(xi)
        phi_b, dn_b = jax.vmap(_pt_bd)(xb, nrm_fn(xb))
        ni, nb, wd = xi.shape[0], xb.shape[0], phi_i.shape[1]

        F = jnp.hstack([phi_i, jnp.ones((ni, 1), dtype=jnp.float64)])
        A = jnp.hstack([lap_i, jnp.zeros((ni, 1), dtype=jnp.float64)])
        B = jnp.hstack([phi_b, jnp.ones((nb, 1), dtype=jnp.float64)])
        D = jnp.hstack([dn_b, jnp.zeros((nb, 1), dtype=jnp.float64)])

        c_i = area / float(ni)
        c_b1 = beta1 * perim / float(nb)
        c_b2 = beta2 * perim / float(nb)
        H = c_i * (A.T @ A) + 2.0 * c_b1 * (B.T @ B) + 2.0 * c_b2 * (D.T @ D)
        rhs = c_i * (F.T @ rhs_fn(xi))
        reg = jnp.maximum(ridge, ridge * jnp.trace(H) / float(wd + 1))
        coef = jnp.linalg.solve(H + reg * jnp.eye(wd + 1, dtype=jnp.float64), rhs)
        return {**net_params, "linearOut": {"w": coef[:wd, None], "b": coef[wd : wd + 1]}}, H

    return _solve


# ---------------------------------------------------------------------------
# Trainers for Clamped Benchmarks
# ---------------------------------------------------------------------------

def train_cl_first_order(ops, net_params, rng_key, params, outdir, kind: str) -> dict:
    grad_clip = float(params.get("grad_clip", 1.0))
    energy_bc_loss = ops["energy_bc_loss"]
    resample, eval_err, eval_bc_u, _ = _make_clamped_helpers(ops, params)
    b1, b2, eps = 0.90, 0.999, 1e-8

    if kind == "ad":
        opt = optax.chain(
            *((optax.clip_by_global_norm(grad_clip),) if grad_clip > 0 else ()),
            optax.scale_by_adam(),
            optax.scale(-1.0),
        )
        opt_state = opt.init(net_params)

        @jax.jit
        def _step_fn(p, st, d1, d2, lr_t, _):
            loss, grads = jax.value_and_grad(lambda c: energy_bc_loss(c, d1, d2))(p)
            u, ns = opt.update(grads, st, p)
            return optax.apply_updates(p, jax.tree_util.tree_map(lambda x: lr_t * x, u)), ns, loss

    elif kind == "muon":
        leaves, treedef = jax.tree_util.tree_flatten(net_params)
        is_m = [arr.ndim == 2 and min(arr.shape) >= 4 for arr in leaves]
        opt_state = tuple({"B": jnp.zeros_like(a)} if m else {"m": jnp.zeros_like(a), "v": jnp.zeros_like(a)} for a, m in zip(leaves, is_m))

        @jax.jit
        def _step_fn(p, st, d1, d2, lr_t, s1):
            loss, gt = jax.value_and_grad(lambda c: energy_bc_loss(c, d1, d2))(p)
            gt = _global_clip_tree(gt, grad_clip)
            pl, gl = jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(gt)
            bc1, bc2 = 1.0 - (b1 ** s1), 1.0 - (0.999 ** s1)
            npl, nst = [], []
            for w, g, s, um in zip(pl, gl, st, is_m):
                if um:
                    B = 0.95 * s["B"] + g
                    orth = _newton_schulz_5(g + 0.95 * B)
                    npl.append(w - (lr_t * 0.2 * math.sqrt(float(max(w.shape)))) * orth)
                    nst.append({"B": B})
                else:
                    m = b1 * s["m"] + (1.0 - b1) * g
                    v = 0.999 * s["v"] + 0.001 * jnp.square(g)
                    npl.append(w - lr_t * ((m / bc1) / (jnp.sqrt(v / bc2) + eps)))
                    nst.append({"m": m, "v": v})
            return jax.tree_util.tree_unflatten(treedef, npl), tuple(nst), loss

    elif kind == "soap":
        leaves, treedef = jax.tree_util.tree_flatten(net_params)
        pe = 1e-6
        opt_state = tuple(
            {"m": jnp.zeros_like(a), "v": jnp.zeros_like(a), "L": pe * jnp.eye(a.shape[0], dtype=jnp.float64), "R": pe * jnp.eye(a.shape[1], dtype=jnp.float64), "QL": jnp.eye(a.shape[0], dtype=jnp.float64), "QR": jnp.eye(a.shape[1], dtype=jnp.float64)}
            if a.ndim == 2 else {"m": jnp.zeros_like(a), "v": jnp.zeros_like(a)}
            for a in leaves
        )

        def _eigh_s(m):
            _, v = jnp.linalg.eigh(0.5 * (m + m.T) + pe * jnp.eye(m.shape[0], dtype=jnp.float64))
            return v

        @jax.jit
        def _step_fn(p, st, d1, d2, lr_t, s1):
            loss, gt = jax.value_and_grad(lambda c: energy_bc_loss(c, d1, d2))(p)
            gt = _global_clip_tree(gt, grad_clip)
            pl, gl = jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(gt)
            bc1, bc2 = 1.0 - (b1 ** s1), 1.0 - (0.99 ** s1)
            do_eig = (s1 % 25) == 1
            npl, nst = [], []
            for w, g, s in zip(pl, gl, st):
                m = b1 * s["m"] + (1.0 - b1) * g
                if w.ndim == 2:
                    md, nd = w.shape
                    L = 0.99 * s["L"] + 0.01 * (g @ g.T) if md > 1 else s["L"]
                    R = 0.99 * s["R"] + 0.01 * (g.T @ g) if nd > 1 else s["R"]
                    QL, QR = jax.lax.cond(
                        do_eig,
                        lambda a: (_eigh_s(a[0]) if md > 1 else jnp.eye(1, dtype=jnp.float64), _eigh_s(a[1]) if nd > 1 else jnp.eye(1, dtype=jnp.float64)),
                        lambda a: (a[2], a[3]),
                        (L, R, s["QL"], s["QR"]),
                    )
                    gr, mr = (QL.T @ g) @ QR, (QL.T @ m) @ QR
                    vr = 0.99 * s["v"] + 0.01 * jnp.square(gr)
                    upd = (QL @ ((mr / bc1) / (jnp.sqrt(vr / bc2) + eps))) @ QR.T
                    npl.append(w - lr_t * upd)
                    nst.append({"m": m, "v": vr, "L": L, "R": R, "QL": QL, "QR": QR})
                else:
                    v = 0.99 * s["v"] + 0.01 * jnp.square(g)
                    npl.append(w - lr_t * ((m / bc1) / (jnp.sqrt(v / bc2) + eps)))
                    nst.append({"m": m, "v": v})
            return jax.tree_util.tree_unflatten(treedef, npl), tuple(nst), loss
    else:
        raise ValueError(kind)

    lr, min_lr, total_steps, write_step, sample_step = float(params["lr"]), float(params["min_lr"]), int(params["trainStep"]), int(params["writeStep"]), int(params["sampleStep"])
    log_path, best_path, last_path = os.path.join(outdir, f"lossData_{kind}.txt"), os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()
    vk1, vk2, tk = jax.random.split(rng_key, 3)
    val_data = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192))
    val_bdry = ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    d1, d2, key = resample(tk)
    best_err = float("inf")
    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, 5000, 0.5, "cosine", total_steps, min_lr), dtype=jnp.float64)
        net_params, opt_state, la = _step_fn(net_params, opt_state, d1, d2, lr_t, jnp.asarray(step + 1, dtype=jnp.int64))
        if (step + 1) % write_step == 0:
            best_err = _save_cl_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, eval_err, eval_bc_u)
        if (step + 1) % sample_step == 0:
            d1, d2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished...")
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_cl_snr_lap(ops, net_params, rng_key, params, outdir) -> dict:
    kind = "adp_snr_lap"
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    regimes = _build_gated_regimes(specs)
    M = len(regimes)
    unit_opt = _make_per_unit_adam_no_clip(params)
    unit_states = tuple(unit_opt.init(_get_at(net_params, pth)) for pth in paths)
    energy_bc_loss, layer_stack = ops["energy_bc_loss"], ops["layer_stack"]
    grad_clip = float(params.get("grad_clip", 1.0))

    def _multi_set(p, ap, vs):
        cur = p
        for pt, v in zip(ap, vs):
            cur = _set_at(cur, pt, v)
        return cur

    def _mk_kernel(active_indices):
        ap = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, states, d1, d2, lr_t):
            av = tuple(_get_at(p, pt) for pt in ap)
            lv, gv = jax.value_and_grad(lambda vs: energy_bc_loss(_multi_set(p, ap, vs), d1, d2))(av)
            gc = _clip_grad_tuple(gv, grad_clip)
            ns = list(states)
            for pos, pt in enumerate(ap):
                uid = active_indices[pos]
                u, st = unit_opt.update(gc[pos], ns[uid], av[pos])
                ns[uid] = st
                p = _set_at(p, pt, optax.apply_updates(av[pos], jax.tree_util.tree_map(lambda x: lr_t * x, u)))
            return p, tuple(ns), lv, gv

        return _k

    kernels = [_mk_kernel(ri) for _, ri in regimes]

    @jax.jit
    def _probe(p, xi, xb):
        laps = jax.vmap(lambda pt: jnp.trace(jax.hessian(lambda q: layer_stack(p, q))(pt), axis1=2, axis2=3))(xi)
        return jnp.sqrt(jnp.mean(jnp.square(laps), axis=(0, 2)) + 1e-24), energy_bc_loss(p, xi, xb)

    resample, eval_err, eval_bc_u, _ = _make_clamped_helpers(ops, params)
    log_path, best_path, last_path = os.path.join(outdir, f"lossData_{kind}.txt"), os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    lr, min_lr, total_steps, write_step, sample_step = float(params["lr"]), float(params["min_lr"]), int(params["trainStep"]), int(params["writeStep"]), int(params["sampleStep"])
    vk1, vk2, pk, tk = jax.random.split(rng_key, 4)
    val_data, val_bdry = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192)), ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    pk1, pk2 = jax.random.split(pk, 2)
    probe_xi, probe_xb = ops["samp_int_iid"](pk1, 512), ops["samp_bd_iid"](pk2, 512)
    _, dl_prev = _probe(net_params, probe_xi, probe_xb)
    dl_prev = float(dl_prev)
    d1, d2, key = resample(tk)
    best_err, cur_reg, win_idx = float("inf"), 0, 0
    ema_util, ema_gain, r_cnt, last_win = [0.0] * L, [0.0] * M, [0] * M, [0] * L
    win_grads = []

    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, 5000, 0.5, "cosine", total_steps, min_lr), dtype=jnp.float64)
        net_params, unit_states, la, gv = kernels[cur_reg](net_params, unit_states, d1, d2, lr_t)
        for uid in regimes[cur_reg][1]:
            pass
        if (step % 25) >= 10:
            win_grads.append(tuple(jnp_flat_unit_grad(g) for g in gv))
        if (step + 1) % 25 == 0:
            win_idx += 1
            r_cnt[cur_reg] += 1
            ll, dl_now = _probe(net_params, probe_xi, probe_xb)
            ll_j = jnp.asarray(ll, dtype=jnp.float64)
            sh = ll_j / (jnp.sum(ll_j) + 1e-12)
            ls = [float(sh[i]) for i in range(L - 1)] + [float(jnp.mean(sh))]
            dl_now = float(dl_now)
            gain = max(-0.5, min(1.0, (dl_prev - dl_now) / max(1e-4, abs(dl_prev) + 0.1)))
            ema_gain[cur_reg] = 0.65 * ema_gain[cur_reg] + 0.35 * gain
            dl_prev = dl_now
            for pos, uid in enumerate(regimes[cur_reg][1]):
                sig, noise, fl = jnp_grad_window_stats([wg[pos] for wg in win_grads])
                snr = sig / (noise + 1e-12)
                ema_util[uid] = 0.6 * ema_util[uid] + 0.4 * (math.log1p(snr) * max(0.05, 1.0 - fl) + 0.15 * ls[uid])
                last_win[uid] = win_idx
            win_grads.clear()
            cur_reg = win_idx if win_idx < M else select_ucb_regime(
                ema_gain, last_win, r_cnt, regimes, win_idx,
                coef_gain=0.30, coef_stale=0.025, coef_ucb=0.08, ema_util=ema_util, coef_util=1.0,
            )
        if (step + 1) % write_step == 0:
            best_err = _save_cl_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, eval_err, eval_bc_u)
        if (step + 1) % sample_step == 0:
            d1, d2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished...")

    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_cl_3term_conflict(ops, net_params, rng_key, params, outdir, mode: str) -> dict:
    """3-term ConFIG / PCGrad between (E_int, E_u, E_dn_u) on clamped biharmonic plates."""
    grad_clip = float(params.get("grad_clip", 1.0))
    beta1, beta2 = float(params["beta1"]), float(params["beta2"])
    area, perim = ops["area"], ops["perim"]
    pt_ul, pt_dn, fs, rhs_fn, nrm_fn = ops["point_u_and_laplacian"], ops["point_normal_deriv"], ops["forward_scalar"], ops["rhs_fn"], ops["normal_fn"]
    resample, eval_err, eval_bc_u, _ = _make_clamped_helpers(ops, params)
    theta0, unravel = ravel_pytree(net_params)
    st0 = (jnp.zeros_like(theta0), jnp.zeros_like(theta0))

    @jax.jit
    def _step(p, st, d1, d2, lr_t, s1):
        nb_d2 = nrm_fn(d2)
        li, gi_t = jax.value_and_grad(lambda c: jnp.mean(0.5 * jax.vmap(pt_ul, in_axes=(None, 0))(c, d1)[1] ** 2 - rhs_fn(d1) * jax.vmap(pt_ul, in_axes=(None, 0))(c, d1)[0]) * area)(p)
        lu, gu_t = jax.value_and_grad(lambda c: jnp.mean(jax.vmap(fs, in_axes=(None, 0))(c, d2) ** 2) * beta1 * perim)(p)
        ld, gd_t = jax.value_and_grad(lambda c: jnp.mean(jax.vmap(pt_dn, in_axes=(None, 0, 0))(c, d2, nb_d2) ** 2) * beta2 * perim)(p)

        th, _ = ravel_pytree(p)
        g1, g2, g3 = ravel_pytree(gi_t)[0], ravel_pytree(gu_t)[0], ravel_pytree(gd_t)[0]
        n1, n2, n3 = jnp.linalg.norm(g1) + 1e-12, jnp.linalg.norm(g2) + 1e-12, jnp.linalg.norm(g3) + 1e-12
        cos_iu = jnp.dot(g1, g2) / (n1 * n2)
        cos_id = jnp.dot(g1, g3) / (n1 * n3)
        cos_ud = jnp.dot(g2, g3) / (n2 * n3)
        gs = [g1, g2, g3]

        if mode == "pcgrad_3term":
            projs = []
            for idx_i, gi in enumerate(gs):
                pi = gi
                for idx_j, gj in enumerate(gs):
                    if idx_i != idx_j:
                        denom = jnp.dot(gj, gj) + 1e-12
                        pi = pi - jnp.minimum(0.0, jnp.dot(pi, gj)) / denom * gj
                projs.append(pi)
            g_comb = projs[0] + projs[1] + projs[2]
        elif mode == "config_3term":
            # Unit-normalized average bisector projection with positive alignment scaling
            u_sum = (g1 / n1) + (g2 / n2) + (g3 / n3)
            un = jnp.linalg.norm(u_sum)
            uv = jnp.where(un > 1e-12, u_sum / (un + 1e-12), g1 / n1)
            gtot = g1 + g2 + g3
            g_comb = jnp.maximum(0.0, jnp.dot(gtot, uv)) * uv
        else:
            raise ValueError(mode)

        if grad_clip > 0.0:
            gn = jnp.linalg.norm(g_comb) + 1e-24
            g_comb = g_comb * jnp.minimum(1.0, grad_clip / jnp.maximum(gn, 1e-12))

        m, v = st
        m = 0.90 * m + 0.10 * g_comb
        v = 0.999 * v + 0.001 * jnp.square(g_comb)
        upd = (m / (1.0 - 0.90 ** s1)) / (jnp.sqrt(v / (1.0 - 0.999 ** s1)) + 1e-8)
        return unravel(th - lr_t * upd), (m, v), li + lu + ld, cos_iu, cos_id, cos_ud

    lr, min_lr, total_steps, write_step, sample_step = float(params["lr"]), float(params["min_lr"]), int(params["trainStep"]), int(params["writeStep"]), int(params["sampleStep"])
    log_path, best_path, last_path = os.path.join(outdir, f"lossData_{mode}.txt"), os.path.join(outdir, f"best_model_{mode}.pkl"), os.path.join(outdir, f"last_model_{mode}.pkl")
    open(log_path, "w", encoding="utf-8").close()
    vk1, vk2, tk = jax.random.split(rng_key, 3)
    val_data, val_bdry = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192)), ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    d1, d2, key = resample(tk)
    best_err, ciu_h, cid_h, cud_h = float("inf"), [], [], []
    opt_state = st0
    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, 5000, 0.5, "cosine", total_steps, min_lr), dtype=jnp.float64)
        net_params, opt_state, la, ciu, cid, cud = _step(net_params, opt_state, d1, d2, lr_t, jnp.asarray(step + 1, dtype=jnp.int64))
        if (step + 1) % 50 == 0:
            ciu_h.append(float(ciu)); cid_h.append(float(cid)); cud_h.append(float(cud))
        if (step + 1) % write_step == 0:
            best_err = _save_cl_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, eval_err, eval_bc_u)
        if (step + 1) % sample_step == 0:
            d1, d2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{mode}] {int(round(100.0 * (step + 1) / total_steps))}% cos_iu={float(ciu):.4f} cos_id={float(cid):.4f} cos_ud={float(cud):.4f}")

    save_params(net_params, last_path)
    with open(os.path.join(outdir, f"adaptive_trace_{mode}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "kind": mode,
            "mean_cos_int_u": (sum(ciu_h) / len(ciu_h)) if ciu_h else 0.0,
            "mean_cos_int_dn": (sum(cid_h) / len(cid_h)) if cid_h else 0.0,
            "mean_cos_u_dn": (sum(cud_h) / len(cud_h)) if cud_h else 0.0,
            "tail_cos_int_u": (sum(ciu_h[-20:]) / len(ciu_h[-20:])) if ciu_h else 0.0,
        }, f, indent=2)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_cl_lbfgs(ops, net_params, rng_key, params, outdir) -> dict:
    kind = "lbfgs"
    energy_bc_loss = ops["energy_bc_loss"]
    _, eval_err, eval_bc_u, _ = _make_clamped_helpers(ops, params)
    log_path, best_path, last_path = os.path.join(outdir, f"lossData_{kind}.txt"), os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    vk1, vk2, qk1, qk2 = jax.random.split(rng_key, 4)
    val_data, val_bdry = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192)), ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    fix_xi, fix_xb = ops["samp_int_rq"](qk1, 4096), ops["samp_bd_rq"](qk2, 1024)
    th0, unravel = ravel_pytree(net_params)

    @jax.jit
    def _vg(th):
        return jax.value_and_grad(lambda c: energy_bc_loss(unravel(c), fix_xi, fix_xb))(th)

    st = {"it": 0, "be": float("inf"), "ll": float("nan")}
    write_step = max(1, int(params["writeStep"]))

    def _cb(xk_vec, f_val, nit):
        st["it"] = int(nit)
        st["ll"] = float(f_val)
        st["be"] = _save_cl_log(unravel(xk_vec), val_data, val_bdry, float(f_val), int(nit), st["be"], log_path, best_path, eval_err, eval_bc_u)

    res = pure_jax_lbfgs(
        _vg, th0,
        maxiter=int(params["trainStep"]), maxcor=50,
        ftol=1e-13, gtol=1e-10, callback=_cb, callback_every=write_step,
    )
    fp = unravel(res["x"])
    if int(res["nit"]) % write_step != 0 or int(res["nit"]) == 0:
        st["be"] = _save_cl_log(fp, val_data, val_bdry, float(res["fun"]), max(1, int(res["nit"])), st["be"], log_path, best_path, eval_err, eval_bc_u)
    save_params(fp, last_path)
    return load_params(best_path) if os.path.exists(best_path) else fp


def train_cl_spring_v3(ops, net_params, rng_key, params, outdir) -> dict:
    """Woodbury Subspace SPRING-QMC v3 with exact 3-block Clamped Biharmonic metric & probe-guarded tail."""
    kind = "spring_qmc_v3"
    beta1, beta2, width = float(params["beta1"]), float(params["beta2"]), int(params["width"])
    area, perim = ops["area"], ops["perim"]
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    unit_names = [nm for nm, _ in specs]
    regimes = _build_spring_regimes(ops, specs, width, full_network=False)
    M = len(regimes)
    pt_ul, fs, pt_dn, nrm_fn, ebc = ops["point_u_and_laplacian"], ops["forward_scalar"], ops["point_normal_deriv"], ops["normal_fn"], ops["energy_bc_loss"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    def _mk_kernel(active_indices):
        ap = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, mf, x_i, x_b, g_xi, g_xb, damp, aceil, mu_t, probe_active):
            av = tuple(_get_at(p, pt) for pt in ap)
            pv = tuple(_get_at(mf, pt) for pt in ap)
            th0, unravel = ravel_pytree(av)
            pp, _ = ravel_pytree(pv)
            p_sub, ni, nb = int(th0.shape[0]), int(x_i.shape[0]), int(x_b.shape[0])
            n_tot = ni + 2 * nb
            nb_vec = nrm_fn(x_b)

            def _put(th):
                cur = p
                for pt, v in zip(ap, unravel(th)):
                    cur = _set_at(cur, pt, v)
                return cur

            def _loss(th):
                return ebc(_put(th), x_i, x_b)

            def _gloss(th):
                return ebc(_put(th), g_xi, g_xb)

            lv, g = jax.value_and_grad(_loss)(th0)
            Jl = jax.jacrev(lambda t: jax.vmap(pt_ul, in_axes=(None, 0))(_put(t), x_i)[1])(th0)
            Ju = jax.jacrev(lambda t: jax.vmap(fs, in_axes=(None, 0))(_put(t), x_b))(th0)
            Jd = jax.jacrev(lambda t: jax.vmap(pt_dn, in_axes=(None, 0, 0))(_put(t), x_b, nb_vec))(th0)

            O = jnp.concatenate([
                math.sqrt(area / float(ni)) * Jl,
                math.sqrt(2.0 * beta1 * perim / float(nb)) * Ju,
                math.sqrt(2.0 * beta2 * perim / float(nb)) * Jd,
            ], axis=0)

            reg = damp * jnp.maximum(jnp.sum(jnp.square(O)) / float(p_sub), 1e-6) + 1e-8
            rhs = -g + reg * mu_t * pp
            if p_sub <= n_tot:
                raw_phi = jnp.linalg.solve((O.T @ O) + reg * jnp.eye(p_sub, dtype=jnp.float64), rhs)
            else:
                K = (O @ O.T) + reg * jnp.eye(n_tot, dtype=jnp.float64)
                raw_phi = (rhs - (O.T @ jnp.linalg.solve(K, O @ rhs))) / reg

            raw_phi = jnp.where(jnp.isfinite(raw_phi), raw_phi, 0.0)
            sdir = raw_phi * jnp.minimum(1.0, 5.0 / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(raw_phi)) + 1e-24), 1e-12))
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
    vp_solver = _make_clamped_varpro_solver(ops, beta1, beta2, ridge=1e-8)

    @jax.jit
    def _det_loss(p, xi, xb):
        return ebc(p, xi, xb)

    # Maintain exact power-of-2 N_tot = N_i + 2*N_b (512 or 1024) for K80 float64 cuSOLVER
    en_i, en_b = (256, 128) if width >= 32 else (512, 256)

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

    _, eval_err, eval_bc_u, _ = _make_clamped_helpers(ops, params)
    log_path, best_path, last_path, ema_path = os.path.join(outdir, f"lossData_{kind}.txt"), os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl"), os.path.join(outdir, f"ema_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    total_steps, write_step = int(params["trainStep"]), int(params["writeStep"])
    vk1, vk2, pk, gk, tk, vpk = jax.random.split(rng_key, 6)
    val_data = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192))
    val_bdry = ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    pk1, pk2 = jax.random.split(pk, 2)
    probe_xi, probe_xb = ops["samp_int_rq"](pk1, 1024), ops["samp_bd_rq"](pk2, 512)
    gk1, gk2 = jax.random.split(gk, 2)
    guard_xi, guard_xb = ops["samp_int_rq"](gk1, 1024), ops["samp_bd_rq"](gk2, 512)

    svp_e = _make_safe_varpro(vp_solver, _det_loss, _vsamp, probe_xi, probe_xb, require_basin=False, blend_alpha=1.0)
    svp_t = _make_safe_varpro(vp_solver, _det_loss, _vsamp, guard_xi, guard_xb, require_basin=False, blend_alpha=0.5)
    vp_att, vp_acc = 1, 0
    net_params, vpk, dl_prev, ok = svp_e(net_params, vpk)
    vp_acc += int(ok)

    d1, d2, key = _esamp(tk)
    mf = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_err, damp, ema_params = float("inf"), 1e-3, None
    ema_gain, r_cnt, last_win = [0.0] * M, [0] * M, [0] * L
    cur_reg, win_idx = 0, 0
    tail_start, taper_start, ema_start = int(0.60 * total_steps), int(0.85 * total_steps), int(0.80 * total_steps)

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        aceil = 0.03 + 0.5 * 0.97 * (1.0 + math.cos(math.pi * prog))
        is_tail = step >= tail_start
        mu_cur = 0.80 * (1.0 - 0.5 * (step - taper_start) / float(max(1, total_steps - 1 - taper_start))) if step >= taper_start else 0.80
        net_params, mf, la, aa = kernels[cur_reg](net_params, mf, d1, d2, guard_xi, guard_xb, jnp.asarray(damp), jnp.asarray(aceil), jnp.asarray(mu_cur), jnp.asarray(is_tail, dtype=jnp.bool_))
        al = float(aa)
        if al >= 0.45 * aceil:
            damp = max(1e-5, damp * 0.85)
        elif al <= 0.01:
            damp = min(10.0, damp * (1.5 if is_tail else 2.5))
        if ((step + 1) % 5 == 0) or (step + 1 == total_steps):
            vp_att += 1
            net_params, vpk, _, ok = (svp_t if is_tail else svp_e)(net_params, vpk)
            vp_acc += int(ok)
        if (step + 1) % 10 == 0:
            win_idx += 1
            r_cnt[cur_reg] += 1
            for uid in regimes[cur_reg][1]:
                last_win[uid] = win_idx
            dl_now = float(_det_loss(net_params, probe_xi, probe_xb))
            gain = max(-0.5, min(1.0, (dl_prev - dl_now) / max(1e-4, abs(dl_prev) + 0.1)))
            ema_gain[cur_reg] = 0.65 * ema_gain[cur_reg] + 0.35 * gain
            dl_prev = dl_now
            cur_reg = win_idx if win_idx < M else select_ucb_regime(ema_gain, last_win, r_cnt, regimes, win_idx)
        if step >= ema_start:
            ema_params = net_params if ema_params is None else _ema(ema_params, net_params)
        if (step + 1) % write_step == 0:
            best_err = _save_cl_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, eval_err, eval_bc_u)
        if (step + 1) % 3 == 0:
            d1, d2, key = _esamp(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% regime={regimes[cur_reg][0]} damp={damp:.2e} alpha={al:.3f} VP={vp_acc}/{vp_att}")

    net_params, vpk, _, _ = svp_t(net_params, vpk)
    if ema_params is not None:
        ema_params, vpk, _, _ = svp_t(ema_params, vpk)
        save_params(ema_params, ema_path)
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def run_one(args):
    if args.verify_only:
        res = verify_clamped_math()
        fl = compute_clamped_disk_floor(args.beta1, args.beta2)
        print("MATH_VERIFY_OK", json.dumps({"checks": res, "floor": fl}))
        return

    os.makedirs(args.output_dir, exist_ok=True)
    kind, arch, seed = args.script, args.arch, int(args.seed)
    n_hidden = int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks)
    rng_key = jax.random.PRNGKey(seed)
    ik, pk, tk, ek = jax.random.split(rng_key, 4)
    ek1, ek2 = jax.random.split(ek, 2)

    params = {
        "problem": args.problem, "arch": arch, "radius": 1.0, "d": 2, "dd": 1,
        "bodyBatch": int(args.body_batch), "bdryBatch": int(args.bdry_batch),
        "lr": float(args.lr), "preLr": 0.01, "width": int(args.width),
        "nBlocks": int(args.n_blocks), "nHidden": n_hidden, "depth": n_hidden,
        "activation": args.activation, "numQuad": int(args.num_quad),
        "beta1": float(args.beta1), "beta2": float(args.beta2),
        "writeStep": int(args.write_step), "sampleStep": int(args.sample_step),
        "min_lr": float(args.min_lr), "preStep": int(args.prestep),
        "trainStep": int(args.train_step), "grad_clip": float(args.grad_clip),
    }

    ops = make_clamped_ops(args.problem, arch, get_act_ext(args.activation), float(args.beta1), float(args.beta2))
    net_params = ops["init_fn"](ik, params)
    vmon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = clamped_pretrain(ops, net_params, pk, params, os.path.join(args.output_dir, f"pretrain_lossData_{kind}.txt"))
    pre_sec = time.time() - t0

    tvmon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    if kind == "spring_qmc_v3":
        best_params = train_cl_spring_v3(ops, net_params, tk, params, args.output_dir)
    elif kind == "adp_snr_lap":
        best_params = train_cl_snr_lap(ops, net_params, tk, params, args.output_dir)
    elif kind == "lbfgs":
        best_params = train_cl_lbfgs(ops, net_params, tk, params, args.output_dir)
    elif kind in ("config_3term", "pcgrad_3term"):
        best_params = train_cl_3term_conflict(ops, net_params, tk, params, args.output_dir, mode=kind)
    else:
        best_params = train_cl_first_order(ops, net_params, tk, params, args.output_dir, kind=kind)
    train_sec = time.time() - t1
    train_vram = tvmon.stop()

    _, eval_err, eval_bc_u, eval_bc_dn = _make_clamped_helpers(ops, params)
    nq = int(params["numQuad"])
    ev_xi = ops["samp_int_iid"](ek1, nq)
    ev_xb = ops["samp_bd_iid"](ek2, min(nq, 10000))
    err, bu, bdn = float(eval_err(best_params, ev_xi)), float(eval_bc_u(best_params, ev_xb)), float(eval_bc_dn(best_params, ev_xb))

    lp = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
    last_params = load_params(lp) if os.path.exists(lp) else best_params
    err_last, bu_last, bdn_last = float(eval_err(last_params, ev_xi)), float(eval_bc_u(last_params, ev_xb)), float(eval_bc_dn(last_params, ev_xb))

    ep = os.path.join(args.output_dir, f"ema_model_{kind}.pkl")
    ema_params = load_params(ep) if os.path.exists(ep) else None
    ema_err = float(eval_err(ema_params, ev_xi)) if ema_params is not None else None

    s_ni, s_nb = (16384, 4096) if nq >= 16384 else (1024, 1024)
    sk1, sk2 = jax.random.split(jax.random.PRNGKey(seed + 99991), 2)
    vp_s = _make_clamped_varpro_solver(ops, float(args.beta1), float(args.beta2), ridge=1e-8)
    lls_best, H_b = vp_s(best_params, ops["samp_int_iid"](sk1, s_ni), ops["samp_bd_iid"](sk2, s_nb))
    lls_last, _ = vp_s(last_params, ops["samp_int_iid"](sk1, s_ni), ops["samp_bd_iid"](sk2, s_nb))
    lls_err_best, lls_err_last = float(eval_err(lls_best, ev_xi)), float(eval_err(lls_last, ev_xi))
    hb_j = jnp.asarray(H_b, dtype=jnp.float64)
    cond_b = jnp_cond(hb_j) if bool(jnp.all(jnp.isfinite(hb_j))) else float("inf")

    peak_vram = vmon.stop()
    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    loss_txt = os.path.join(args.output_dir, f"lossData_{kind}.txt")
    bve, fl = summarize_loss_file(loss_txt)

    tag = args.tag or kind
    metrics = {
        "pde": args.problem, "arch": arch, "tag": tag, "kind": kind, "seed": seed,
        "width": int(args.width), "n_blocks": int(args.n_blocks), "n_hidden": n_hidden,
        "beta1": float(args.beta1), "beta2": float(args.beta2), "penalty": float(args.beta1),
        "lr": float(args.lr), "train_steps": int(args.train_step), "pretrain_sec": pre_sec,
        "train_sec": train_sec, "ms_per_step": 1000.0 * train_sec / max(1, int(args.train_step)),
        "test_error": err, "ln_test_error": math.log(max(err, 1e-15)), "best_val_error": bve,
        "test_bdry_loss": bu, "test_bdry_dn_loss": bdn,
        "test_error_last": err_last, "test_bdry_loss_last": bu_last, "test_bdry_dn_loss_last": bdn_last,
        "ema_test_error": ema_err, "final_loss": fl,
        "lls_test_error_best": lls_err_best, "lls_test_error_last": lls_err_last, "lls_cond_best": cond_b,
        "peak_vram_mib": peak_vram, "train_peak_vram_mib": train_vram, "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{tag}] TestErr={err:.6e} | Last={err_last:.6e} | bdry_u={bu:.2e} bdry_dn={bdn:.2e} | Time={train_sec:.2f}s | VRAM={peak_vram:.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--problem", choices=["clamped_disk", "clamped_square"], default="clamped_disk")
    p.add_argument("--arch", choices=["plain_mlp", "resnet"], default="plain_mlp")
    p.add_argument("--script", choices=["spring_qmc_v3", "ad", "adp_snr_lap", "muon", "soap", "lbfgs", "config_3term", "pcgrad_3term"], default="spring_qmc_v3")
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", default=".")
    p.add_argument("--activation", default="tanh")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--beta1", type=float, default=10000.0)
    p.add_argument("--beta2", type=float, default=1000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=2000)
    p.add_argument("--write-step", type=int, default=50)
    p.add_argument("--sample-step", type=int, default=10)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--n-hidden", type=int, default=None)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    run_one(p.parse_args())


if __name__ == "__main__":
    main()
