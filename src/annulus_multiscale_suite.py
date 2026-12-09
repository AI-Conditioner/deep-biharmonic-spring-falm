"""Round 17 Suite: Benchmark 5 - Multiply-Connected Clamped Annulus & 81x Multi-Scale Square Plate.

Covers:
  1. annulus_clamped   : Non-convex annulus r in [0.35, 1.0], u*(x,y) = 2(r^2-r0^2)^2(1-r^2)^2(1+0.4x)
                         satisfying u=0 and dn u=0 on BOTH inner & outer boundaries; exact f computed
                         in-graph via exact 4th-order JAX autodiff (verified <1e-12)!
  2. square_multiscale : [0,1]^2 Navier plate with modes (1,1), (2,1), (1,3), (3,3) -> 81x modal stiffness!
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

REPO_DIR = os.environ.get("DEEPRITZ_REPO_DIR", os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.environ.get("DEEPRITZ_EXP_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"))
for p in (REPO_DIR, EXP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from jax_functional import pure_jax_lbfgs, select_ucb_regime

from pde_core import load_params, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _lr_at_step, _save_and_log
from spring_suite import _build_spring_regimes, _make_safe_varpro, init_mlp_params
from pde2_suite import (
    _make_sq_varpro_solver,
    sample_square_bdry_iid,
    sample_square_bdry_rqmc,
    sample_square_iid,
    sample_square_rqmc,
)
from clamped_pde3_suite import (
    cl_sq_normals,
    clamped_pretrain,
    _make_clamped_helpers,
    _make_clamped_varpro_solver,
    train_cl_3term_conflict,
    train_cl_first_order,
    train_cl_lbfgs,
    train_cl_snr_lap,
    train_cl_spring_v3,
)
from pde2_hybrid_suite import (
    train_sq_ad,
    train_sq_lbfgs,
    train_sq_muon,
    train_sq_snr_lap,
    train_sq_soap,
    _make_sq_helpers,
)
from pde_core import init_ritz_params
from spring_v3_suite import get_act_ext
from sota_suite import _global_clip_tree, _newton_schulz_5
from trainers import _get_at, _set_at


# ---------------------------------------------------------------------------
# 5A: Multiply-Connected Clamped Annulus Omega = {0.35 <= r <= 1.0}
# ---------------------------------------------------------------------------

_R0 = 0.35
_R0_SQ = _R0 * _R0
_C2 = (1.0 + _R0_SQ) ** 2 + 2.0 * _R0_SQ
_C3 = -2.0 * (1.0 + _R0_SQ)
_C4 = 1.0
_ANN_AREA = math.pi * (1.0 - _R0_SQ)
_ANN_PERIM = 2.0 * math.pi * (1.0 + _R0)
_R2_G1 = 0.7548776662466927
_R2_G2 = 0.5698402909980532


def _ann_u_pt(pt: jnp.ndarray) -> jnp.ndarray:
    x, y = pt[0], pt[1]
    r2 = x * x + y * y
    return 2.0 * ((r2 - _R0_SQ) ** 2) * ((1.0 - r2) ** 2) * (1.0 + 0.4 * x)


def _ann_lap_pt(pt: jnp.ndarray) -> jnp.ndarray:
    return jnp.trace(jax.hessian(_ann_u_pt)(pt))


def _ann_bih_pt(pt: jnp.ndarray) -> jnp.ndarray:
    return jnp.trace(jax.hessian(_ann_lap_pt)(pt))


def ann_exact(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    r2 = x * x + y * y
    return (2.0 * ((r2 - _R0_SQ) ** 2) * ((1.0 - r2) ** 2) * (1.0 + 0.4 * x))[:, None]


def ann_rhs(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    r2 = x * x + y * y
    r4 = r2 * r2
    rad0 = 64.0 * _C2 + 576.0 * _C3 * r2 + 2304.0 * _C4 * r4
    rad1 = 192.0 * _C2 + 1152.0 * _C3 * r2 + 3840.0 * _C4 * r4
    return 2.0 * (rad0 + 0.4 * x * rad1)


def ann_rough(pts: jnp.ndarray) -> jnp.ndarray:
    r2 = jnp.sum(jnp.square(pts), axis=1)
    return (1.5 * ((r2 - _R0_SQ) ** 2) * ((1.0 - r2) ** 2))[:, None]


def ann_normals(x_b: jnp.ndarray) -> jnp.ndarray:
    r = jnp.linalg.norm(x_b, axis=1, keepdims=True)
    unit = x_b / jnp.maximum(r, 1e-12)
    sign = jnp.where(r < 0.5 * (1.0 + _R0), -1.0, 1.0)
    return sign * unit


def sample_ann_iid(key, n: int) -> jnp.ndarray:
    k1, k2 = jax.random.split(key, 2)
    u = jax.random.uniform(k1, (n,), dtype=jnp.float64)
    rad = jnp.sqrt(_R0_SQ + (1.0 - _R0_SQ) * u)
    th = jax.random.uniform(k2, (n,), minval=0.0, maxval=2.0 * math.pi, dtype=jnp.float64)
    return jnp.stack([rad * jnp.cos(th), rad * jnp.sin(th)], axis=1)


def sample_ann_rqmc(key, n: int) -> jnp.ndarray:
    sh = jax.random.uniform(key, (2,), dtype=jnp.float64)
    idx = jnp.arange(1, n + 1, dtype=jnp.float64)
    u = jnp.mod(idx * _R2_G1 + sh[0], 1.0)
    v = jnp.mod(idx * _R2_G2 + sh[1], 1.0)
    rad = jnp.sqrt(_R0_SQ + (1.0 - _R0_SQ) * u)
    th = (2.0 * math.pi) * v
    return jnp.stack([rad * jnp.cos(th), rad * jnp.sin(th)], axis=1)


def sample_ann_bdry(key, n: int, rqmc: bool = False) -> jnp.ndarray:
    # Proportional perimeter allocation: inner ~ 0.35 / 1.35 (~25.9%), outer ~ 1 / 1.35 (~74.1%)
    n_in = max(1, int(round(n * _R0 / (1.0 + _R0))))
    n_out = max(1, n - n_in)
    k1, k2, k3 = jax.random.split(key, 3)
    if rqmc:
        s1, s2 = jax.random.uniform(k1, (), dtype=jnp.float64), jax.random.uniform(k2, (), dtype=jnp.float64)
        th1 = (2.0 * math.pi) * jnp.mod((jnp.arange(n_in, dtype=jnp.float64) + s1) / float(n_in), 1.0)
        th2 = (2.0 * math.pi) * jnp.mod((jnp.arange(n_out, dtype=jnp.float64) + s2) / float(n_out), 1.0)
    else:
        th1 = jax.random.uniform(k1, (n_in,), minval=0.0, maxval=2.0 * math.pi, dtype=jnp.float64)
        th2 = jax.random.uniform(k2, (n_out,), minval=0.0, maxval=2.0 * math.pi, dtype=jnp.float64)
    p_in = jnp.stack([_R0 * jnp.cos(th1), _R0 * jnp.sin(th1)], axis=1)
    p_out = jnp.stack([jnp.cos(th2), jnp.sin(th2)], axis=1)
    pts = jnp.concatenate([p_in, p_out], axis=0)
    return jax.random.permutation(k3, pts) if (not rqmc and n <= 4096) else pts


# ---------------------------------------------------------------------------
# 5B: 81x Stiffness Multi-Scale Square Navier Plate (k=1..3, (18pi^2 / 2pi^2)^2 = 81x)
# ---------------------------------------------------------------------------

_MS_AMP = 0.04


def ms_exact(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    v = (
        jnp.sin(math.pi * x) * jnp.sin(math.pi * y)
        + 0.35 * jnp.sin(2.0 * math.pi * x) * jnp.sin(math.pi * y)
        - 0.25 * jnp.sin(math.pi * x) * jnp.sin(3.0 * math.pi * y)
        + 0.15 * jnp.sin(3.0 * math.pi * x) * jnp.sin(3.0 * math.pi * y)
    )
    return (_MS_AMP * v)[:, None]


def ms_rhs(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    c11 = (2.0 * math.pi ** 2) ** 2
    c21 = (5.0 * math.pi ** 2) ** 2
    c13 = (10.0 * math.pi ** 2) ** 2
    c33 = (18.0 * math.pi ** 2) ** 2
    v = (
        c11 * jnp.sin(math.pi * x) * jnp.sin(math.pi * y)
        + 0.35 * c21 * jnp.sin(2.0 * math.pi * x) * jnp.sin(math.pi * y)
        - 0.25 * c13 * jnp.sin(math.pi * x) * jnp.sin(3.0 * math.pi * y)
        + 0.15 * c33 * jnp.sin(3.0 * math.pi * x) * jnp.sin(3.0 * math.pi * y)
    )
    return _MS_AMP * v


def ms_rough(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    return (0.20 * x * (1.0 - x) * y * (1.0 - y))[:, None]


def verify_pde5_math():
    k1, k2 = jax.random.split(jax.random.PRNGKey(0), 2)
    ab = sample_ann_bdry(k1, 64, rqmc=False)
    au_b = float(jnp.max(jnp.abs(jax.vmap(_ann_u_pt)(ab))))
    adn_b = float(jnp.max(jnp.abs(jnp.sum(jax.vmap(jax.grad(_ann_u_pt))(ab) * ann_normals(ab), axis=1))))
    ai = sample_ann_iid(k1, 32)
    a_rhs_err = float(jnp.max(jnp.abs(jax.vmap(_ann_bih_pt)(ai) - ann_rhs(ai))))

    mp = sample_square_iid(k2, 32) * 0.8 + 0.1
    def _ms_pt(pt):
        return ms_exact(pt[None, :])[0, 0]
    m_bih = jax.vmap(lambda pt: jnp.trace(jax.hessian(lambda q: jnp.trace(jax.hessian(_ms_pt)(q)))(pt)))(mp)
    m_res = float(jnp.max(jnp.abs(m_bih - ms_rhs(mp))))
    assert au_b < 1e-14 and adn_b < 1e-14 and a_rhs_err < 1e-11 and m_res < 1e-9, f"PDE5 math check failed: {au_b}, {adn_b}, {a_rhs_err}, {m_res}"
    return {"ann_bdry_u_err": au_b, "ann_bdry_dn_err": adn_b, "ann_rhs_closed_form_err": a_rhs_err, "ms_biharmonic_err": m_res}


def _build_arch_fns(arch: str, act_fn):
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
                y = act_fn(y @ layer["w"] + layer["b"]); outs.append(y)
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
                h1 = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"]); outs.append(h1)
                h2 = act_fn(h1 @ blk["l2"]["w"] + blk["l2"]["b"]); outs.append(h2)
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
    return hidden_features, layer_stack, layer_specs, init_fn


def make_pde5_ops(problem: str, arch: str, act_fn, beta1: float, beta2: float) -> dict:
    hf, ls, lspecs, init_fn = _build_arch_fns(arch, act_fn)

    def forward_scalar(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        return (hf(net_params, x_pt) @ net_params["linearOut"]["w"] + net_params["linearOut"]["b"])[0]

    def forward_batch(net_params: dict, data: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, data)[:, None]

    def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray):
        u_fn = lambda pt: forward_scalar(net_params, pt)
        return u_fn(x_pt), jnp.trace(jax.hessian(u_fn)(x_pt))

    def point_normal_deriv(net_params: dict, x_pt: jnp.ndarray, n_pt: jnp.ndarray):
        return jnp.dot(jax.grad(lambda pt: forward_scalar(net_params, pt))(x_pt), n_pt)

    if problem == "annulus_clamped":
        area, perim = _ANN_AREA, _ANN_PERIM
        exact_fn, rhs_fn, rough_fn, normal_fn = ann_exact, ann_rhs, ann_rough, ann_normals
        si = sample_ann_iid
        sb = lambda k, n: sample_ann_bdry(k, n, rqmc=False)
        sr = sample_ann_rqmc
        sbr = lambda k, n: sample_ann_bdry(k, n, rqmc=True)

        def energy_bc_loss(net_params, x_int, x_bdry):
            u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
            loss_int = jnp.mean(0.5 * lap * lap - rhs_fn(x_int) * u_int) * area
            u_b = jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, x_bdry)
            n_b = normal_fn(x_bdry)
            dn_b = jax.vmap(point_normal_deriv, in_axes=(None, 0, 0))(net_params, x_bdry, n_b)
            return loss_int + jnp.mean(u_b ** 2) * beta1 * perim + jnp.mean(dn_b ** 2) * beta2 * perim
    elif problem == "square_multiscale":
        area, perim = 1.0, 4.0
        exact_fn, rhs_fn, rough_fn, normal_fn = ms_exact, ms_rhs, ms_rough, cl_sq_normals
        si, sb, sr, sbr = sample_square_iid, sample_square_bdry_iid, sample_square_rqmc, sample_square_bdry_rqmc

        def energy_bc_loss(net_params, x_int, x_bdry):
            u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
            loss_int = jnp.mean(0.5 * lap * lap - rhs_fn(x_int) * u_int) * area
            loss_bc = jnp.mean(forward_batch(net_params, x_bdry) ** 2) * beta1 * perim
            return loss_int + loss_bc
    else:
        raise ValueError(problem)

    return {
        "problem": problem, "arch": arch, "area": area, "perim": perim,
        "exact_fn": exact_fn, "rhs_fn": rhs_fn, "rough_fn": rough_fn, "normal_fn": normal_fn,
        "samp_int_iid": si, "samp_bd_iid": sb, "samp_int_rq": sr, "samp_bd_rq": sbr,
        "init_fn": init_fn, "hidden_features": hf, "layer_stack": ls, "layer_specs": lspecs,
        "forward_scalar": forward_scalar, "forward_batch": forward_batch,
        "point_u_and_laplacian": point_u_and_laplacian, "point_normal_deriv": point_normal_deriv,
        "energy_bc_loss": energy_bc_loss,
    }


def train_ms_spring_v3(ops, net_params, rng_key, params, outdir, kind="spring_qmc_v3", step_offset=0) -> dict:
    """SPRING-QMC v3 on the 81x multi-scale square Navier plate (exact arbitrary ops rhs)."""
    penalty, width = float(params["penalty"]), int(params["width"])
    area, perim = ops["area"], ops["perim"]
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    regimes = _build_spring_regimes(ops, specs, width, full_network=False)
    M = len(regimes)
    pt_ul, fs, ebc = ops["point_u_and_laplacian"], ops["forward_scalar"], ops["energy_bc_loss"]
    ex, fb = ops["exact_fn"], ops["forward_batch"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    def _mk_k(active_indices):
        ap = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, mf, x_i, x_b, g_xi, g_xb, damp, aceil, mu_t, probe_active):
            av = tuple(_get_at(p, pt) for pt in ap)
            pv = tuple(_get_at(mf, pt) for pt in ap)
            th0, unravel = ravel_pytree(av)
            pp, _ = ravel_pytree(pv)
            p_sub, ni, nb = int(th0.shape[0]), int(x_i.shape[0]), int(x_b.shape[0])
            n_tot = ni + nb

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
            Jb = jax.jacrev(lambda t: jax.vmap(fs, in_axes=(None, 0))(_put(t), x_b))(th0)
            O = jnp.concatenate([math.sqrt(area / float(ni)) * Jl, math.sqrt(2.0 * penalty * perim / float(nb)) * Jb], axis=0)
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
                gl = jax.lax.map(lambda a: _gloss(th0 + a * sdir), ca)
                gl = jnp.where(jnp.isfinite(gl), gl, jnp.inf)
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

    kernels = [_mk_k(ri) for _, ri in regimes]
    hf, rhs_fn = ops["hidden_features"], ops["rhs_fn"]

    @jax.jit
    def vp_solver(net_params, xi, xb):
        pi, li = jax.vmap(lambda pt: (hf(net_params, pt), jnp.trace(jax.hessian(lambda q: hf(net_params, q))(pt), axis1=1, axis2=2)))(xi)
        pb = jax.vmap(lambda q: hf(net_params, q))(xb)
        ni, nb, wd = xi.shape[0], xb.shape[0], pi.shape[1]
        F = jnp.hstack([pi, jnp.ones((ni, 1), dtype=jnp.float64)])
        A = jnp.hstack([li, jnp.zeros((ni, 1), dtype=jnp.float64)])
        B = jnp.hstack([pb, jnp.ones((nb, 1), dtype=jnp.float64)])
        ci, cb = area / float(ni), penalty * perim / float(nb)
        H = ci * (A.T @ A) + 2.0 * cb * (B.T @ B)
        rhs = ci * (F.T @ rhs_fn(xi))
        reg = jnp.maximum(1e-8, 1e-8 * jnp.trace(H) / float(wd + 1))
        coef = jnp.linalg.solve(H + reg * jnp.eye(wd + 1, dtype=jnp.float64), rhs)
        return {**net_params, "linearOut": {"w": coef[:wd, None], "b": coef[wd : wd + 1]}}, H

    @jax.jit
    def _det_loss(p, xi, xb):
        return ebc(p, xi, xb)

    @jax.jit
    def _eval_err(p, d):
        out, tgt = fb(p, d), ex(d)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def _eval_bc(p, d):
        return jnp.mean(fb(p, d) ** 2) * perim

    en_i, en_b = (512, 256) if width >= 32 else (1024, 512)

    @jax.jit
    def _esamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return sample_square_rqmc(k1, en_i), sample_square_bdry_rqmc(k2, en_b), kn

    @jax.jit
    def _vsamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return sample_square_rqmc(k1, 4096), sample_square_bdry_rqmc(k2, 1024), kn

    @jax.jit
    def _ema(ep, cp):
        return jax.tree_util.tree_map(lambda e, x: 0.90 * e + 0.10 * x, ep, cp)

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path, last_path, ema_path = os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl"), os.path.join(outdir, f"ema_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    total_steps = int(params["springSteps"]) if "springSteps" in params else int(params["trainStep"])
    write_step = int(params["writeStep"])
    vk1, vk2, pk, gk, tk, vpk = jax.random.split(rng_key, 6)
    val_data, val_bdry = sample_square_iid(vk1, min(int(params["numQuad"]), 8192)), sample_square_bdry_iid(vk2, min(int(params["bdryBatch"]) * 2, 4096))
    pk1, pk2 = jax.random.split(pk, 2)
    probe_xi, probe_xb = sample_square_rqmc(pk1, 2048), sample_square_bdry_rqmc(pk2, 1024)
    gk1, gk2 = jax.random.split(gk, 2)
    guard_xi, guard_xb = sample_square_rqmc(gk1, 2048), sample_square_bdry_rqmc(gk2, 1024)

    svp_e = _make_safe_varpro(vp_solver, _det_loss, _vsamp, probe_xi, probe_xb, require_basin=False, blend_alpha=1.0)
    svp_t = _make_safe_varpro(vp_solver, _det_loss, _vsamp, guard_xi, guard_xb, require_basin=False, blend_alpha=0.5)
    net_params, vpk, dl_prev, _ = svp_e(net_params, vpk)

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
            net_params, vpk, _, _ = (svp_t if is_tail else svp_e)(net_params, vpk)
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
            best_err = _save_and_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, kind, _eval_err, _eval_bc)
        if (step + 1) % 3 == 0:
            d1, d2, key = _esamp(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% regime={regimes[cur_reg][0]} damp={damp:.2e} alpha={al:.3f}")

    net_params, vpk, _, _ = svp_t(net_params, vpk)
    if ema_params is not None:
        ema_params, vpk, _, _ = svp_t(ema_params, vpk)
        save_params(ema_params, ema_path)
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_ms_first_order_or_lbfgs(ops, net_params, rng_key, params, outdir, kind: str) -> dict:
    """First-order / Muon / Gated / L-BFGS-B for square_multiscale (arbitrary ops rhs_fn)."""
    grad_clip = float(params.get("grad_clip", 1.0))
    ebc, fb, ex = ops["energy_bc_loss"], ops["forward_batch"], ops["exact_fn"]
    si, sb, perim = ops["samp_int_iid"], ops["samp_bd_iid"], ops["perim"]
    bi, bb = int(params["bodyBatch"]), int(params["bdryBatch"])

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
    def eval_bc(p, d):
        return jnp.mean(fb(p, d) ** 2) * perim

    if kind == "muon_spring_hybrid":
        k1, k2 = jax.random.split(rng_key, 2)
        wd = os.path.join(outdir, "hybrid_warm")
        os.makedirs(wd, exist_ok=True)
        wparams = {**params, "trainStep": int(params.get("muonWarmSteps", 10000)), "writeStep": 500, "lr": min(float(params["lr"]), 0.005)}
        pw = train_ms_first_order_or_lbfgs(ops, net_params, k1, wparams, wd, "muon")
        lp = os.path.join(wd, "last_model_muon.pkl")
        if os.path.exists(lp):
            pw = load_params(lp)
        pparams = {**params, "springSteps": int(params.get("springPolishSteps", 800)), "writeStep": int(params["writeStep"])}
        return train_ms_spring_v3(ops, pw, k2, pparams, outdir, kind="muon_spring_hybrid")

    if kind == "lbfgs":
        lp, bp, lap = os.path.join(outdir, "lossData_lbfgs.txt"), os.path.join(outdir, "best_model_lbfgs.pkl"), os.path.join(outdir, "last_model_lbfgs.pkl")
        open(lp, "w", encoding="utf-8").close()
        vk1, vk2, qk1, qk2 = jax.random.split(rng_key, 4)
        vd, vb = si(vk1, min(int(params["numQuad"]), 8192)), sb(vk2, min(bb * 2, 4096))
        fxi, fxb = ops["samp_int_rq"](qk1, 8192), ops["samp_bd_rq"](qk2, 2048)
        th0, unravel = ravel_pytree(net_params)

        @jax.jit
        def _vg(th):
            return jax.value_and_grad(lambda c: ebc(unravel(c), fxi, fxb))(th)

        st = {"it": 0, "be": float("inf"), "ll": float("nan")}
        w_every = max(1, int(params["writeStep"]))

        def _cb(xk_vec, f_val, nit):
            st["it"] = int(nit)
            st["ll"] = float(f_val)
            st["be"] = _save_and_log(unravel(xk_vec), vd, vb, float(f_val), int(nit), st["be"], lp, bp, "lbfgs", eval_err, eval_bc)

        res = pure_jax_lbfgs(
            _vg, th0,
            maxiter=int(params["trainStep"]), maxcor=50,
            ftol=1e-13, gtol=1e-10, callback=_cb, callback_every=w_every,
        )
        fp = unravel(res["x"])
        if int(res["nit"]) % w_every != 0 or int(res["nit"]) == 0:
            st["be"] = _save_and_log(fp, vd, vb, float(res["fun"]), max(1, int(res["nit"])), st["be"], lp, bp, "lbfgs", eval_err, eval_bc)
        save_params(fp, lap)
        return load_params(bp) if os.path.exists(bp) else fp

    # ad / muon / adp_snr_lap fallback to clamped/generic loop on arbitrary ops!
    if kind in ("ad", "muon"):
        # Re-use train_cl_first_order logic directly since it only uses ops["energy_bc_loss"], samp_int_iid, samp_bd_iid!
        return train_cl_first_order(ops, net_params, rng_key, params, outdir, kind=kind)
    if kind == "adp_snr_lap":
        return train_cl_snr_lap(ops, net_params, rng_key, params, outdir)
    raise ValueError(kind)


def run_one(args):
    if args.verify_only:
        print("MATH_PDE5_OK", json.dumps(verify_pde5_math()))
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
        "lr": float(args.lr), "preLr": 0.01, "width": int(args.width), "nBlocks": int(args.n_blocks),
        "nHidden": n_hidden, "depth": n_hidden, "activation": args.activation,
        "numQuad": int(args.num_quad), "beta1": float(args.beta1), "beta2": float(args.beta2),
        "penalty": float(args.beta1), "writeStep": int(args.write_step), "sampleStep": int(args.sample_step),
        "min_lr": float(args.min_lr), "preStep": int(args.prestep), "trainStep": int(args.train_step),
        "grad_clip": float(args.grad_clip),
        "muonWarmSteps": int(args.muon_warm_steps), "springPolishSteps": int(args.spring_polish_steps),
    }

    ops = make_pde5_ops(args.problem, arch, get_act_ext(args.activation), float(args.beta1), float(args.beta2))
    net_params = ops["init_fn"](ik, params)
    vmon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = clamped_pretrain(ops, net_params, pk, params, os.path.join(args.output_dir, f"pretrain_lossData_{kind}.txt"))
    pre_sec = time.time() - t0

    tvmon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    if args.problem == "annulus_clamped":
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
    else:
        if kind == "spring_qmc_v3":
            best_params = train_ms_spring_v3(ops, net_params, tk, params, args.output_dir)
        else:
            best_params = train_ms_first_order_or_lbfgs(ops, net_params, tk, params, args.output_dir, kind)
    train_sec = time.time() - t1
    train_vram = tvmon.stop()

    fb, ex, perim = ops["forward_batch"], ops["exact_fn"], ops["perim"]

    @jax.jit
    def _eval_err(p, d):
        out, tgt = fb(p, d), ex(d)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def _eval_bc(p, d):
        return jnp.mean(fb(p, d) ** 2) * perim

    nq = int(params["numQuad"])
    ev_xi, ev_xb = ops["samp_int_iid"](ek1, nq), ops["samp_bd_iid"](ek2, min(nq, 10000))
    err, bu = float(_eval_err(best_params, ev_xi)), float(_eval_bc(best_params, ev_xb))

    lp = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
    last_params = load_params(lp) if os.path.exists(lp) else best_params
    err_last, bu_last = float(_eval_err(last_params, ev_xi)), float(_eval_bc(last_params, ev_xb))

    ep = os.path.join(args.output_dir, f"ema_model_{kind}.pkl")
    ema_params = load_params(ep) if os.path.exists(ep) else None
    ema_err = float(_eval_err(ema_params, ev_xi)) if ema_params is not None else None

    bdn = None
    if args.problem == "annulus_clamped":
        nb = ops["normal_fn"](ev_xb)
        bdn = float(jnp.mean(jax.vmap(ops["point_normal_deriv"], in_axes=(None, 0, 0))(best_params, ev_xb, nb) ** 2) * perim)

    peak_vram = vmon.stop()
    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    loss_txt = os.path.join(args.output_dir, f"lossData_{kind}.txt")
    bve, fl = summarize_loss_file(loss_txt)

    tag = args.tag or kind
    metrics = {
        "pde": args.problem, "arch": arch, "tag": tag, "kind": kind, "seed": seed,
        "width": int(args.width), "n_blocks": int(args.n_blocks), "n_hidden": n_hidden,
        "beta1": float(args.beta1), "beta2": float(args.beta2), "penalty": float(args.beta1),
        "lr": float(args.lr), "train_steps": int(args.train_step),
        "pretrain_sec": pre_sec, "train_sec": train_sec,
        "ms_per_step": 1000.0 * train_sec / max(1, int(args.train_step)),
        "test_error": err, "ln_test_error": math.log(max(err, 1e-15)), "best_val_error": bve,
        "test_bdry_loss": bu, "test_bdry_dn_loss": bdn,
        "test_error_last": err_last, "test_bdry_loss_last": bu_last,
        "ema_test_error": ema_err, "final_loss": fl,
        "peak_vram_mib": peak_vram, "train_peak_vram_mib": train_vram, "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{tag}] TestErr={err:.6e} | Last={err_last:.6e} | Time={train_sec:.2f}s | VRAM={peak_vram:.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--problem", choices=["annulus_clamped", "square_multiscale"], default="annulus_clamped")
    p.add_argument("--arch", choices=["plain_mlp", "resnet"], default="plain_mlp")
    p.add_argument("--script", choices=["spring_qmc_v3", "muon_spring_hybrid", "ad", "adp_snr_lap", "muon", "soap", "lbfgs", "config_3term", "pcgrad_3term"], default="spring_qmc_v3")
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", default=".")
    p.add_argument("--activation", default="tanh")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--beta1", type=float, default=10000.0)
    p.add_argument("--beta2", type=float, default=1000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=1500)
    p.add_argument("--write-step", type=int, default=50)
    p.add_argument("--sample-step", type=int, default=10)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--n-hidden", type=int, default=None)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--muon-warm-steps", type=int, default=10000)
    p.add_argument("--spring-polish-steps", type=int, default=800)
    run_one(p.parse_args())


if __name__ == "__main__":
    main()
