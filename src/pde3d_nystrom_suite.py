"""Round 15 Suite: Benchmark 4 - 3D Biharmonic PDEs (Ball & Cube) + Nystrom-Woodbury Scaling.

Covers:
  1. ball_3d : 3D Radial Navier Ball B_1(0) in R^3, f=1, exact u*(r)=(1-r^2)(7-3r^2)/360
  2. cube_3d : 3D Non-Radial Multi-Mode Navier Cube [0,1]^3 with anisotropic modal stiffness

Supports Subspace Woodbury SPRING-QMC v3 (exact & Randomized Nystrom-Woodbury rank r),
Gated SNR+Lap, Muon, L-BFGS-B, ConFIG, and standard AD baselines.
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

from jax_functional import jnp_cond, jnp_trapz, pure_jax_lbfgs, select_ucb_regime

from pde_core import _init_linear, init_ritz_params, load_params, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _get_at, _lr_at_step, _set_at
from adaptive_trainers import _clip_grad_tuple, _make_per_unit_adam_no_clip
from spring_suite import _build_gated_regimes, _build_spring_regimes, _make_safe_varpro, init_mlp_params
from sota_suite import _global_clip_tree, _newton_schulz_5
from spring_v3_suite import _solve_nystrom_woodbury, get_act_ext


# ---------------------------------------------------------------------------
# 3D Samplers (IID & Cranley-Patterson R3 / Fibonacci RQMC)
# ---------------------------------------------------------------------------

_R3_G = 1.2207440846057595
_R3_A1 = 1.0 / _R3_G
_R3_A2 = 1.0 / (_R3_G ** 2)
_R3_A3 = 1.0 / (_R3_G ** 3)
_R2_G1 = 0.7548776662466927
_R2_G2 = 0.5698402909980532


def sample_ball3d_iid(key, n: int) -> jnp.ndarray:
    k1, k2 = jax.random.split(key, 2)
    u = jax.random.normal(k1, (n, 3), dtype=jnp.float64)
    u = u / jnp.maximum(jnp.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    rad = jax.random.uniform(k2, (n, 1), dtype=jnp.float64) ** (1.0 / 3.0)
    return u * rad


def sample_sphere3d_iid(key, n: int) -> jnp.ndarray:
    u = jax.random.normal(key, (n, 3), dtype=jnp.float64)
    return u / jnp.maximum(jnp.linalg.norm(u, axis=1, keepdims=True), 1e-12)


def sample_ball3d_rqmc(key, n: int) -> jnp.ndarray:
    sh = jax.random.uniform(key, (3,), dtype=jnp.float64)
    idx = jnp.arange(1, n + 1, dtype=jnp.float64)
    u1 = jnp.mod(idx * _R3_A1 + sh[0], 1.0)
    u2 = jnp.mod(idx * _R3_A2 + sh[1], 1.0)
    u3 = jnp.mod(idx * _R3_A3 + sh[2], 1.0)
    rad = jnp.maximum(u1, 1e-12) ** (1.0 / 3.0)
    z = 1.0 - 2.0 * u2
    r_xy = jnp.sqrt(jnp.maximum(0.0, 1.0 - z * z))
    phi = (2.0 * math.pi) * u3
    return jnp.stack([rad * r_xy * jnp.cos(phi), rad * r_xy * jnp.sin(phi), rad * z], axis=1)


def sample_sphere3d_rqmc(key, n: int) -> jnp.ndarray:
    k1, k2 = jax.random.split(key, 2)
    sh = jax.random.uniform(k1, (2,), dtype=jnp.float64)
    idx = jnp.arange(1, n + 1, dtype=jnp.float64)
    z = 1.0 - 2.0 * jnp.mod(idx * _R2_G1 + sh[0], 1.0)
    phi = (2.0 * math.pi) * jnp.mod(idx * _R2_G2 + sh[1], 1.0)
    r_xy = jnp.sqrt(jnp.maximum(0.0, 1.0 - z * z))
    pts = jnp.stack([r_xy * jnp.cos(phi), r_xy * jnp.sin(phi), z], axis=1)
    q_mat, _ = jnp.linalg.qr(jax.random.normal(k2, (3, 3), dtype=jnp.float64))
    return pts @ q_mat


def sample_cube3d_iid(key, n: int) -> jnp.ndarray:
    return jax.random.uniform(key, (n, 3), dtype=jnp.float64)


def sample_cube3d_bdry_iid(key, n: int) -> jnp.ndarray:
    n_f = max(1, n // 6)
    rem = n - 6 * n_f
    keys = jax.random.split(key, 7)
    faces = []
    for fidx in range(6):
        cnt = n_f + (rem if fidx == 0 else 0)
        uv = jax.random.uniform(keys[fidx], (cnt, 2), dtype=jnp.float64)
        axis = fidx // 2
        val = float(fidx % 2)
        c0 = jnp.full((cnt,), val, dtype=jnp.float64)
        if axis == 0:
            faces.append(jnp.stack([c0, uv[:, 0], uv[:, 1]], axis=1))
        elif axis == 1:
            faces.append(jnp.stack([uv[:, 0], c0, uv[:, 1]], axis=1))
        else:
            faces.append(jnp.stack([uv[:, 0], uv[:, 1], c0], axis=1))
    pts = jnp.concatenate(faces, axis=0)
    return jax.random.permutation(keys[6], pts) if n <= 4096 else pts


def sample_cube3d_rqmc(key, n: int) -> jnp.ndarray:
    sh = jax.random.uniform(key, (3,), dtype=jnp.float64)
    idx = jnp.arange(1, n + 1, dtype=jnp.float64)
    return jnp.stack([
        jnp.mod(idx * _R3_A1 + sh[0], 1.0),
        jnp.mod(idx * _R3_A2 + sh[1], 1.0),
        jnp.mod(idx * _R3_A3 + sh[2], 1.0),
    ], axis=1)


def sample_cube3d_bdry_rqmc(key, n: int) -> jnp.ndarray:
    n_f = max(1, n // 6)
    rem = n - 6 * n_f
    keys = jax.random.split(key, 6)
    faces = []
    for fidx in range(6):
        cnt = n_f + (rem if fidx == 0 else 0)
        sh = jax.random.uniform(keys[fidx], (2,), dtype=jnp.float64)
        idx = jnp.arange(1, cnt + 1, dtype=jnp.float64)
        u = jnp.mod(idx * _R2_G1 + sh[0], 1.0)
        v = jnp.mod(idx * _R2_G2 + sh[1], 1.0)
        axis = fidx // 2
        val = float(fidx % 2)
        c0 = jnp.full((cnt,), val, dtype=jnp.float64)
        if axis == 0:
            faces.append(jnp.stack([c0, u, v], axis=1))
        elif axis == 1:
            faces.append(jnp.stack([u, c0, v], axis=1))
        else:
            faces.append(jnp.stack([u, v, c0], axis=1))
    return jnp.concatenate(faces, axis=0)


# ---------------------------------------------------------------------------
# 3D Exact Analytical Solutions & RHS
# ---------------------------------------------------------------------------

def ball3d_exact(pts: jnp.ndarray) -> jnp.ndarray:
    r2 = jnp.sum(jnp.square(pts), axis=1)
    return (((1.0 - r2) * (7.0 - 3.0 * r2)) / 360.0)[:, None]


def ball3d_rhs(pts: jnp.ndarray) -> jnp.ndarray:
    return jnp.ones((pts.shape[0],), dtype=jnp.float64)


def ball3d_rough(pts: jnp.ndarray) -> jnp.ndarray:
    r2 = jnp.sum(jnp.square(pts), axis=1)
    return ((1.0 - r2) / 50.0)[:, None]


_CUBE_AMP = 0.05


def cube3d_exact(pts: jnp.ndarray) -> jnp.ndarray:
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    val = (
        jnp.sin(math.pi * x) * jnp.sin(math.pi * y) * jnp.sin(math.pi * z)
        + 0.35 * jnp.sin(2.0 * math.pi * x) * jnp.sin(math.pi * y) * jnp.sin(math.pi * z)
        - 0.25 * jnp.sin(math.pi * x) * jnp.sin(2.0 * math.pi * y) * jnp.sin(math.pi * z)
    )
    return (_CUBE_AMP * val)[:, None]


def cube3d_rhs(pts: jnp.ndarray) -> jnp.ndarray:
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    c1 = (3.0 * (math.pi ** 2)) ** 2
    c2 = (6.0 * (math.pi ** 2)) ** 2
    val = (
        c1 * jnp.sin(math.pi * x) * jnp.sin(math.pi * y) * jnp.sin(math.pi * z)
        + 0.35 * c2 * jnp.sin(2.0 * math.pi * x) * jnp.sin(math.pi * y) * jnp.sin(math.pi * z)
        - 0.25 * c2 * jnp.sin(math.pi * x) * jnp.sin(2.0 * math.pi * y) * jnp.sin(math.pi * z)
    )
    return _CUBE_AMP * val


def cube3d_rough(pts: jnp.ndarray) -> jnp.ndarray:
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    return (3.0 * x * (1.0 - x) * y * (1.0 - y) * z * (1.0 - z))[:, None]


def verify_3d_math():
    def _ub(pt):
        r2 = jnp.sum(pt * pt)
        return ((1.0 - r2) * (7.0 - 3.0 * r2)) / 360.0

    def _uc(pt):
        x, y, z = pt[0], pt[1], pt[2]
        return _CUBE_AMP * (
            jnp.sin(math.pi * x) * jnp.sin(math.pi * y) * jnp.sin(math.pi * z)
            + 0.35 * jnp.sin(2.0 * math.pi * x) * jnp.sin(math.pi * y) * jnp.sin(math.pi * z)
            - 0.25 * jnp.sin(math.pi * x) * jnp.sin(2.0 * math.pi * y) * jnp.sin(math.pi * z)
        )

    def _bih(fn):
        def _lap(pt):
            return jnp.trace(jax.hessian(fn)(pt))
        return lambda pt: jnp.trace(jax.hessian(_lap)(pt))

    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
    bp = sample_ball3d_iid(k1, 32) * 0.85
    bres = float(jnp.max(jnp.abs(jax.vmap(_bih(_ub))(bp) - 1.0)))
    cp = sample_cube3d_iid(k2, 32) * 0.8 + 0.1
    cres = float(jnp.max(jnp.abs(jax.vmap(_bih(_uc))(cp) - cube3d_rhs(cp))))
    sb = sample_sphere3d_iid(k3, 32)
    blap = float(jnp.max(jnp.abs(jax.vmap(lambda pt: jnp.trace(jax.hessian(_ub)(pt)))(sb))))
    assert bres < 1e-12 and blap < 1e-12 and cres < 1e-10, f"3D math check failed: {bres}, {blap}, {cres}"
    # Also compute analytical ball3d penalty floor at beta=1e4
    rho = jnp.linspace(0.0, 1.0, 100000, dtype=jnp.float64)
    w3 = 4.0 * math.pi * jnp.square(rho)
    ustar = (1.0 - jnp.square(rho)) * (7.0 - 3.0 * jnp.square(rho)) / 360.0
    l2_u = math.sqrt(float(jnp_trapz(w3 * jnp.square(ustar), rho)))
    floor_10k = math.sqrt((4.0 * math.pi / 3.0)) * (1.0 / (6.0 * 10000.0)) / l2_u
    return {"ball_biharmonic_err": bres, "ball_lap_bc_err": blap, "cube_biharmonic_err": cres, "ball_u_l2": l2_u, "ball_floor_10k": floor_10k}


def make_3d_ops(problem: str, arch: str, act_fn, penalty: float) -> dict:
    if problem == "ball_3d":
        area = (4.0 * math.pi) / 3.0
        perim = 4.0 * math.pi
        exact_fn, rhs_fn, rough_fn = ball3d_exact, ball3d_rhs, ball3d_rough
        si, sb, sr, sbr = sample_ball3d_iid, sample_sphere3d_iid, sample_ball3d_rqmc, sample_sphere3d_rqmc
    elif problem == "cube_3d":
        area, perim = 1.0, 6.0
        exact_fn, rhs_fn, rough_fn = cube3d_exact, cube3d_rhs, cube3d_rough
        si, sb, sr, sbr = sample_cube3d_iid, sample_cube3d_bdry_iid, sample_cube3d_rqmc, sample_cube3d_bdry_rqmc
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

    def forward_scalar(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        return (hidden_features(net_params, x_pt) @ net_params["linearOut"]["w"] + net_params["linearOut"]["b"])[0]

    def forward_batch(net_params: dict, data: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, data)[:, None]

    def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray):
        u_fn = lambda pt: forward_scalar(net_params, pt)
        return u_fn(x_pt), jnp.trace(jax.hessian(u_fn)(x_pt))

    def energy_bc_loss(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray) -> jnp.ndarray:
        u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
        loss_int = jnp.mean(0.5 * lap * lap - rhs_fn(x_int) * u_int) * area
        loss_bc = jnp.mean(forward_batch(net_params, x_bdry) ** 2) * penalty * perim
        return loss_int + loss_bc

    return {
        "problem": problem, "arch": arch, "area": area, "perim": perim,
        "exact_fn": exact_fn, "rhs_fn": rhs_fn, "rough_fn": rough_fn,
        "samp_int_iid": si, "samp_bd_iid": sb, "samp_int_rq": sr, "samp_bd_rq": sbr,
        "init_fn": init_fn, "hidden_features": hidden_features, "layer_stack": layer_stack,
        "layer_specs": layer_specs, "forward_scalar": forward_scalar, "forward_batch": forward_batch,
        "point_u_and_laplacian": point_u_and_laplacian, "energy_bc_loss": energy_bc_loss,
    }


def _make_3d_helpers(ops, params):
    si, sb, fb, ex, perim = ops["samp_int_iid"], ops["samp_bd_iid"], ops["forward_batch"], ops["exact_fn"], ops["perim"]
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

    return resample, eval_err, eval_bc


def _save_3d_log(p, vd, vb, lv, step, be, lp, bp, ee, eb):
    err, berr = float(ee(p, vd)), float(eb(p, vb))
    with open(lp, "a", encoding="utf-8") as f:
        f.write(f"{step} {lv} {err} {berr}\n")
    if math.isfinite(err) and err < be:
        be = err
        save_params(p, bp)
    return be


def pretrain_3d(ops, net_params, rng_key, params, log_path):
    pre_step = int(params.get("preStep", 0))
    open(log_path, "w", encoding="utf-8").close()
    if pre_step <= 0:
        return net_params
    opt = optax.adam(learning_rate=0.01)
    st = opt.init(net_params)
    fb, rfn, si, area, bb = ops["forward_batch"], ops["rough_fn"], ops["samp_int_iid"], ops["area"], int(params["bodyBatch"])

    @jax.jit
    def _pstep(p, s, k):
        k, sk = jax.random.split(k)
        x = si(sk, bb)
        l, g = jax.value_and_grad(lambda c: jnp.mean((fb(c, x) - rfn(x)) ** 2) * area)(p)
        u, ns = opt.update(g, s, p)
        return optax.apply_updates(p, u), ns, k, l

    k = rng_key
    for _ in range(pre_step):
        net_params, st, k, _ = _pstep(net_params, st, k)
    return net_params


def _make_3d_varpro_solver(ops, penalty: float, ridge: float = 1e-8):
    hf, rhs_fn, area, perim = ops["hidden_features"], ops["rhs_fn"], ops["area"], ops["perim"]

    @jax.jit
    def _solve(net_params, xi, xb):
        phi_i, lap_i = jax.vmap(lambda pt: (hf(net_params, pt), jnp.trace(jax.hessian(lambda q: hf(net_params, q))(pt), axis1=1, axis2=2)))(xi)
        phi_b = jax.vmap(lambda q: hf(net_params, q))(xb)
        ni, nb, wd = xi.shape[0], xb.shape[0], phi_i.shape[1]
        F = jnp.hstack([phi_i, jnp.ones((ni, 1), dtype=jnp.float64)])
        A = jnp.hstack([lap_i, jnp.zeros((ni, 1), dtype=jnp.float64)])
        B = jnp.hstack([phi_b, jnp.ones((nb, 1), dtype=jnp.float64)])
        c_i, c_b = area / float(ni), penalty * perim / float(nb)
        H = c_i * (A.T @ A) + 2.0 * c_b * (B.T @ B)
        rhs = c_i * (F.T @ rhs_fn(xi))
        reg = jnp.maximum(ridge, ridge * jnp.trace(H) / float(wd + 1))
        coef = jnp.linalg.solve(H + reg * jnp.eye(wd + 1, dtype=jnp.float64), rhs)
        return {**net_params, "linearOut": {"w": coef[:wd, None], "b": coef[wd : wd + 1]}}, H

    return _solve


def train_3d_spring_v3(ops, net_params, rng_key, params, outdir, nystrom_rank: int, engd_ni: int, engd_nb: int) -> dict:
    kind = f"nystrom_r{nystrom_rank}" if nystrom_rank > 0 else "spring_qmc_v3"
    penalty, width = float(params["penalty"]), int(params["width"])
    area, perim = ops["area"], ops["perim"]
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    regimes = _build_spring_regimes(ops, specs, width, full_network=False)
    M = len(regimes)
    pt_ul, fs, ebc = ops["point_u_and_laplacian"], ops["forward_scalar"], ops["energy_bc_loss"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    def _mk_kernel(active_indices):
        ap = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, mf, x_i, x_b, g_xi, g_xb, damp, aceil, mu_t, probe_active, sk_key):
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
            if ni > 256 and (ni % 256) == 0:
                x_chunks = x_i.reshape((ni // 256, 256, 3))
                Jl = jax.lax.map(
                    lambda xc: jax.jacrev(lambda t: jax.vmap(pt_ul, in_axes=(None, 0))(_put(t), xc)[1])(th0),
                    x_chunks,
                ).reshape((ni, p_sub))
            else:
                Jl = jax.jacrev(lambda t: jax.vmap(pt_ul, in_axes=(None, 0))(_put(t), x_i)[1])(th0)
            Jb = jax.jacrev(lambda t: jax.vmap(fs, in_axes=(None, 0))(_put(t), x_b))(th0)
            O = jnp.concatenate([math.sqrt(area / float(ni)) * Jl, math.sqrt(2.0 * penalty * perim / float(nb)) * Jb], axis=0)

            reg = damp * jnp.maximum(jnp.sum(jnp.square(O)) / float(p_sub), 1e-6) + 1e-8
            rhs = -g + reg * mu_t * pp
            if nystrom_rank > 0 and min(p_sub, n_tot) > nystrom_rank:
                raw_phi = _solve_nystrom_woodbury(O, rhs, reg, sk_key, nystrom_rank)
            elif p_sub <= n_tot:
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

    kernels = [_mk_kernel(ri) for _, ri in regimes]
    vp_solver = _make_3d_varpro_solver(ops, penalty, ridge=1e-8)

    @jax.jit
    def _det_loss(p, xi, xb):
        return ebc(p, xi, xb)

    @jax.jit
    def _esamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, engd_ni), ops["samp_bd_rq"](k2, engd_nb), kn

    @jax.jit
    def _vsamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, 2048), ops["samp_bd_rq"](k2, 512), kn

    @jax.jit
    def _ema(ep, cp):
        return jax.tree_util.tree_map(lambda e, x: 0.90 * e + 0.10 * x, ep, cp)

    _, eval_err, eval_bc = _make_3d_helpers(ops, params)
    log_path, best_path, last_path, ema_path = os.path.join(outdir, f"lossData_{kind}.txt"), os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl"), os.path.join(outdir, f"ema_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    total_steps, write_step = int(params["trainStep"]), int(params["writeStep"])
    vk1, vk2, pk, gk, tk, vpk, skk = jax.random.split(rng_key, 7)
    val_data, val_bdry = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192)), ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    pk1, pk2 = jax.random.split(pk, 2)
    probe_xi, probe_xb = ops["samp_int_rq"](pk1, 1024), ops["samp_bd_rq"](pk2, 512)
    gk1, gk2 = jax.random.split(gk, 2)
    guard_xi, guard_xb = ops["samp_int_rq"](gk1, 1024), ops["samp_bd_rq"](gk2, 512)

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
        skk, sk_step = jax.random.split(skk)
        net_params, mf, la, aa = kernels[cur_reg](net_params, mf, d1, d2, guard_xi, guard_xb, jnp.asarray(damp), jnp.asarray(aceil), jnp.asarray(mu_cur), jnp.asarray(is_tail, dtype=jnp.bool_), sk_step)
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
            best_err = _save_3d_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, eval_err, eval_bc)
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


def train_3d_baseline(ops, net_params, rng_key, params, outdir, kind: str) -> dict:
    grad_clip = float(params.get("grad_clip", 1.0))
    ebc = ops["energy_bc_loss"]
    resample, eval_err, eval_bc = _make_3d_helpers(ops, params)
    b1, b2, eps = 0.90, 0.999, 1e-8
    log_path, best_path, last_path = os.path.join(outdir, f"lossData_{kind}.txt"), os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    if kind == "lbfgs":
        vk1, vk2, qk1, qk2 = jax.random.split(rng_key, 4)
        val_data, val_bdry = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192)), ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
        fxi, fxb = ops["samp_int_rq"](qk1, 4096), ops["samp_bd_rq"](qk2, 1024)
        th0, unravel = ravel_pytree(net_params)

        @jax.jit
        def _vg(th):
            return jax.value_and_grad(lambda c: ebc(unravel(c), fxi, fxb))(th)

        st = {"it": 0, "be": float("inf"), "ll": float("nan")}
        w_every = max(1, int(params["writeStep"]))

        def _cb(xk_vec, f_val, nit):
            st["it"] = int(nit)
            st["ll"] = float(f_val)
            st["be"] = _save_3d_log(unravel(xk_vec), val_data, val_bdry, float(f_val), int(nit), st["be"], log_path, best_path, eval_err, eval_bc)

        res = pure_jax_lbfgs(
            _vg, th0,
            maxiter=int(params["trainStep"]), maxcor=50,
            ftol=1e-13, gtol=1e-10, callback=_cb, callback_every=w_every,
        )
        fp = unravel(res["x"])
        if int(res["nit"]) % w_every != 0 or int(res["nit"]) == 0:
            st["be"] = _save_3d_log(fp, val_data, val_bdry, float(res["fun"]), max(1, int(res["nit"])), st["be"], log_path, best_path, eval_err, eval_bc)
        save_params(fp, last_path)
        return load_params(best_path) if os.path.exists(best_path) else fp

    if kind == "config":
        pt_ul, fs, rhs_fn, area, perim, penalty = ops["point_u_and_laplacian"], ops["forward_scalar"], ops["rhs_fn"], ops["area"], ops["perim"], float(params["penalty"])
        th0, unravel = ravel_pytree(net_params)
        opt_state = (jnp.zeros_like(th0), jnp.zeros_like(th0))

        @jax.jit
        def _step_fn(p, st, d1, d2, lr_t, s1):
            li, git = jax.value_and_grad(lambda c: jnp.mean(0.5 * jax.vmap(pt_ul, in_axes=(None, 0))(c, d1)[1] ** 2 - rhs_fn(d1) * jax.vmap(pt_ul, in_axes=(None, 0))(c, d1)[0]) * area)(p)
            lb, gbt = jax.value_and_grad(lambda c: jnp.mean(jax.vmap(fs, in_axes=(None, 0))(c, d2) ** 2) * penalty * perim)(p)
            th = ravel_pytree(p)[0]
            gi, gb = ravel_pytree(git)[0], ravel_pytree(gbt)[0]
            ni, nb = jnp.linalg.norm(gi) + 1e-12, jnp.linalg.norm(gb) + 1e-12
            cos = jnp.dot(gi, gb) / (ni * nb)
            bis = (gi / ni) + (gb / nb)
            bn = jnp.linalg.norm(bis)
            uv = jnp.where(bn > 1e-12, bis / (bn + 1e-12), gi / ni)
            gc = jnp.where(cos < 0.0, jnp.maximum(0.0, jnp.dot(gi + gb, uv)) * uv, gi + gb)
            if grad_clip > 0:
                gc = gc * jnp.minimum(1.0, grad_clip / jnp.maximum(jnp.linalg.norm(gc) + 1e-24, 1e-12))
            m, v = st
            m = 0.9 * m + 0.1 * gc; v = 0.999 * v + 0.001 * jnp.square(gc)
            upd = (m / (1.0 - 0.9 ** s1)) / (jnp.sqrt(v / (1.0 - 0.999 ** s1)) + 1e-8)
            return unravel(th - lr_t * upd), (m, v), li + lb
    elif kind == "muon":
        leaves, treedef = jax.tree_util.tree_flatten(net_params)
        is_m = [a.ndim == 2 and min(a.shape) >= 4 for a in leaves]
        opt_state = tuple({"B": jnp.zeros_like(a)} if m else {"m": jnp.zeros_like(a), "v": jnp.zeros_like(a)} for a, m in zip(leaves, is_m))

        @jax.jit
        def _step_fn(p, st, d1, d2, lr_t, s1):
            loss, gt = jax.value_and_grad(lambda c: ebc(c, d1, d2))(p)
            gt = _global_clip_tree(gt, grad_clip)
            pl, gl = jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(gt)
            bc1, bc2 = 1.0 - (b1 ** s1), 1.0 - (b2 ** s1)
            npl, nst = [], []
            for w, g, s, um in zip(pl, gl, st, is_m):
                if um:
                    B = 0.95 * s["B"] + g
                    npl.append(w - (lr_t * 0.2 * math.sqrt(float(max(w.shape)))) * _newton_schulz_5(g + 0.95 * B))
                    nst.append({"B": B})
                else:
                    m = b1 * s["m"] + 0.1 * g; v = b2 * s["v"] + 0.001 * jnp.square(g)
                    npl.append(w - lr_t * ((m / bc1) / (jnp.sqrt(v / bc2) + eps)))
                    nst.append({"m": m, "v": v})
            return jax.tree_util.tree_unflatten(treedef, npl), tuple(nst), loss
    elif kind == "ad":
        opt = optax.chain(*((optax.clip_by_global_norm(grad_clip),) if grad_clip > 0 else ()), optax.scale_by_adam(), optax.scale(-1.0))
        opt_state = opt.init(net_params)

        @jax.jit
        def _step_fn(p, st, d1, d2, lr_t, _):
            l, g = jax.value_and_grad(lambda c: ebc(c, d1, d2))(p)
            u, ns = opt.update(g, st, p)
            return optax.apply_updates(p, jax.tree_util.tree_map(lambda x: lr_t * x, u)), ns, l
    else:
        raise ValueError(kind)

    lr, min_lr, total_steps, write_step, sample_step = float(params["lr"]), float(params["min_lr"]), int(params["trainStep"]), int(params["writeStep"]), int(params["sampleStep"])
    vk1, vk2, tk = jax.random.split(rng_key, 3)
    val_data, val_bdry = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192)), ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    d1, d2, key = resample(tk)
    best_err = float("inf")
    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, 5000, 0.5, "cosine", total_steps, min_lr), dtype=jnp.float64)
        net_params, opt_state, la = _step_fn(net_params, opt_state, d1, d2, lr_t, jnp.asarray(step + 1, dtype=jnp.int64))
        if (step + 1) % write_step == 0:
            best_err = _save_3d_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, eval_err, eval_bc)
        if (step + 1) % sample_step == 0:
            d1, d2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished...")
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def run_one(args):
    if args.verify_only:
        print("MATH_3D_OK", json.dumps(verify_3d_math()))
        return

    os.makedirs(args.output_dir, exist_ok=True)
    kind, arch, seed = args.script, args.arch, int(args.seed)
    n_hidden = int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks)
    rng_key = jax.random.PRNGKey(seed)
    ik, pk, tk, ek = jax.random.split(rng_key, 4)
    ek1, ek2 = jax.random.split(ek, 2)

    params = {
        "problem": args.problem, "arch": arch, "d": 3, "dd": 1,
        "bodyBatch": int(args.body_batch), "bdryBatch": int(args.bdry_batch),
        "lr": float(args.lr), "width": int(args.width), "nBlocks": int(args.n_blocks),
        "nHidden": n_hidden, "depth": n_hidden, "activation": args.activation,
        "numQuad": int(args.num_quad), "penalty": float(args.penalty),
        "writeStep": int(args.write_step), "sampleStep": int(args.sample_step),
        "min_lr": float(args.min_lr), "preStep": int(args.prestep),
        "trainStep": int(args.train_step), "grad_clip": float(args.grad_clip),
    }

    ops = make_3d_ops(args.problem, arch, get_act_ext(args.activation), float(args.penalty))
    net_params = ops["init_fn"](ik, params)
    vmon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = pretrain_3d(ops, net_params, pk, params, os.path.join(args.output_dir, f"pretrain_lossData_{kind}.txt"))
    pre_sec = time.time() - t0

    tvmon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    if kind in ("spring_qmc_v3", "nystrom_spring"):
        r_nys = int(args.nystrom_rank) if kind == "nystrom_spring" else 0
        best_params = train_3d_spring_v3(ops, net_params, tk, params, args.output_dir, r_nys, int(args.engd_ni), int(args.engd_nb))
        file_kind = f"nystrom_r{r_nys}" if r_nys > 0 else "spring_qmc_v3"
    else:
        best_params = train_3d_baseline(ops, net_params, tk, params, args.output_dir, kind)
        file_kind = kind
    train_sec = time.time() - t1
    train_vram = tvmon.stop()

    _, eval_err, eval_bc = _make_3d_helpers(ops, params)
    nq = int(params["numQuad"])
    ev_xi, ev_xb = ops["samp_int_iid"](ek1, nq), ops["samp_bd_iid"](ek2, min(nq, 10000))
    err, bu = float(eval_err(best_params, ev_xi)), float(eval_bc(best_params, ev_xb))

    lp = os.path.join(args.output_dir, f"last_model_{file_kind}.pkl")
    last_params = load_params(lp) if os.path.exists(lp) else best_params
    err_last, bu_last = float(eval_err(last_params, ev_xi)), float(eval_bc(last_params, ev_xb))

    ep = os.path.join(args.output_dir, f"ema_model_{file_kind}.pkl")
    ema_params = load_params(ep) if os.path.exists(ep) else None
    ema_err = float(eval_err(ema_params, ev_xi)) if ema_params is not None else None

    s_ni, s_nb = (16384, 4096) if nq >= 16384 else (1024, 1024)
    sk1, sk2 = jax.random.split(jax.random.PRNGKey(seed + 99991), 2)
    vp_s = _make_3d_varpro_solver(ops, float(args.penalty), ridge=1e-8)
    lls_best, H_b = vp_s(best_params, ops["samp_int_iid"](sk1, s_ni), ops["samp_bd_iid"](sk2, s_nb))
    lls_last, _ = vp_s(last_params, ops["samp_int_iid"](sk1, s_ni), ops["samp_bd_iid"](sk2, s_nb))
    lls_err_best, lls_err_last = float(eval_err(lls_best, ev_xi)), float(eval_err(lls_last, ev_xi))
    hb_j = jnp.asarray(H_b, dtype=jnp.float64)
    cond_b = jnp_cond(hb_j) if bool(jnp.all(jnp.isfinite(hb_j))) else float("inf")

    peak_vram = vmon.stop()
    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    loss_txt = os.path.join(args.output_dir, f"lossData_{file_kind}.txt")
    bve, fl = summarize_loss_file(loss_txt)

    tag = args.tag or file_kind
    metrics = {
        "pde": args.problem, "arch": arch, "tag": tag, "kind": kind, "seed": seed,
        "width": int(args.width), "n_blocks": int(args.n_blocks), "n_hidden": n_hidden,
        "penalty": float(args.penalty), "nystrom_rank": int(args.nystrom_rank) if kind == "nystrom_spring" else 0,
        "engd_ni": int(args.engd_ni), "engd_nb": int(args.engd_nb),
        "lr": float(args.lr), "train_steps": int(args.train_step),
        "pretrain_sec": pre_sec, "train_sec": train_sec,
        "ms_per_step": 1000.0 * train_sec / max(1, int(args.train_step)),
        "test_error": err, "ln_test_error": math.log(max(err, 1e-15)), "best_val_error": bve,
        "test_bdry_loss": bu, "test_error_last": err_last, "test_bdry_loss_last": bu_last,
        "ema_test_error": ema_err, "final_loss": fl,
        "lls_test_error_best": lls_err_best, "lls_test_error_last": lls_err_last, "lls_cond_best": cond_b,
        "peak_vram_mib": peak_vram, "train_peak_vram_mib": train_vram, "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{tag}] TestErr={err:.6e} | Last={err_last:.6e} | ms/step={metrics['ms_per_step']:.2f} | Time={train_sec:.2f}s | VRAM={peak_vram:.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--problem", choices=["ball_3d", "cube_3d"], default="ball_3d")
    p.add_argument("--arch", choices=["plain_mlp", "resnet"], default="plain_mlp")
    p.add_argument("--script", choices=["spring_qmc_v3", "nystrom_spring", "ad", "muon", "lbfgs", "config"], default="spring_qmc_v3")
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", default=".")
    p.add_argument("--activation", default="tanh")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--penalty", type=float, default=10000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=1500)
    p.add_argument("--write-step", type=int, default=50)
    p.add_argument("--sample-step", type=int, default=10)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--n-hidden", type=int, default=None)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nystrom-rank", type=int, default=256)
    p.add_argument("--engd-ni", type=int, default=512)
    p.add_argument("--engd-nb", type=int, default=256)
    run_one(p.parse_args())


if __name__ == "__main__":
    main()
