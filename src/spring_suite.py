"""Unified Plain-MLP / RitzNet Deep Ritz research suite (Round 7).

Implements on both residual-free Plain-MLP (`arch='plain_mlp'`) and residual
RitzNet (`arch='resnet'`) with zero edits to core `src/*.py`:
  1. ad              : Standard full-network AD baseline
  2. adp_snr_lap     : SNR + Sign-Flip + Spatial-Laplacian gated partial-AD
  3. adp_varpro_safe : Basin- & norm-guarded safe VarPro + gated partial-AD
  4. adp_spring_mc   : Subspace SPRING momentum + Woodbury ENGD + VarPro (IID MC)
  5. adp_spring_qmc  : Subspace SPRING momentum + Woodbury ENGD + VarPro (Cranley-Patterson RQMC)
  6. full_engd_qmc   : Full-network Woodbury SPRING-ENGD baseline (Cranley-Patterson RQMC)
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
from jax_functional import jnp_cond, jnp_flat_unit_grad, jnp_grad_window_stats, select_ucb_regime
from pde_core import (
    _init_linear,
    exact,
    get_activation,
    init_ritz_params,
    load_params,
    rough,
    save_params,
)
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _build_base_optimizer, _get_at, _lr_at_step, _save_and_log, _set_at
from adaptive_trainers import _clip_grad_tuple, _make_per_unit_adam_no_clip


# ---------------------------------------------------------------------------
# Unbiased Cranley-Patterson RQMC Samplers & Architecture Dispatch
# ---------------------------------------------------------------------------

_R2_G1 = 0.7548776662466927
_R2_G2 = 0.5698402909980532


def sample_rqmc_disk(key, r: float, n: int) -> jnp.ndarray:
    """Cranley-Patterson randomly shifted R2 low-discrepancy points on B_r(0)."""
    shift = jax.random.uniform(key, (2,), dtype=jnp.float64)
    idx = jnp.arange(1, n + 1, dtype=jnp.float64)
    u = jnp.mod(idx * _R2_G1 + shift[0], 1.0)
    v = jnp.mod(idx * _R2_G2 + shift[1], 1.0)
    rho = r * jnp.sqrt(jnp.maximum(u, 1e-12))
    theta = (2.0 * math.pi) * v
    return jnp.stack([rho * jnp.cos(theta), rho * jnp.sin(theta)], axis=1)


def sample_rqmc_surface(key, r: float, n: int) -> jnp.ndarray:
    """Randomly rotated stratified quadrature on partial B_r(0)."""
    shift = jax.random.uniform(key, (), dtype=jnp.float64)
    u = jnp.mod((jnp.arange(n, dtype=jnp.float64) + shift) / float(n), 1.0)
    theta = (2.0 * math.pi) * u
    return jnp.stack([r * jnp.cos(theta), r * jnp.sin(theta)], axis=1)


def init_mlp_params(key, params: dict) -> dict:
    """Initialize Plain-MLP (zero residual skip connections) as float64 PyTree."""
    width = int(params["width"])
    d = int(params["d"])
    dd = int(params["dd"])
    n_hidden = int(params.get("nHidden", 2 * int(params.get("nBlocks", 3))))
    keys = jax.random.split(key, 2 + n_hidden)
    return {
        "linearIn": _init_linear(keys[0], d, width),
        "hidden": [_init_linear(keys[1 + j], width, width) for j in range(n_hidden)],
        "linearOut": _init_linear(keys[-1], width, dd),
    }


def make_arch_ops(arch: str, act_fn, r: float, penalty: float) -> dict:
    """Create unified forward, stack-feature, PDE-energy, and spec builders."""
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
            n_hidden = len(net_params["hidden"])
            specs = [("linearIn", ("linearIn",))]
            for j in range(n_hidden):
                specs.append((f"h{j}", ("hidden", j)))
            specs.append(("linearOut", ("linearOut",)))
            return specs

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
            n_blocks = len(net_params["blocks"])
            specs = [("linearIn", ("linearIn",))]
            for j in range(n_blocks):
                specs.append((f"b{j}_l1", ("blocks", j, "l1")))
                specs.append((f"b{j}_l2", ("blocks", j, "l2")))
            specs.append(("linearOut", ("linearOut",)))
            return specs

        init_fn = init_ritz_params
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    def forward_scalar(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        y = hidden_features(net_params, x_pt)
        return (y @ net_params["linearOut"]["w"] + net_params["linearOut"]["b"])[0]

    def forward_batch(net_params: dict, data: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, data)[:, None]

    def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray):
        u_fn = lambda pt: forward_scalar(net_params, pt)
        u_val = u_fn(x_pt)
        lap = jnp.trace(jax.hessian(u_fn)(x_pt))
        return u_val, lap

    def energy_bc_loss(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray) -> jnp.ndarray:
        u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
        loss_int = jnp.mean(0.5 * lap * lap - u_int) * math.pi * (r ** 2)
        out_bdry = forward_batch(net_params, x_bdry)
        loss_bc = jnp.mean((out_bdry - exact(r, x_bdry)) ** 2) * penalty * 2.0 * math.pi * r
        return loss_int + loss_bc

    return {
        "arch": arch,
        "init_fn": init_fn,
        "hidden_features": hidden_features,
        "layer_stack": layer_stack,
        "layer_specs": layer_specs,
        "forward_scalar": forward_scalar,
        "forward_batch": forward_batch,
        "point_u_and_laplacian": point_u_and_laplacian,
        "energy_bc_loss": energy_bc_loss,
    }


def _make_batch_and_eval_helpers(ops: dict, params: dict, sampler_mode: str = "iid"):
    r = float(params["radius"])
    body_n = int(params["bodyBatch"])
    bdry_n = int(params["bdryBatch"])
    forward_batch = ops["forward_batch"]

    @jax.jit
    def resample(key):
        k1, k2, k_next = jax.random.split(key, 3)
        if sampler_mode == "rqmc":
            return sample_rqmc_disk(k1, r, body_n), sample_rqmc_surface(k2, r, bdry_n), k_next
        return generateData.sampleFromDisk(k1, r, body_n), generateData.sampleFromSurface(k2, r, bdry_n), k_next

    @jax.jit
    def eval_rel_err(net_params, data1):
        out = forward_batch(net_params, data1)
        tgt = exact(r, data1)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def eval_bdry_err(net_params, data2):
        out = forward_batch(net_params, data2)
        tgt = exact(r, data2)
        return jnp.mean((out - tgt) ** 2) * 2.0 * math.pi * r

    return resample, eval_rel_err, eval_bdry_err


def unified_preTrain(ops: dict, net_params: dict, rng_key, params: dict, log_path: str) -> dict:
    pre_step = int(params.get("preStep", 0))
    with open(log_path, "w", encoding="utf-8"):
        pass
    if pre_step <= 0:
        return net_params

    r = float(params["radius"])
    batch_size = int(params["bodyBatch"])
    write_step = int(params["writeStep"])
    pre_lr = float(params.get("preLr", 0.01))
    forward_batch = ops["forward_batch"]

    opt = optax.adam(learning_rate=pre_lr)
    opt_state = opt.init(net_params)

    def _loss_fn(p, x):
        out = forward_batch(p, x)
        return jnp.mean((out - rough(r, x)) ** 2) * math.pi * (r ** 2)

    @jax.jit
    def _pre_step(p, state, key):
        key, sample_key = jax.random.split(key)
        data = generateData.sampleFromDisk(sample_key, r, batch_size)
        loss, grads = jax.value_and_grad(_loss_fn)(p, data)
        updates, new_state = opt.update(grads, state, p)
        return optax.apply_updates(p, updates), new_state, key, loss, data

    @jax.jit
    def _eval_batch(p, data):
        out = forward_batch(p, data)
        ref = exact(r, data)
        diff = out - ref
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(ref * ref))

    key = rng_key
    for step in range(pre_step):
        net_params, opt_state, key, loss_val, data = _pre_step(net_params, opt_state, key)
        if (step + 1) % write_step == 0:
            err = float(_eval_batch(net_params, data))
            lv = float(loss_val)
            print(f"PreStep {step + 1}: Loss={lv:.6f}, Error={err:.6f}")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {lv} {err}\n")
    return net_params


def unified_evaluate(ops: dict, net_params: dict, rng_key, params: dict) -> float:
    r = float(params["radius"])
    forward_batch = ops["forward_batch"]

    @jax.jit
    def _eval_fn(p, data):
        out = forward_batch(p, data)
        tgt = exact(r, data)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    data = generateData.sampleFromDisk(rng_key, r, int(params["numQuad"]))
    return float(_eval_fn(net_params, data))


def unified_evaluate_boundary(ops: dict, net_params: dict, rng_key, params: dict) -> float:
    num_bdry = min(int(params.get("numQuad", 40000)), 10000)
    r = float(params["radius"])
    forward_batch = ops["forward_batch"]

    @jax.jit
    def _eval_bdry(p, x_bdry):
        out = forward_batch(p, x_bdry)
        tgt = exact(r, x_bdry)
        return jnp.mean((out - tgt) ** 2) * 2.0 * math.pi * r

    return float(_eval_bdry(net_params, generateData.sampleFromSurface(rng_key, r, num_bdry)))


# ---------------------------------------------------------------------------
# Basin- and Norm-Guarded Safe Variational Last-Layer Projection (VarPro)
# ---------------------------------------------------------------------------

def _make_varpro_solver(ops: dict, r: float, penalty: float, ridge: float = 1e-10):
    hidden_features = ops["hidden_features"]

    @jax.jit
    def _solve(net_params, x_int, x_bdry):
        def _pt_phi_lap(pt):
            phi = hidden_features(net_params, pt)
            hess = jax.hessian(lambda q: hidden_features(net_params, q))(pt)
            return phi, jnp.trace(hess, axis1=1, axis2=2)

        phi_int, lap_int = jax.vmap(_pt_phi_lap)(x_int)
        phi_bdry = jax.vmap(lambda q: hidden_features(net_params, q))(x_bdry)
        g_bdry = exact(r, x_bdry).reshape(-1)

        ni, nb, w_dim = x_int.shape[0], x_bdry.shape[0], phi_int.shape[1]
        F = jnp.hstack([phi_int, jnp.ones((ni, 1), dtype=jnp.float64)])
        A = jnp.hstack([lap_int, jnp.zeros((ni, 1), dtype=jnp.float64)])
        B = jnp.hstack([phi_bdry, jnp.ones((nb, 1), dtype=jnp.float64)])

        c_int = math.pi * (r ** 2) / float(ni)
        c_bc = 2.0 * math.pi * r * penalty / float(nb)
        H = c_int * (A.T @ A) + 2.0 * c_bc * (B.T @ B)
        rhs = c_int * jnp.sum(F, axis=0) + 2.0 * c_bc * (B.T @ g_bdry)

        reg = jnp.maximum(ridge, ridge * jnp.trace(H) / float(w_dim + 1))
        coef = jnp.linalg.solve(H + reg * jnp.eye(w_dim + 1, dtype=jnp.float64), rhs)
        return {**net_params, "linearOut": {"w": coef[:w_dim, None], "b": coef[w_dim : w_dim + 1]}}, H

    return _solve


def solve_last_layer_variational(ops: dict, net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray, radius: float, penalty: float, ridge: float = 1e-10):
    solver = _make_varpro_solver(ops, radius, penalty, ridge=ridge)
    new_params, H = solver(net_params, jnp.asarray(x_int, dtype=jnp.float64), jnp.asarray(x_bdry, dtype=jnp.float64))
    cond_h = jnp_cond(H) if bool(jnp.all(jnp.isfinite(H))) else float("inf")
    return new_params, cond_h


def _make_safe_varpro(
    vp_solver,
    det_loss_fn,
    vp_sample_fn,
    probe_xi,
    probe_xb,
    require_basin: bool = False,
    basin_thresh: float = -0.020,
    blend_alpha: float = 1.0,
    min_norm_ratio: float = 0.25,
    max_norm_ratio: float = 6.0,
):
    """Apply VarPro only inside safe energy basin and non-collapsing head-weight norm."""
    def _head_norm(p) -> float:
        w = jnp.asarray(p["linearOut"]["w"], dtype=jnp.float64)
        return float(jnp.linalg.norm(w)) if bool(jnp.all(jnp.isfinite(w))) else float("nan")

    def _blend_head(cur_p, cand_p, a: float):
        if a >= 0.999:
            return cand_p
        return {
            **cur_p,
            "linearOut": {
                "w": (1.0 - a) * cur_p["linearOut"]["w"] + a * cand_p["linearOut"]["w"],
                "b": (1.0 - a) * cur_p["linearOut"]["b"] + a * cand_p["linearOut"]["b"],
            },
        }

    def _apply(cur_p, vp_k):
        cur_loss = float(det_loss_fn(cur_p, probe_xi, probe_xb))
        if require_basin and ((not math.isfinite(cur_loss)) or cur_loss > basin_thresh):
            return cur_p, vp_k, cur_loss, False

        xi_vp, xb_vp, vp_k = vp_sample_fn(vp_k)
        cand_raw, _ = vp_solver(cur_p, xi_vp, xb_vp)

        cur_wn = _head_norm(cur_p)
        raw_wn = _head_norm(cand_raw)
        ref_wn = max(1e-8, cur_wn if math.isfinite(cur_wn) else 1e-8)
        if (not math.isfinite(raw_wn)) or (raw_wn < min_norm_ratio * ref_wn) or (raw_wn > max_norm_ratio * ref_wn):
            return cur_p, vp_k, cur_loss, False

        alphas_to_try = (blend_alpha,) if blend_alpha < 0.999 else (1.0, 0.5)
        for a in alphas_to_try:
            cand_p = _blend_head(cur_p, cand_raw, a)
            cand_wn = _head_norm(cand_p)
            if (not math.isfinite(cand_wn)) or (cand_wn < min_norm_ratio * ref_wn) or (cand_wn > max_norm_ratio * ref_wn):
                continue
            cand_loss = float(det_loss_fn(cand_p, probe_xi, probe_xb))
            if math.isfinite(cand_loss) and cand_loss < cur_loss:
                return cand_p, vp_k, cand_loss, True

        return cur_p, vp_k, cur_loss, False

    return _apply


# ---------------------------------------------------------------------------
# 1. Baseline: Standard Full-Network AD (ad)
# ---------------------------------------------------------------------------

def train_ad_unified(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    r = float(params["radius"])
    opt = _build_base_optimizer(params)
    opt_state = opt.init(net_params)

    log_path = os.path.join(outdir, "lossData_ad.txt")
    best_model_path = os.path.join(outdir, "best_model_ad.pkl")
    last_model_path = os.path.join(outdir, "last_model_ad.pkl")
    with open(log_path, "w", encoding="utf-8"):
        pass

    resample, eval_rel_err, eval_bdry_err = _make_batch_and_eval_helpers(ops, params, sampler_mode="iid")
    energy_bc_loss = ops["energy_bc_loss"]
    lr = float(params["lr"])
    step_size = int(params["step_size"])
    gamma = float(params["gamma"])
    lr_schedule = str(params.get("lr_schedule", "cosine")).lower()
    min_lr = float(params.get("min_lr", 1e-5))
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    sample_step = int(params["sampleStep"])

    @jax.jit
    def _step_fn(p, st, d1, d2, lr_t):
        loss, grads = jax.value_and_grad(lambda cur: energy_bc_loss(cur, d1, d2))(p)
        upd, new_st = opt.update(grads, st, p)
        upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
        return optax.apply_updates(p, upd), new_st, loss

    val_int_key, val_bdry_key, tkey = jax.random.split(rng_key, 3)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    data1, data2, key = resample(tkey)
    best_error = float("inf")
    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, step_size, gamma, lr_schedule, total_steps, min_lr), dtype=jnp.float64)
        net_params, opt_state, loss_arr = _step_fn(net_params, opt_state, data1, data2, lr_t)
        if (step + 1) % write_step == 0:
            best_error = _save_and_log(
                net_params, val_data, val_bdry, float(loss_arr), step + 1, best_error,
                log_path, best_model_path, "ad", eval_rel_err, eval_bdry_err,
            )
        if (step + 1) % sample_step == 0:
            data1, data2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[ad] {int(round(100.0 * (step + 1) / total_steps))}% finished...")

    save_params(net_params, last_model_path)
    return load_params(best_model_path) if os.path.exists(best_model_path) else net_params


# ---------------------------------------------------------------------------
# 2 & 3. Gated Partial-AD (adp_snr_lap) & Safe-VarPro (adp_varpro_safe)
# ---------------------------------------------------------------------------

def _build_gated_regimes(specs):
    L = len(specs)
    half = min(4, max(2, L // 2))
    mid_start = max(1, (L - half) // 2)
    mid_end = min(L - 1, mid_start + half)
    return [
        ("R0_SHALLOW", tuple(range(0, half))),
        ("R1_DEEP", tuple(range(L - half, L))),
        ("R2_SHALLOW_HEAD", tuple(sorted(set((0, 1, min(2, L - 1), L - 1))))),
        ("R3_MID_CORE", tuple(range(mid_start, mid_end))),
        ("R4_IO_BRIDGE", tuple(sorted(set((0, 1, max(0, L - 2), L - 1))))),
        ("R5_HEAD_POLISH", tuple(range(max(0, L - 3), L))),
    ]


def _make_partial_kernel(ops: dict, paths, active_indices, unit_opt, grad_clip: float):
    active_paths = tuple(paths[i] for i in active_indices)
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _kernel(p, states, d1, d2, lr_t):
        active_vals = tuple(_get_at(p, pth) for pth in active_paths)

        def _partial_loss(vals):
            cur_p = p
            for pth, v in zip(active_paths, vals):
                cur_p = _set_at(cur_p, pth, v)
            return energy_bc_loss(cur_p, d1, d2)

        loss_val, g_vals = jax.value_and_grad(_partial_loss)(active_vals)
        g_clipped = _clip_grad_tuple(g_vals, grad_clip)
        new_states = list(states)
        for pos, pth in enumerate(active_paths):
            uid = active_indices[pos]
            u_val = active_vals[pos]
            upd, st = unit_opt.update(g_clipped[pos], new_states[uid], u_val)
            upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
            new_states[uid] = st
            p = _set_at(p, pth, optax.apply_updates(u_val, upd))
        return p, tuple(new_states), loss_val, g_vals

    return _kernel


def _make_forward_laplacian_probe(ops: dict):
    layer_stack = ops["layer_stack"]
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _probe(p, xi, xb):
        def _pt_lap(pt):
            hess = jax.hessian(lambda q: layer_stack(p, q))(pt)
            return jnp.trace(hess, axis1=2, axis2=3)

        lap_all = jax.vmap(_pt_lap)(xi)
        layer_lap_rms = jnp.sqrt(jnp.mean(jnp.square(lap_all), axis=(0, 2)) + 1e-24)
        det_loss = energy_bc_loss(p, xi, xb)
        return layer_lap_rms, det_loss

    return _probe


def train_gated_unified(
    ops: dict,
    net_params: dict,
    rng_key,
    params: dict,
    outdir: str,
    kind: str,
    use_safe_varpro: bool = False,
    vp_warmup: int = 3000,
    vp_interval: int = 500,
    window_steps: int = 25,
) -> dict:
    """SNR + Sign-Flip + Laplacian gated partial-AD, optionally paired with Safe-VarPro."""
    r = float(params["radius"])
    penalty = float(params["penalty"])
    grad_clip = float(params.get("grad_clip", 0.0))
    width = int(params["width"])

    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    unit_names = [nm for nm, _ in specs]
    regimes = _build_gated_regimes(specs)
    M = len(regimes)

    unit_opt = _make_per_unit_adam_no_clip(params)
    unit_states = tuple(unit_opt.init(_get_at(net_params, pth)) for pth in paths)
    kernels = [_make_partial_kernel(ops, paths, r_idx, unit_opt, grad_clip) for _, r_idx in regimes]
    probe_fn = _make_forward_laplacian_probe(ops)
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _det_loss_fn(p, xi, xb):
        return energy_bc_loss(p, xi, xb)

    vp_n_int = 4096 if width >= 32 else 2048
    vp_n_bdry = 1024 if width >= 32 else 512

    @jax.jit
    def _vp_sample(k):
        k1, k2, k_next = jax.random.split(k, 3)
        return generateData.sampleFromDisk(k1, r, vp_n_int), generateData.sampleFromSurface(k2, r, vp_n_bdry), k_next

    @jax.jit
    def _ema_update(ema_p, cur_p):
        return jax.tree_util.tree_map(lambda e, x: 0.99 * e + 0.01 * x, ema_p, cur_p)

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_model_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_model_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    ema_model_path = os.path.join(outdir, f"ema_model_{kind}.pkl")
    trace_path = os.path.join(outdir, f"adaptive_trace_{kind}.json")
    with open(log_path, "w", encoding="utf-8"):
        pass

    resample, eval_rel_err, eval_bdry_err = _make_batch_and_eval_helpers(ops, params, sampler_mode="iid")
    lr = float(params["lr"])
    step_size = int(params["step_size"])
    gamma = float(params["gamma"])
    lr_schedule = str(params.get("lr_schedule", "cosine")).lower()
    min_lr = float(params.get("min_lr", 1e-5))
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    sample_step = int(params["sampleStep"])

    val_int_key, val_bdry_key, probe_key, tkey, vp_key = jax.random.split(rng_key, 5)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    pk1, pk2 = jax.random.split(probe_key, 2)
    probe_xi = generateData.sampleFromDisk(pk1, r, min(1024 if use_safe_varpro else 512, val_n))
    probe_xb = generateData.sampleFromSurface(pk2, r, min(512, val_bdry_n))

    vp_solver = _make_varpro_solver(ops, r, penalty) if use_safe_varpro else None
    safe_vp = (
        _make_safe_varpro(
            vp_solver, _det_loss_fn, _vp_sample, probe_xi, probe_xb,
            require_basin=True, basin_thresh=-0.020, blend_alpha=0.5,
        )
        if use_safe_varpro else None
    )

    _, det_loss_arr = probe_fn(net_params, probe_xi, probe_xb)
    det_loss_prev = float(det_loss_arr)

    data1, data2, key = resample(tkey)
    best_error = float("inf")
    ema_start = int(0.8 * total_steps)
    ema_params = None
    vp_accepts, vp_attempts = 0, 0

    ema_unit_util = [0.0] * L
    ema_regime_gain = [0.0] * M
    regime_counts = [0] * M
    last_active_win = [0] * L
    unit_step_counts = [0] * L
    epoch_regime_hist = [0] * M
    trace_records = []

    cur_regime, win_idx = 0, 0
    win_grads = []
    grad_tail = min(15, window_steps)
    j_beta = -math.pi * (r ** 6) / 96.0 - math.pi * (r ** 3) / (8.0 * penalty)

    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, step_size, gamma, lr_schedule, total_steps, min_lr), dtype=jnp.float64)
        net_params, unit_states, loss_arr, g_vals = kernels[cur_regime](net_params, unit_states, data1, data2, lr_t)
        active_indices = regimes[cur_regime][1]
        for uid in active_indices:
            unit_step_counts[uid] += 1

        if (step % window_steps) >= max(0, window_steps - grad_tail):
            win_grads.append(tuple(jnp_flat_unit_grad(g) for g in g_vals))

        if (step + 1) % window_steps == 0:
            win_idx += 1
            regime_counts[cur_regime] += 1
            epoch_regime_hist[cur_regime] += 1

            layer_lap_arr, det_loss_arr = probe_fn(net_params, probe_xi, probe_xb)
            sh_j = jnp.asarray(layer_lap_arr, dtype=jnp.float64)
            sh_j = sh_j / (jnp.sum(sh_j) + 1e-12)
            lap_share = [float(sh_j[i]) for i in range(L - 1)] + [float(jnp.mean(sh_j))]

            det_loss_now = float(det_loss_arr)
            scale_gap = max(1e-4, abs(det_loss_prev - j_beta))
            norm_drop = max(-0.5, min(1.0, (det_loss_prev - det_loss_now) / scale_gap))
            ema_regime_gain[cur_regime] = 0.65 * ema_regime_gain[cur_regime] + 0.35 * norm_drop
            det_loss_prev = det_loss_now

            for pos, uid in enumerate(active_indices):
                sig, noise, flips = jnp_grad_window_stats([wg[pos] for wg in win_grads])
                snr = sig / (noise + 1e-12)
                grad_util = math.log1p(snr) * max(0.05, 1.0 - flips) + 0.15 * lap_share[uid]
                ema_unit_util[uid] = 0.6 * ema_unit_util[uid] + 0.4 * grad_util
                last_active_win[uid] = win_idx
            win_grads.clear()

            if win_idx < M:
                cur_regime = win_idx
            else:
                cur_regime = select_ucb_regime(
                    ema_regime_gain, last_active_win, regime_counts, regimes, win_idx,
                    coef_gain=0.30, coef_stale=0.025, coef_ucb=0.08, ema_util=ema_unit_util, coef_util=1.0,
                )

        if use_safe_varpro and (step + 1 >= vp_warmup) and (((step + 1) % vp_interval == 0) or (step + 1 == total_steps)):
            vp_attempts += 1
            net_params, vp_key, det_loss_prev, ok = safe_vp(net_params, vp_key)
            vp_accepts += int(ok)
            if ok:
                # Re-zero Adam first moment on linearOut to avoid stale momentum after closed-form jump
                out_zeros = jax.tree_util.tree_map(jnp.zeros_like, _get_at(net_params, paths[-1]))
                unit_states = tuple(
                    unit_opt.init(out_zeros) if idx == (L - 1) else st
                    for idx, st in enumerate(unit_states)
                )

        if use_safe_varpro and (step >= ema_start):
            ema_params = net_params if ema_params is None else _ema_update(ema_params, net_params)

        if (step + 1) % write_step == 0:
            best_error = _save_and_log(
                net_params, val_data, val_bdry, float(loss_arr), step + 1, best_error,
                log_path, best_model_path, kind, eval_rel_err, eval_bdry_err,
            )
            if (step + 1) % max(write_step, 2500) == 0:
                layer_lap_arr, _ = probe_fn(net_params, probe_xi, probe_xb)
                trace_records.append({
                    "step": step + 1,
                    "regime_hist_window": {regimes[i][0]: int(epoch_regime_hist[i]) for i in range(M)},
                    "ema_unit_util": {unit_names[i]: float(ema_unit_util[i]) for i in range(L)},
                    "unit_step_frac": {unit_names[i]: float(unit_step_counts[i] / float(step + 1)) for i in range(L)},
                    "layer_lap_rms": [float(x) for x in jax.device_get(layer_lap_arr)],
                })
                epoch_regime_hist = [0] * M

        if (step + 1) % sample_step == 0:
            data1, data2, key = resample(key)

        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            pct = int(round(100.0 * (step + 1) / total_steps))
            extra = f" | VP={vp_accepts}/{vp_attempts}" if use_safe_varpro else ""
            print(f"[{kind}] {pct}% finished... current={regimes[cur_regime][0]}{extra}")

    if use_safe_varpro and ema_params is not None:
        ema_params, vp_key, _, _ = safe_vp(ema_params, vp_key)
        save_params(ema_params, ema_model_path)

    save_params(net_params, last_model_path)
    with open(trace_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "kind": kind,
            "use_safe_varpro": use_safe_varpro,
            "vp_warmup": vp_warmup,
            "vp_accepts": vp_accepts,
            "vp_attempts": vp_attempts,
            "regimes": [{"name": nm, "units": [unit_names[u] for u in idxs]} for nm, idxs in regimes],
            "total_regime_counts": {regimes[i][0]: int(regime_counts[i]) for i in range(M)},
            "final_unit_step_frac": {unit_names[i]: float(unit_step_counts[i] / float(max(1, total_steps))) for i in range(L)},
            "snapshots": trace_records,
        }, f, indent=2)

    return load_params(best_model_path) if os.path.exists(best_model_path) else net_params


# ---------------------------------------------------------------------------
# 4-6. SPRING Momentum + Woodbury Dual-Space Subspace / Full-Network ENGD
# ---------------------------------------------------------------------------

def _build_spring_regimes(ops: dict, specs, width: int, full_network: bool):
    L = len(specs)
    if full_network:
        return [("FULL_ALL", tuple(range(L)))]

    h_all = L - 1  # linearOut solved analytically by VarPro
    if ops["arch"] == "resnet":
        # Group residual blocks pairwise (plus shallow+deep block IO regime)
        n_blocks = (h_all - 1) // 2
        cand = []
        if n_blocks >= 1:
            cand.append((0, 1, 2))
        for b in range(1, n_blocks):
            cand.append((1 + 2 * b, 2 + 2 * b))
        if n_blocks >= 2:
            cand.append((0, 1 + 2 * (n_blocks - 1), 2 + 2 * (n_blocks - 1)))
        if not cand:
            cand = [tuple(range(h_all))]
    elif width <= 8 and h_all >= 5:
        cand = [(0, 1, 2), (2, 3, 4), (h_all - 3, h_all - 2, h_all - 1), tuple(sorted(set((0, 1, h_all - 1))))]
    elif width >= 32:
        cand = [(0, 1)] + [(k,) for k in range(1, h_all)] + [(0, h_all - 1)]
    else:
        cand = [(0, 1)]
        start = 1
        while start + 1 < h_all:
            cand.append((start, start + 1))
            start += 2
        if (h_all - 2, h_all - 1) not in cand and h_all >= 2:
            cand.append((h_all - 2, h_all - 1))
        cand.append((0, h_all - 1))

    seen, regimes = set(), []
    for tup in cand:
        if tup not in seen:
            seen.add(tup)
            regimes.append((f"S{len(regimes)}_{'_'.join(specs[k][0] for k in tup)}", tup))
    return regimes


def _make_spring_kernel(ops: dict, paths, active_indices, r: float, penalty: float, mu: float = 0.80, max_step_norm: float = 5.0):
    """Compiled SPRING-ENGD kernel using exact primal or Woodbury dual-space solve."""
    active_paths = tuple(paths[i] for i in active_indices)
    point_u_and_lap = ops["point_u_and_laplacian"]
    forward_scalar = ops["forward_scalar"]
    energy_bc_loss = ops["energy_bc_loss"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    @jax.jit
    def _kernel(p, m_full, x_i, x_b, damp, alpha_ceil):
        active_vals = tuple(_get_at(p, pth) for pth in active_paths)
        prev_vals = tuple(_get_at(m_full, pth) for pth in active_paths)
        theta_s, unravel = ravel_pytree(active_vals)
        phi_prev_s, _ = ravel_pytree(prev_vals)
        p_sub = int(theta_s.shape[0])
        ni = int(x_i.shape[0])
        nb = int(x_b.shape[0])
        n_tot = ni + nb

        def _put(th):
            vals = unravel(th)
            cur_p = p
            for pth, v in zip(active_paths, vals):
                cur_p = _set_at(cur_p, pth, v)
            return cur_p

        def _lap_vec(th):
            _, laps = jax.vmap(point_u_and_lap, in_axes=(None, 0))(_put(th), x_i)
            return laps

        def _bdry_vec(th):
            return jax.vmap(forward_scalar, in_axes=(None, 0))(_put(th), x_b)

        def _loss(th):
            return energy_bc_loss(_put(th), x_i, x_b)

        loss_v, g = jax.value_and_grad(_loss)(theta_s)
        J_lap = jax.jacrev(_lap_vec)(theta_s)
        J_b = jax.jacrev(_bdry_vec)(theta_s)

        c_i = math.pi * (r ** 2) / float(ni)
        c_b = 2.0 * math.pi * r * penalty / float(nb)
        O_i = math.sqrt(c_i) * J_lap
        O_b = math.sqrt(2.0 * c_b) * J_b
        O = jnp.concatenate([O_i, O_b], axis=0)  # (N_tot, p_sub)

        tr_g = jnp.sum(jnp.square(O))
        reg = damp * jnp.maximum(tr_g / float(p_sub), 1e-6) + 1e-8
        rhs = -g + reg * mu * phi_prev_s

        if p_sub <= n_tot:
            G = O.T @ O
            raw_phi = jnp.linalg.solve(G + reg * jnp.eye(p_sub, dtype=jnp.float64), rhs)
        else:
            # Exact Woodbury dual solve: (O^T O + reg I)^-1 b = (b - O^T (O O^T + reg I)^-1 (O b)) / reg
            K = O @ O.T + reg * jnp.eye(n_tot, dtype=jnp.float64)
            dual_rhs = O @ rhs
            dual_sol = jnp.linalg.solve(K, dual_rhs)
            raw_phi = (rhs - (O.T @ dual_sol)) / reg

        raw_phi = jnp.where(jnp.isfinite(raw_phi), raw_phi, 0.0)
        pnorm = jnp.sqrt(jnp.sum(jnp.square(raw_phi)) + 1e-24)
        step_dir = raw_phi * jnp.minimum(1.0, max_step_norm / jnp.maximum(pnorm, 1e-12))

        alphas = alpha_ceil * base_alphas
        cand_losses = jax.vmap(lambda a: _loss(theta_s + a * step_dir))(alphas)
        cand_losses = jnp.where(jnp.isfinite(cand_losses), cand_losses, jnp.inf)
        best_idx = jnp.argmin(cand_losses)
        best_cand = cand_losses[best_idx]
        accepted = best_cand < loss_v
        best_alpha = jnp.where(accepted, alphas[best_idx], 0.0)

        new_p = _put(theta_s + best_alpha * step_dir)
        # Update full-network momentum buffer; attenuate momentum on rejected step
        m_full_decayed = jax.tree_util.tree_map(lambda x: mu * x, m_full)
        next_active_phi = jnp.where(accepted, step_dir, 0.25 * mu * phi_prev_s)
        phi_trees = unravel(next_active_phi)
        for pth, pv in zip(active_paths, phi_trees):
            m_full_decayed = _set_at(m_full_decayed, pth, pv)

        return new_p, m_full_decayed, jnp.minimum(loss_v, best_cand), best_alpha

    return _kernel


def train_spring_engd(
    ops: dict,
    net_params: dict,
    rng_key,
    params: dict,
    outdir: str,
    kind: str,
    sampler_mode: str = "rqmc",
    full_network: bool = False,
    window_steps: int = 10,
    vp_interval: int = 5,
    mu: float = 0.80,
) -> dict:
    """NeurIPS-2025-inspired SPRING Momentum + Woodbury Subspace/Full ENGD."""
    r = float(params["radius"])
    penalty = float(params["penalty"])
    width = int(params["width"])
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    unit_names = [nm for nm, _ in specs]

    regimes = _build_spring_regimes(ops, specs, width, full_network=full_network)
    M = len(regimes)

    kernels = [_make_spring_kernel(ops, paths, r_idx, r, penalty, mu=mu) for _, r_idx in regimes]
    vp_solver = None if full_network else _make_varpro_solver(ops, r, penalty)
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _det_loss_fn(p, xi, xb):
        return energy_bc_loss(p, xi, xb)

    if full_network:
        engd_n_int = 384 if width >= 32 else 512
        engd_n_bdry = 192 if width >= 32 else 256
    else:
        engd_n_int = 512 if width >= 32 else 1024
        engd_n_bdry = 256 if width >= 32 else 512

    @jax.jit
    def _engd_sample(k):
        k1, k2, k_next = jax.random.split(k, 3)
        if sampler_mode == "rqmc":
            return sample_rqmc_disk(k1, r, engd_n_int), sample_rqmc_surface(k2, r, engd_n_bdry), k_next
        return generateData.sampleFromDisk(k1, r, engd_n_int), generateData.sampleFromSurface(k2, r, engd_n_bdry), k_next

    @jax.jit
    def _vp_sample(k):
        k1, k2, k_next = jax.random.split(k, 3)
        return generateData.sampleFromDisk(k1, r, 4096), generateData.sampleFromSurface(k2, r, 1024), k_next

    @jax.jit
    def _polyak_ema_update(ema_p, cur_p):
        return jax.tree_util.tree_map(lambda e, x: 0.92 * e + 0.08 * x, ema_p, cur_p)

    _, eval_rel_err, eval_bdry_err = _make_batch_and_eval_helpers(ops, params, sampler_mode="iid")

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_model_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_model_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    ema_model_path = os.path.join(outdir, f"ema_model_{kind}.pkl")
    trace_path = os.path.join(outdir, f"adaptive_trace_{kind}.json")
    with open(log_path, "w", encoding="utf-8"):
        pass

    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    resample_every = 3

    val_int_key, val_bdry_key, probe_key, tkey, vp_key = jax.random.split(rng_key, 5)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    pk1, pk2 = jax.random.split(probe_key, 2)
    probe_xi = generateData.sampleFromDisk(pk1, r, min(1024, val_n))
    probe_xb = generateData.sampleFromSurface(pk2, r, min(512, val_bdry_n))

    safe_vp = (
        _make_safe_varpro(
            vp_solver, _det_loss_fn, _vp_sample, probe_xi, probe_xb,
            require_basin=False, blend_alpha=1.0,
        )
        if not full_network else None
    )

    vp_accepts, vp_attempts = 0, 0
    if not full_network:
        vp_attempts = 1
        net_params, vp_key, det_loss_prev, ok = safe_vp(net_params, vp_key)
        vp_accepts += int(ok)
    else:
        det_loss_prev = float(_det_loss_fn(net_params, probe_xi, probe_xb))

    data1, data2, key = _engd_sample(tkey)
    m_full = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_error, damp = float("inf"), 1e-3
    damp_min = 1e-5 if sampler_mode == "rqmc" else 1e-4
    alpha_ceil_min = 0.35 if sampler_mode == "rqmc" else 0.12
    j_beta = -math.pi * (r ** 6) / 96.0 - math.pi * (r ** 3) / (8.0 * penalty)

    ema_start = int(0.75 * total_steps)
    ema_params = None

    ema_regime_gain = [0.0] * M
    regime_counts = [0] * M
    last_active_win = [0] * L
    unit_step_counts = [0] * L
    cur_regime, win_idx = 0, 0
    trace_records = []

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        alpha_ceil = alpha_ceil_min + 0.5 * (1.0 - alpha_ceil_min) * (1.0 + math.cos(math.pi * prog))

        net_params, m_full, loss_arr, alpha_arr = kernels[cur_regime](
            net_params, m_full, data1, data2,
            jnp.asarray(damp, dtype=jnp.float64),
            jnp.asarray(alpha_ceil, dtype=jnp.float64),
        )
        alpha = float(alpha_arr)
        for uid in regimes[cur_regime][1]:
            unit_step_counts[uid] += 1

        if alpha >= 0.45 * alpha_ceil:
            damp = max(damp_min, damp * 0.85)
        elif alpha <= 0.03:
            damp = min(10.0, damp * 2.5)

        if (not full_network) and (((step + 1) % vp_interval == 0) or (step + 1 == total_steps)):
            vp_attempts += 1
            net_params, vp_key, _, ok = safe_vp(net_params, vp_key)
            vp_accepts += int(ok)

        if (not full_network) and (step + 1) % window_steps == 0:
            win_idx += 1
            regime_counts[cur_regime] += 1
            for uid in regimes[cur_regime][1]:
                last_active_win[uid] = win_idx

            det_loss_now = float(_det_loss_fn(net_params, probe_xi, probe_xb))
            scale_gap = max(1e-4, abs(det_loss_prev - j_beta))
            norm_drop = max(-0.5, min(1.0, (det_loss_prev - det_loss_now) / scale_gap))
            ema_regime_gain[cur_regime] = 0.65 * ema_regime_gain[cur_regime] + 0.35 * norm_drop
            det_loss_prev = det_loss_now

            if win_idx < M:
                cur_regime = win_idx
            else:
                cur_regime = select_ucb_regime(ema_regime_gain, last_active_win, regime_counts, regimes, win_idx)

        if step >= ema_start:
            ema_params = net_params if ema_params is None else _polyak_ema_update(ema_params, net_params)

        if (step + 1) % write_step == 0:
            best_error = _save_and_log(
                net_params, val_data, val_bdry, float(loss_arr), step + 1, best_error,
                log_path, best_model_path, kind, eval_rel_err, eval_bdry_err,
            )
            trace_records.append({
                "step": step + 1,
                "regime": regimes[cur_regime][0],
                "damp": damp,
                "alpha": alpha,
                "alpha_ceil": alpha_ceil,
                "det_loss": float(_det_loss_fn(net_params, probe_xi, probe_xb)),
            })

        if (step + 1) % resample_every == 0:
            data1, data2, key = _engd_sample(key)

        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            pct = int(round(100.0 * (step + 1) / total_steps))
            print(
                f"[{kind}] {pct}% finished... regime={regimes[cur_regime][0]} "
                f"damp={damp:.2e} alpha={alpha:.3f} VP={vp_accepts}/{vp_attempts}"
            )

    if ema_params is not None:
        if not full_network:
            ema_params, vp_key, _, _ = safe_vp(ema_params, vp_key)
        save_params(ema_params, ema_model_path)

    save_params(net_params, last_model_path)
    with open(trace_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "kind": kind,
            "arch": ops["arch"],
            "sampler_mode": sampler_mode,
            "full_network": full_network,
            "mu": mu,
            "vp_accepts": vp_accepts,
            "vp_attempts": vp_attempts,
            "regimes": [{"name": nm, "units": [unit_names[u] for u in idxs]} for nm, idxs in regimes],
            "total_regime_counts": {regimes[i][0]: int(regime_counts[i]) for i in range(M)},
            "final_unit_step_frac": {unit_names[i]: float(unit_step_counts[i] / float(max(1, total_steps))) for i in range(L)},
            "snapshots": trace_records,
        }, f, indent=2)

    return load_params(best_model_path) if os.path.exists(best_model_path) else net_params


R7_TRAINERS = {
    "ad": train_ad_unified,
    "adp_snr_lap": lambda ops, np_, rk, pr, od: train_gated_unified(ops, np_, rk, pr, od, kind="adp_snr_lap", use_safe_varpro=False),
    "adp_varpro_safe": lambda ops, np_, rk, pr, od: train_gated_unified(ops, np_, rk, pr, od, kind="adp_varpro_safe", use_safe_varpro=True, vp_warmup=3000, vp_interval=500),
    "adp_spring_mc": lambda ops, np_, rk, pr, od: train_spring_engd(ops, np_, rk, pr, od, kind="adp_spring_mc", sampler_mode="iid", full_network=False),
    "adp_spring_qmc": lambda ops, np_, rk, pr, od: train_spring_engd(ops, np_, rk, pr, od, kind="adp_spring_qmc", sampler_mode="rqmc", full_network=False),
    "full_engd_qmc": lambda ops, np_, rk, pr, od: train_spring_engd(ops, np_, rk, pr, od, kind="full_engd_qmc", sampler_mode="rqmc", full_network=True),
}


def run_one(args):
    os.makedirs(args.output_dir, exist_ok=True)
    kind = args.script
    arch = args.arch
    seed = int(args.seed)
    n_hidden = int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks)
    rng_key = jax.random.PRNGKey(seed)
    init_key, pre_key, train_key, eval_key = jax.random.split(rng_key, 4)
    eval_int_key, eval_bdry_key = jax.random.split(eval_key, 2)

    params = {
        "arch": arch,
        "radius": float(args.radius),
        "d": 2,
        "dd": 1,
        "bodyBatch": int(args.body_batch),
        "bdryBatch": int(args.bdry_batch),
        "optimizer": args.optimizer,
        "lr": float(args.lr),
        "preLr": float(args.pre_lr),
        "width": int(args.width),
        "nBlocks": int(args.n_blocks),
        "nHidden": n_hidden,
        "depth": n_hidden,
        "activation": args.activation,
        "numQuad": int(args.num_quad),
        "penalty": float(args.penalty),
        "writeStep": int(args.write_step),
        "sampleStep": int(args.sample_step),
        "step_size": int(args.step_size),
        "gamma": float(args.gamma),
        "lr_schedule": args.lr_schedule,
        "min_lr": float(args.min_lr),
        "decay": float(args.decay),
        "preStep": int(args.prestep),
        "trainStep": int(args.train_step),
        "grad_clip": float(args.grad_clip),
    }

    act_fn = get_activation(params["activation"])
    r = float(params["radius"])
    penalty = float(params["penalty"])
    ops = make_arch_ops(arch, act_fn, r, penalty)

    net_params = ops["init_fn"](init_key, params)
    pre_loss_txt = os.path.join(args.output_dir, f"pretrain_lossData_{kind}.txt")
    loss_txt = os.path.join(args.output_dir, f"lossData_{kind}.txt")

    vram_mon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = unified_preTrain(ops, net_params, pre_key, params, pre_loss_txt)
    pretrain_sec = time.time() - t0

    train_vram_mon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    best_params = R7_TRAINERS[kind](ops, net_params, train_key, params, args.output_dir)
    train_sec = time.time() - t1
    train_peak_vram = train_vram_mon.stop()

    err = unified_evaluate(ops, best_params, eval_int_key, params)
    bdry_loss = unified_evaluate_boundary(ops, best_params, eval_bdry_key, params)

    last_path = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
    last_params = load_params(last_path) if os.path.exists(last_path) else best_params
    err_last = unified_evaluate(ops, last_params, eval_int_key, params)
    bdry_last = unified_evaluate_boundary(ops, last_params, eval_bdry_key, params)

    ema_path = os.path.join(args.output_dir, f"ema_model_{kind}.pkl")
    ema_params = load_params(ema_path) if os.path.exists(ema_path) else None
    ema_err = unified_evaluate(ops, ema_params, eval_int_key, params) if ema_params is not None else None
    ema_bdry = unified_evaluate_boundary(ops, ema_params, eval_bdry_key, params) if ema_params is not None else None

    solve_k1, solve_k2 = jax.random.split(jax.random.PRNGKey(seed + 99991), 2)
    nq = int(params["numQuad"])
    solve_ni = 16384 if nq >= 16384 else 1024
    solve_nb = 4096 if nq >= 16384 else 1024
    solve_xi = generateData.sampleFromDisk(solve_k1, r, solve_ni)
    solve_xb = generateData.sampleFromSurface(solve_k2, r, solve_nb)

    lls_best, cond_best = solve_last_layer_variational(ops, best_params, solve_xi, solve_xb, r, penalty)
    lls_last, cond_last = solve_last_layer_variational(ops, last_params, solve_xi, solve_xb, r, penalty)
    lls_err_best = unified_evaluate(ops, lls_best, eval_int_key, params)
    lls_bdry_best = unified_evaluate_boundary(ops, lls_best, eval_bdry_key, params)
    lls_err_last = unified_evaluate(ops, lls_last, eval_int_key, params)
    lls_bdry_last = unified_evaluate_boundary(ops, lls_last, eval_bdry_key, params)

    peak_vram = vram_mon.stop()
    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    best_val_err, final_loss = summarize_loss_file(loss_txt)

    tag = args.tag or kind
    metrics = {
        "arch": arch,
        "tag": tag,
        "kind": kind,
        "seed": seed,
        "width": int(args.width),
        "n_blocks": int(args.n_blocks),
        "n_hidden": n_hidden,
        "penalty": penalty,
        "lr": float(args.lr),
        "lr_schedule": args.lr_schedule,
        "min_lr": float(args.min_lr),
        "decay": float(args.decay),
        "grad_clip": float(args.grad_clip),
        "train_steps": int(args.train_step),
        "pretrain_sec": pretrain_sec,
        "train_sec": train_sec,
        "ms_per_step": 1000.0 * train_sec / max(1, int(args.train_step)),
        "test_error": err,
        "ln_test_error": math.log(max(err, 1e-15)),
        "best_val_error": best_val_err,
        "ln_best_val_error": math.log(max(best_val_err, 1e-15)) if best_val_err is not None else None,
        "test_bdry_loss": bdry_loss,
        "test_error_last": err_last,
        "test_bdry_loss_last": bdry_last,
        "ema_test_error": ema_err,
        "ema_test_bdry_loss": ema_bdry,
        "final_loss": final_loss,
        "lls_test_error_best": lls_err_best,
        "lls_test_bdry_loss_best": lls_bdry_best,
        "lls_cond_best": cond_best,
        "lls_test_error_last": lls_err_last,
        "lls_test_bdry_loss_last": lls_bdry_last,
        "lls_cond_last": cond_last,
        "peak_vram_mib": peak_vram,
        "train_peak_vram_mib": train_peak_vram,
        "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)

    ema_str = f" | EMA={ema_err:.6e}" if ema_err is not None else ""
    print(
        f"[{tag}] Summary: TestErr={err:.6e} (ln={metrics['ln_test_error']:.4f}) | "
        f"Last={err_last:.6e}{ema_str} | LLS(best)={lls_err_best:.6e} | LLS(last)={lls_err_last:.6e} | "
        f"BdryLoss={bdry_loss:.4e} | Time={train_sec:.2f}s | PeakVRAM={peak_vram:.1f} MiB"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["plain_mlp", "resnet"], default="plain_mlp")
    p.add_argument("--script", choices=list(R7_TRAINERS.keys()), required=True)
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--activation", default="tanh")
    p.add_argument("--optimizer", default="adam")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--pre-lr", type=float, default=0.01)
    p.add_argument("--lr-schedule", choices=["step", "cosine"], default="cosine")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--step-size", type=int, default=5000)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--penalty", type=float, default=10000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=50000)
    p.add_argument("--write-step", type=int, default=500)
    p.add_argument("--sample-step", type=int, default=10)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--n-hidden", type=int, default=None)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_one(args)


if __name__ == "__main__":
    main()
