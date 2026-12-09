"""Round 9 SOTA Optimizer & Variance-Reduction Suite (2025/2026 baselines).

Imports unified architecture / RQMC / evaluation primitives from `spring_suite.py`
without modifying any core or currently-running Round 8 files:
  - soap           : SOAP (Vyas et al., ICLR 2025) Kronecker eigenbasis-rotated Adam
  - muon           : Muon (Jordan et al., 2024/2025) Newton-Schulz orthogonalized momentum
  - lbfgs          : SciPy L-BFGS-B deterministic RQMC quasi-Newton baseline
  - config         : ConFIG (Liu et al., ICLR 2025) conflict-free gradient projection
  - pcgrad         : PCGrad (Yu et al., NeurIPS 2020) gradient-conflict surgery
  - spring_qmc_v2  : Tail-polished Subspace SPRING-ENGD + Woodbury + RQMC (ceil -> 0.06)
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

import generateData
from jax_functional import pure_jax_lbfgs, select_ucb_regime
from pde_core import exact, get_activation, load_params, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _lr_at_step, _save_and_log
from spring_suite import (
    _build_spring_regimes,
    _make_batch_and_eval_helpers,
    _make_safe_varpro,
    _make_spring_kernel,
    _make_varpro_solver,
    make_arch_ops,
    sample_rqmc_disk,
    sample_rqmc_surface,
    solve_last_layer_variational,
    unified_evaluate,
    unified_evaluate_boundary,
    unified_preTrain,
)


def _global_clip_tree(grads, grad_clip: float):
    if grad_clip <= 0.0:
        return grads
    sq = sum(jnp.sum(jnp.square(g)) for g in jax.tree_util.tree_leaves(grads))
    norm = jnp.sqrt(sq + 1e-24)
    scale = jnp.minimum(1.0, grad_clip / jnp.maximum(norm, 1e-12))
    return jax.tree_util.tree_map(lambda g: g * scale, grads)


# ---------------------------------------------------------------------------
# 1. SOAP (Vyas et al., ICLR 2025): Shampoo-Eigenbasis Preconditioned Adam
# ---------------------------------------------------------------------------

def train_soap(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """SOAP optimizer: periodic eigenbasis rotation of Kronecker covariance for 2D matrices."""
    kind = "soap"
    r = float(params["radius"])
    grad_clip = float(params.get("grad_clip", 1.0))
    b1, b2, eps = 0.90, 0.99, 1e-8
    precond_eps = 1e-6
    eig_freq = 25

    leaves, treedef = jax.tree_util.tree_flatten(net_params)
    init_state = []
    for arr in leaves:
        if arr.ndim == 2:
            m_dim, n_dim = arr.shape
            init_state.append({
                "m": jnp.zeros_like(arr),
                "v": jnp.zeros_like(arr),
                "L": precond_eps * jnp.eye(m_dim, dtype=jnp.float64),
                "R": precond_eps * jnp.eye(n_dim, dtype=jnp.float64),
                "QL": jnp.eye(m_dim, dtype=jnp.float64),
                "QR": jnp.eye(n_dim, dtype=jnp.float64),
            })
        else:
            init_state.append({
                "m": jnp.zeros_like(arr),
                "v": jnp.zeros_like(arr),
            })
    opt_state = tuple(init_state)

    resample, eval_rel_err, eval_bdry_err = _make_batch_and_eval_helpers(ops, params, sampler_mode="iid")
    energy_bc_loss = ops["energy_bc_loss"]

    def _safe_eigh(mat):
        sym = 0.5 * (mat + mat.T) + precond_eps * jnp.eye(mat.shape[0], dtype=jnp.float64)
        _, vecs = jnp.linalg.eigh(sym)
        return vecs

    @jax.jit
    def _step_fn(p, st_tuple, d1, d2, lr_t, step_one_based):
        loss, g_tree = jax.value_and_grad(lambda cur: energy_bc_loss(cur, d1, d2))(p)
        g_tree = _global_clip_tree(g_tree, grad_clip)
        p_leaves = jax.tree_util.tree_leaves(p)
        g_leaves = jax.tree_util.tree_leaves(g_tree)

        bc1 = 1.0 - (b1 ** step_one_based)
        bc2 = 1.0 - (b2 ** step_one_based)
        do_eig = (step_one_based % eig_freq) == 1

        new_p_leaves, new_st = [], []
        for w, g, s in zip(p_leaves, g_leaves, st_tuple):
            m = b1 * s["m"] + (1.0 - b1) * g
            if w.ndim == 2:
                m_dim, n_dim = w.shape
                L = b2 * s["L"] + (1.0 - b2) * (g @ g.T) if m_dim > 1 else s["L"]
                R = b2 * s["R"] + (1.0 - b2) * (g.T @ g) if n_dim > 1 else s["R"]

                def _recompute_eig(args):
                    l_cur, r_cur, _, _ = args
                    ql = _safe_eigh(l_cur) if m_dim > 1 else jnp.eye(1, dtype=jnp.float64)
                    qr = _safe_eigh(r_cur) if n_dim > 1 else jnp.eye(1, dtype=jnp.float64)
                    return ql, qr

                QL, QR = jax.lax.cond(
                    do_eig,
                    _recompute_eig,
                    lambda args: (args[2], args[3]),
                    (L, R, s["QL"], s["QR"]),
                )
                g_rot = (QL.T @ g) @ QR
                m_rot = (QL.T @ m) @ QR
                v_rot = b2 * s["v"] + (1.0 - b2) * jnp.square(g_rot)
                upd_rot = (m_rot / bc1) / (jnp.sqrt(v_rot / bc2) + eps)
                upd = (QL @ upd_rot) @ QR.T
                new_p_leaves.append(w - lr_t * upd)
                new_st.append({"m": m, "v": v_rot, "L": L, "R": R, "QL": QL, "QR": QR})
            else:
                v = b2 * s["v"] + (1.0 - b2) * jnp.square(g)
                upd = (m / bc1) / (jnp.sqrt(v / bc2) + eps)
                new_p_leaves.append(w - lr_t * upd)
                new_st.append({"m": m, "v": v})

        return jax.tree_util.tree_unflatten(treedef, new_p_leaves), tuple(new_st), loss

    return _run_first_order_loop(ops, net_params, opt_state, _step_fn, resample, eval_rel_err, eval_bdry_err, rng_key, params, outdir, kind)


# ---------------------------------------------------------------------------
# 2. Muon (Jordan et al., 2024/2025): Newton-Schulz Orthogonalized Momentum
# ---------------------------------------------------------------------------

def _newton_schulz_5(G: jnp.ndarray) -> jnp.ndarray:
    """5 quintic Newton-Schulz iterations computing the polar factor UV^T of G."""
    a, b, c = 3.4445, -4.7750, 2.0315
    rows, cols = G.shape
    transposed = rows > cols
    X = G.T if transposed else G
    X = X / (jnp.sqrt(jnp.sum(jnp.square(X))) + 1e-7)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X


def train_muon(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """Muon for square/hidden weight matrices + bias-corrected Adam for 1D biases and thin IO."""
    kind = "muon"
    grad_clip = float(params.get("grad_clip", 1.0))
    mu_muon, b1, b2, eps = 0.95, 0.90, 0.999, 1e-8

    leaves, treedef = jax.tree_util.tree_flatten(net_params)
    is_muon_mask = [arr.ndim == 2 and min(arr.shape) >= 4 for arr in leaves]
    init_state = [
        {"B": jnp.zeros_like(arr)} if is_m else {"m": jnp.zeros_like(arr), "v": jnp.zeros_like(arr)}
        for arr, is_m in zip(leaves, is_muon_mask)
    ]
    opt_state = tuple(init_state)

    resample, eval_rel_err, eval_bdry_err = _make_batch_and_eval_helpers(ops, params, sampler_mode="iid")
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _step_fn(p, st_tuple, d1, d2, lr_t, step_one_based):
        loss, g_tree = jax.value_and_grad(lambda cur: energy_bc_loss(cur, d1, d2))(p)
        g_tree = _global_clip_tree(g_tree, grad_clip)
        p_leaves = jax.tree_util.tree_leaves(p)
        g_leaves = jax.tree_util.tree_leaves(g_tree)
        bc1 = 1.0 - (b1 ** step_one_based)
        bc2 = 1.0 - (b2 ** step_one_based)

        new_p_leaves, new_st = [], []
        for w, g, s, use_m in zip(p_leaves, g_leaves, st_tuple, is_muon_mask):
            if use_m:
                B = mu_muon * s["B"] + g
                g_nes = g + mu_muon * B
                orth = _newton_schulz_5(g_nes)
                scale = 0.2 * math.sqrt(float(max(w.shape)))
                new_p_leaves.append(w - (lr_t * scale) * orth)
                new_st.append({"B": B})
            else:
                m = b1 * s["m"] + (1.0 - b1) * g
                v = b2 * s["v"] + (1.0 - b2) * jnp.square(g)
                upd = (m / bc1) / (jnp.sqrt(v / bc2) + eps)
                new_p_leaves.append(w - lr_t * upd)
                new_st.append({"m": m, "v": v})

        return jax.tree_util.tree_unflatten(treedef, new_p_leaves), tuple(new_st), loss

    return _run_first_order_loop(ops, net_params, opt_state, _step_fn, resample, eval_rel_err, eval_bdry_err, rng_key, params, outdir, kind)


def _run_first_order_loop(ops, net_params, opt_state, step_fn, resample, eval_rel_err, eval_bdry_err, rng_key, params, outdir, kind):
    r = float(params["radius"])
    lr = float(params["lr"])
    step_size = int(params["step_size"])
    gamma = float(params["gamma"])
    lr_schedule = str(params.get("lr_schedule", "cosine")).lower()
    min_lr = float(params.get("min_lr", 1e-5))
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    sample_step = int(params["sampleStep"])

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_model_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_model_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    with open(log_path, "w", encoding="utf-8"):
        pass

    val_int_key, val_bdry_key, tkey = jax.random.split(rng_key, 3)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    data1, data2, key = resample(tkey)
    best_error = float("inf")
    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, step_size, gamma, lr_schedule, total_steps, min_lr), dtype=jnp.float64)
        net_params, opt_state, loss_arr = step_fn(net_params, opt_state, data1, data2, lr_t, jnp.asarray(step + 1, dtype=jnp.int64))
        if (step + 1) % write_step == 0:
            best_error = _save_and_log(
                net_params, val_data, val_bdry, float(loss_arr), step + 1, best_error,
                log_path, best_model_path, kind, eval_rel_err, eval_bdry_err,
            )
        if (step + 1) % sample_step == 0:
            data1, data2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished...")

    save_params(net_params, last_model_path)
    return load_params(best_model_path) if os.path.exists(best_model_path) else net_params


# ---------------------------------------------------------------------------
# 3. ConFIG (Liu et al., ICLR 2025) & PCGrad (NeurIPS 2020)
# ---------------------------------------------------------------------------

def train_conflict_baseline(ops: dict, net_params: dict, rng_key, params: dict, outdir: str, mode: str) -> dict:
    """ConFIG (ICLR 2025) or PCGrad multi-task projection between interior & BC gradients."""
    r = float(params["radius"])
    penalty = float(params["penalty"])
    grad_clip = float(params.get("grad_clip", 1.0))
    b1, b2, eps = 0.90, 0.999, 1e-8

    point_u_and_lap = ops["point_u_and_laplacian"]
    forward_batch = ops["forward_batch"]

    def _int_loss(p, x_int):
        u_int, lap = jax.vmap(point_u_and_lap, in_axes=(None, 0))(p, x_int)
        return jnp.mean(0.5 * lap * lap - u_int) * math.pi * (r ** 2)

    def _bc_loss(p, x_bdry):
        out_b = forward_batch(p, x_bdry)
        return jnp.mean((out_b - jnp.asarray(exact(r, x_bdry))) ** 2) * penalty * 2.0 * math.pi * r

    theta0, unravel = ravel_pytree(net_params)
    opt_state = (jnp.zeros_like(theta0), jnp.zeros_like(theta0))
    resample, eval_rel_err, eval_bdry_err = _make_batch_and_eval_helpers(ops, params, sampler_mode="iid")

    @jax.jit
    def _step_fn(p, st_tuple, d1, d2, lr_t, step_one_based):
        li, gi_tree = jax.value_and_grad(lambda cur: _int_loss(cur, d1))(p)
        lb, gb_tree = jax.value_and_grad(lambda cur: _bc_loss(cur, d2))(p)
        th, _ = ravel_pytree(p)
        gi, _ = ravel_pytree(gi_tree)
        gb, _ = ravel_pytree(gb_tree)
        ni = jnp.linalg.norm(gi) + 1e-12
        nb = jnp.linalg.norm(gb) + 1e-12
        cos_ib = jnp.dot(gi, gb) / (ni * nb)

        if mode == "config":
            u1, u2 = gi / ni, gb / nb
            bis = u1 + u2
            bn = jnp.linalg.norm(bis)
            uv = jnp.where(bn > 1e-12, bis / (bn + 1e-12), u1)
            g_cfg = jnp.maximum(0.0, jnp.dot(gi + gb, uv)) * uv
            g_comb = jnp.where(cos_ib < 0.0, g_cfg, gi + gb)
        elif mode == "pcgrad":
            p1 = gi - jnp.minimum(0.0, jnp.dot(gi, gb)) / (nb * nb) * gb
            p2 = gb - jnp.minimum(0.0, jnp.dot(gb, gi)) / (ni * ni) * gi
            g_comb = p1 + p2
        else:
            raise ValueError(mode)

        if grad_clip > 0.0:
            gn = jnp.linalg.norm(g_comb) + 1e-24
            g_comb = g_comb * jnp.minimum(1.0, grad_clip / jnp.maximum(gn, 1e-12))

        m, v = st_tuple
        m = b1 * m + (1.0 - b1) * g_comb
        v = b2 * v + (1.0 - b2) * jnp.square(g_comb)
        bc1 = 1.0 - (b1 ** step_one_based)
        bc2 = 1.0 - (b2 ** step_one_based)
        upd = (m / bc1) / (jnp.sqrt(v / bc2) + eps)
        new_p = unravel(th - lr_t * upd)
        return new_p, (m, v), li + lb, cos_ib

    lr = float(params["lr"])
    step_size = int(params["step_size"])
    gamma = float(params["gamma"])
    lr_schedule = str(params.get("lr_schedule", "cosine")).lower()
    min_lr = float(params.get("min_lr", 1e-5))
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    sample_step = int(params["sampleStep"])

    log_path = os.path.join(outdir, f"lossData_{mode}.txt")
    best_model_path = os.path.join(outdir, f"best_model_{mode}.pkl")
    last_model_path = os.path.join(outdir, f"last_model_{mode}.pkl")
    trace_path = os.path.join(outdir, f"adaptive_trace_{mode}.json")
    with open(log_path, "w", encoding="utf-8"):
        pass

    val_int_key, val_bdry_key, tkey = jax.random.split(rng_key, 3)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    data1, data2, key = resample(tkey)
    best_error = float("inf")
    cos_hist = []
    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, step_size, gamma, lr_schedule, total_steps, min_lr), dtype=jnp.float64)
        net_params, opt_state, loss_arr, cos_arr = _step_fn(net_params, opt_state, data1, data2, lr_t, jnp.asarray(step + 1, dtype=jnp.int64))
        if (step + 1) % 50 == 0:
            cos_hist.append(float(cos_arr))
        if (step + 1) % write_step == 0:
            best_error = _save_and_log(
                net_params, val_data, val_bdry, float(loss_arr), step + 1, best_error,
                log_path, best_model_path, mode, eval_rel_err, eval_bdry_err,
            )
        if (step + 1) % sample_step == 0:
            data1, data2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{mode}] {int(round(100.0 * (step + 1) / total_steps))}% finished... last_cos={float(cos_arr):.4f}")

    save_params(net_params, last_model_path)
    with open(trace_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "kind": mode,
            "mean_cos_int_bc": (sum(cos_hist) / len(cos_hist)) if cos_hist else 0.0,
            "tail_cos_int_bc": (sum(cos_hist[-20:]) / len(cos_hist[-20:])) if cos_hist else 0.0,
        }, f, indent=2)
    return load_params(best_model_path) if os.path.exists(best_model_path) else net_params


# ---------------------------------------------------------------------------
# 4. L-BFGS-B (Classic Full-Batch RQMC SciML Baseline)
# ---------------------------------------------------------------------------

def train_lbfgs(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """Full-batch RQMC L-BFGS-B SciML quasi-Newton baseline."""
    kind = "lbfgs"
    r = float(params["radius"])
    maxiter = int(params["trainStep"])
    write_step = int(params["writeStep"])
    energy_bc_loss = ops["energy_bc_loss"]
    _, eval_rel_err, eval_bdry_err = _make_batch_and_eval_helpers(ops, params, sampler_mode="iid")

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_model_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_model_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    with open(log_path, "w", encoding="utf-8"):
        pass

    val_int_key, val_bdry_key, qk1, qk2 = jax.random.split(rng_key, 4)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    fix_xi = sample_rqmc_disk(qk1, r, 8192)
    fix_xb = sample_rqmc_surface(qk2, r, 2048)

    theta0, unravel = ravel_pytree(net_params)

    @jax.jit
    def _val_and_grad_flat(th):
        return jax.value_and_grad(lambda x: energy_bc_loss(unravel(x), fix_xi, fix_xb))(th)

    state = {"iter": 0, "best_err": float("inf"), "last_loss": float("nan")}
    w_every = max(1, write_step)

    def _cb(xk_vec, f_val, nit):
        it = int(nit)
        state["iter"] = it
        state["last_loss"] = float(f_val)
        state["best_err"] = _save_and_log(
            unravel(xk_vec), val_data, val_bdry, float(f_val), it, state["best_err"],
            log_path, best_model_path, kind, eval_rel_err, eval_bdry_err,
        )

    res = pure_jax_lbfgs(
        _val_and_grad_flat, theta0,
        maxiter=maxiter, maxcor=50, ftol=1e-13, gtol=1e-10,
        callback=_cb, callback_every=w_every,
    )
    print(f"[lbfgs] finished nit={res['nit']} status={res['status']}")
    final_p = unravel(res["x"])
    if int(res["nit"]) % w_every != 0 or int(res["nit"]) == 0:
        state["best_err"] = _save_and_log(
            final_p, val_data, val_bdry, float(res["fun"]), max(1, int(res["nit"])), state["best_err"],
            log_path, best_model_path, kind, eval_rel_err, eval_bdry_err,
        )
    save_params(final_p, last_model_path)
    return load_params(best_model_path) if os.path.exists(best_model_path) else final_p


# ---------------------------------------------------------------------------
# 5. Tail-Polished SPRING-QMC v2 (Cosine Trust-Region Ceiling -> 0.06, damp -> 1e-6)
# ---------------------------------------------------------------------------

def train_spring_qmc_v2(ops: dict, net_params: dict, rng_key, params: dict, outdir: str, mu: float = 0.80) -> dict:
    """Subspace SPRING-ENGD + Woodbury + RQMC with tighter tail trust-region ceiling (0.06)."""
    kind = "spring_qmc_v2"
    r = float(params["radius"])
    penalty = float(params["penalty"])
    width = int(params["width"])
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    unit_names = [nm for nm, _ in specs]

    regimes = _build_spring_regimes(ops, specs, width, full_network=False)
    M = len(regimes)
    kernels = [_make_spring_kernel(ops, paths, r_idx, r, penalty, mu=mu) for _, r_idx in regimes]
    vp_solver = _make_varpro_solver(ops, r, penalty)
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _det_loss_fn(p, xi, xb):
        return energy_bc_loss(p, xi, xb)

    engd_n_int = 512 if width >= 32 else 1024
    engd_n_bdry = 256 if width >= 32 else 512

    @jax.jit
    def _engd_sample(k):
        k1, k2, kn = jax.random.split(k, 3)
        return sample_rqmc_disk(k1, r, engd_n_int), sample_rqmc_surface(k2, r, engd_n_bdry), kn

    @jax.jit
    def _vp_sample(k):
        k1, k2, kn = jax.random.split(k, 3)
        return generateData.sampleFromDisk(k1, r, 4096), generateData.sampleFromSurface(k2, r, 1024), kn

    @jax.jit
    def _ema_update(ep, cp):
        return jax.tree_util.tree_map(lambda e, x: 0.90 * e + 0.10 * x, ep, cp)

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
    window_steps, vp_interval = 10, 5

    val_int_key, val_bdry_key, probe_key, tkey, vp_key = jax.random.split(rng_key, 5)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    pk1, pk2 = jax.random.split(probe_key, 2)
    probe_xi = generateData.sampleFromDisk(pk1, r, min(1024, val_n))
    probe_xb = generateData.sampleFromSurface(pk2, r, min(512, val_bdry_n))
    safe_vp = _make_safe_varpro(vp_solver, _det_loss_fn, _vp_sample, probe_xi, probe_xb, require_basin=False, blend_alpha=1.0)

    vp_attempts, vp_accepts = 1, 0
    net_params, vp_key, det_loss_prev, ok = safe_vp(net_params, vp_key)
    vp_accepts += int(ok)

    data1, data2, key = _engd_sample(tkey)
    m_full = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_error, damp = float("inf"), 1e-3
    damp_min, alpha_ceil_min = 1e-6, 0.06
    j_beta = -math.pi * (r ** 6) / 96.0 - math.pi * (r ** 3) / (8.0 * penalty)

    ema_start = int(0.80 * total_steps)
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
        elif alpha <= 0.02:
            damp = min(10.0, damp * 2.5)

        if ((step + 1) % vp_interval == 0) or (step + 1 == total_steps):
            vp_attempts += 1
            net_params, vp_key, _, ok = safe_vp(net_params, vp_key)
            vp_accepts += int(ok)

        if (step + 1) % window_steps == 0:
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
            ema_params = net_params if ema_params is None else _ema_update(ema_params, net_params)

        if (step + 1) % write_step == 0:
            best_error = _save_and_log(
                net_params, val_data, val_bdry, float(loss_arr), step + 1, best_error,
                log_path, best_model_path, kind, eval_rel_err, eval_bdry_err,
            )
            trace_records.append({"step": step + 1, "regime": regimes[cur_regime][0], "damp": damp, "alpha": alpha, "alpha_ceil": alpha_ceil})

        if (step + 1) % 3 == 0:
            data1, data2, key = _engd_sample(key)

        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished... regime={regimes[cur_regime][0]} damp={damp:.2e} alpha={alpha:.3f} VP={vp_accepts}/{vp_attempts}")

    if ema_params is not None:
        ema_params, vp_key, _, _ = safe_vp(ema_params, vp_key)
        save_params(ema_params, ema_model_path)
    save_params(net_params, last_model_path)
    with open(trace_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "kind": kind,
            "vp_accepts": vp_accepts,
            "vp_attempts": vp_attempts,
            "total_regime_counts": {regimes[i][0]: int(regime_counts[i]) for i in range(M)},
            "final_unit_step_frac": {unit_names[i]: float(unit_step_counts[i] / float(max(1, total_steps))) for i in range(L)},
            "snapshots": trace_records,
        }, f, indent=2)
    return load_params(best_model_path) if os.path.exists(best_model_path) else net_params


R9_TRAINERS = {
    "soap": train_soap,
    "muon": train_muon,
    "lbfgs": train_lbfgs,
    "config": lambda ops, np_, rk, pr, od: train_conflict_baseline(ops, np_, rk, pr, od, mode="config"),
    "pcgrad": lambda ops, np_, rk, pr, od: train_conflict_baseline(ops, np_, rk, pr, od, mode="pcgrad"),
    "spring_qmc_v2": train_spring_qmc_v2,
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
    best_params = R9_TRAINERS[kind](ops, net_params, train_key, params, args.output_dir)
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
    p.add_argument("--script", choices=list(R9_TRAINERS.keys()), required=True)
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--activation", default="tanh")
    p.add_argument("--optimizer", default="adam")
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--pre-lr", type=float, default=0.01)
    p.add_argument("--lr-schedule", choices=["step", "cosine"], default="cosine")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--step-size", type=int, default=5000)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--penalty", type=float, default=10000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=30000)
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
