"""Phase-1 Suite: SPRING-QMC v3, Nystrom-Woodbury, ANaGRAM-SVD, Extended Activations, & Alignment Diagnostics.

Cleanly imports core architecture, RQMC samplers, and evaluation helpers from `spring_suite.py`
and `sota_suite.py` without modifying any existing core or earlier round scripts.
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
from jax_functional import select_ucb_regime
from pde_core import exact, get_activation, load_params, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _get_at, _lr_at_step, _save_and_log, _set_at
from spring_suite import (
    _build_spring_regimes,
    _make_batch_and_eval_helpers,
    _make_safe_varpro,
    _make_varpro_solver,
    make_arch_ops,
    sample_rqmc_disk,
    sample_rqmc_surface,
    solve_last_layer_variational,
    unified_evaluate,
    unified_evaluate_boundary,
    unified_preTrain,
)
from sota_suite import (
    _global_clip_tree,
    _newton_schulz_5,
    train_conflict_baseline,
    train_lbfgs,
    train_muon,
    train_soap,
)
from spring_suite import train_ad_unified, train_gated_unified


def get_act_ext(name: str):
    """Extended smooth/non-smooth activations supporting tanh, silu, gelu, sin, srelu, relu."""
    nm = (name or "tanh").lower()
    if nm == "tanh":
        return jnp.tanh
    if nm in ("silu", "swish"):
        return jax.nn.silu
    if nm == "gelu":
        return jax.nn.gelu
    if nm == "sin":
        return jnp.sin
    return get_activation(nm)


def _solve_nystrom_woodbury(O: jnp.ndarray, rhs: jnp.ndarray, reg: float, sketch_key, rank: int) -> jnp.ndarray:
    """Randomized Nystrom-Woodbury approximation to (O^T O + reg I)^-1 rhs."""
    n_tot, p_sub = int(O.shape[0]), int(O.shape[1])
    eff_r = min(rank, p_sub, n_tot)
    omega = jax.random.normal(sketch_key, (p_sub, eff_r), dtype=jnp.float64) / math.sqrt(float(eff_r))
    V = O @ omega                   # (N_tot, r)
    Y = O.T @ V                     # (p_sub, r)
    W = V.T @ V                     # (r, r) symmetric PSD
    W_sym = 0.5 * (W + W.T)
    w_scale = jnp.maximum(jnp.trace(W_sym) / float(eff_r), 1e-12)
    nu = 1e-10 * w_scale + 1e-12
    evals, evecs = jnp.linalg.eigh(W_sym + nu * jnp.eye(eff_r, dtype=jnp.float64))
    inv_sqrt = jnp.where(evals > 2.0 * nu, jax.lax.rsqrt(jnp.maximum(evals, nu)), 0.0)
    U = (Y @ evecs) * inv_sqrt[None, :]     # (p_sub, r), U U^T approx O^T O
    UtU = U.T @ U + reg * jnp.eye(eff_r, dtype=jnp.float64)
    inner = jnp.linalg.solve(UtU, U.T @ rhs)
    return (rhs - (U @ inner)) / reg


def _make_spring_v3_kernel(
    ops: dict,
    paths,
    active_indices,
    r: float,
    penalty: float,
    max_step_norm: float = 5.0,
    nystrom_rank: int = 0,
):
    """Compiled SPRING-QMC v3 kernel with lax.map line search, optional Nystrom-Woodbury, and deterministic-probe tail guard."""
    active_paths = tuple(paths[i] for i in active_indices)
    point_u_and_lap = ops["point_u_and_laplacian"]
    forward_scalar = ops["forward_scalar"]
    energy_bc_loss = ops["energy_bc_loss"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    @jax.jit
    def _kernel(p, m_full, x_i, x_b, g_xi, g_xb, damp, alpha_ceil, mu_t, probe_active, sketch_key):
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

        def _guard_loss(th):
            return energy_bc_loss(_put(th), g_xi, g_xb)

        loss_v, g = jax.value_and_grad(_loss)(theta_s)
        if ni > 512 and (ni % 256) == 0:
            x_chunks = x_i.reshape((ni // 256, 256, -1))
            J_lap = jax.lax.map(
                lambda xc: jax.jacrev(lambda th: jax.vmap(point_u_and_lap, in_axes=(None, 0))(_put(th), xc)[1])(theta_s),
                x_chunks,
            ).reshape((ni, p_sub))
        else:
            J_lap = jax.jacrev(_lap_vec)(theta_s)
        J_b = jax.jacrev(_bdry_vec)(theta_s)

        c_i = math.pi * (r ** 2) / float(ni)
        c_b = 2.0 * math.pi * r * penalty / float(nb)
        O = jnp.concatenate([math.sqrt(c_i) * J_lap, math.sqrt(2.0 * c_b) * J_b], axis=0)

        tr_g = jnp.sum(jnp.square(O))
        reg = damp * jnp.maximum(tr_g / float(p_sub), 1e-6) + 1e-8
        rhs = -g + reg * mu_t * phi_prev_s

        if nystrom_rank > 0 and min(p_sub, n_tot) > nystrom_rank:
            raw_phi = _solve_nystrom_woodbury(O, rhs, reg, sketch_key, nystrom_rank)
        elif p_sub <= n_tot:
            G = O.T @ O
            raw_phi = jnp.linalg.solve(G + reg * jnp.eye(p_sub, dtype=jnp.float64), rhs)
        else:
            K = O @ O.T + reg * jnp.eye(n_tot, dtype=jnp.float64)
            dual_sol = jnp.linalg.solve(K, O @ rhs)
            raw_phi = (rhs - (O.T @ dual_sol)) / reg

        raw_phi = jnp.where(jnp.isfinite(raw_phi), raw_phi, 0.0)
        pnorm = jnp.sqrt(jnp.sum(jnp.square(raw_phi)) + 1e-24)
        step_dir = raw_phi * jnp.minimum(1.0, max_step_norm / jnp.maximum(pnorm, 1e-12))

        alphas = alpha_ceil * base_alphas
        cand_losses = jax.lax.map(lambda a: _loss(theta_s + a * step_dir), alphas)
        cand_losses = jnp.where(jnp.isfinite(cand_losses), cand_losses, jnp.inf)
        best_idx = jnp.argmin(cand_losses)
        best_cand = cand_losses[best_idx]
        batch_ok = best_cand < loss_v
        batch_alpha = jnp.where(batch_ok, alphas[best_idx], 0.0)

        def _tail_guard(_):
            cur_g = _guard_loss(theta_s)
            g_scales = jnp.array([1.0, 0.5, 0.25, 0.1], dtype=jnp.float64)
            cand_alphas_g = batch_alpha * g_scales
            g_losses = jax.lax.map(lambda a: _guard_loss(theta_s + a * step_dir), cand_alphas_g)
            g_losses = jnp.where(jnp.isfinite(g_losses), g_losses, jnp.inf)
            gb_idx = jnp.argmin(g_losses)
            g_ok = jnp.logical_and(batch_ok, g_losses[gb_idx] < cur_g)
            chosen_a = jnp.where(g_ok, cand_alphas_g[gb_idx], 0.0)
            chosen_bl = jnp.where(g_ok, _loss(theta_s + chosen_a * step_dir), loss_v)
            return chosen_a, jnp.minimum(loss_v, chosen_bl)

        best_alpha, final_loss = jax.lax.cond(
            probe_active,
            _tail_guard,
            lambda _: (batch_alpha, jnp.minimum(loss_v, best_cand)),
            None,
        )
        accepted = best_alpha > 0.0

        new_p = _put(theta_s + best_alpha * step_dir)
        m_full_decayed = jax.tree_util.tree_map(lambda x: mu_t * x, m_full)
        next_active_phi = jnp.where(accepted, step_dir, 0.25 * mu_t * phi_prev_s)
        phi_trees = unravel(next_active_phi)
        for pth, pv in zip(active_paths, phi_trees):
            m_full_decayed = _set_at(m_full_decayed, pth, pv)

        return new_p, m_full_decayed, final_loss, best_alpha

    return _kernel


def train_spring_qmc_v3(
    ops: dict,
    net_params: dict,
    rng_key,
    params: dict,
    outdir: str,
    kind: str = "spring_qmc_v3",
    mu_init: float = 0.80,
    sampler_mode: str = "rqmc",
    use_varpro: bool = True,
    subspace_mode: str = "ucb",
    probe_guard: bool = True,
    nystrom_rank: int = 0,
    engd_ni_override: int = 0,
    engd_nb_override: int = 0,
) -> dict:
    """SPRING-QMC v3 with probe-guarded tail polishing, ablation toggles, and optional Nystrom-Woodbury."""
    r = float(params["radius"])
    penalty = float(params["penalty"])
    width = int(params["width"])
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    unit_names = [nm for nm, _ in specs]

    full_net = (subspace_mode == "full")
    regimes = _build_spring_regimes(ops, specs, width, full_network=full_net)
    M = len(regimes)

    kernels = [
        _make_spring_v3_kernel(ops, paths, r_idx, r, penalty, nystrom_rank=nystrom_rank)
        for _, r_idx in regimes
    ]
    vp_solver = _make_varpro_solver(ops, r, penalty, ridge=1e-8) if (use_varpro and not full_net) else None
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _det_loss_fn(p, xi, xb):
        return energy_bc_loss(p, xi, xb)

    if engd_ni_override > 0 and engd_nb_override > 0:
        engd_n_int, engd_n_bdry = engd_ni_override, engd_nb_override
    elif full_net:
        engd_n_int, engd_n_bdry = (384, 192) if width >= 32 else (512, 256)
    elif width >= 64:
        engd_n_int, engd_n_bdry = 512, 256
    elif width >= 32:
        engd_n_int, engd_n_bdry = 512, 256
    else:
        engd_n_int, engd_n_bdry = 1024, 512

    @jax.jit
    def _engd_sample(k):
        k1, k2, kn = jax.random.split(k, 3)
        if sampler_mode == "rqmc":
            return sample_rqmc_disk(k1, r, engd_n_int), sample_rqmc_surface(k2, r, engd_n_bdry), kn
        return generateData.sampleFromDisk(k1, r, engd_n_int), generateData.sampleFromSurface(k2, r, engd_n_bdry), kn

    @jax.jit
    def _vp_sample(k):
        k1, k2, kn = jax.random.split(k, 3)
        if sampler_mode == "rqmc":
            return sample_rqmc_disk(k1, r, 4096), sample_rqmc_surface(k2, r, 1024), kn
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

    val_int_key, val_bdry_key, probe_key, guard_key, tkey, vp_key, sk_key = jax.random.split(rng_key, 7)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    pk1, pk2 = jax.random.split(probe_key, 2)
    probe_xi = sample_rqmc_disk(pk1, r, min(2048, val_n))
    probe_xb = sample_rqmc_surface(pk2, r, min(1024, val_bdry_n))

    gk1, gk2 = jax.random.split(guard_key, 2)
    guard_xi = sample_rqmc_disk(gk1, r, min(2048, val_n))
    guard_xb = sample_rqmc_surface(gk2, r, min(1024, val_bdry_n))

    safe_vp_early = (
        _make_safe_varpro(vp_solver, _det_loss_fn, _vp_sample, probe_xi, probe_xb, require_basin=False, blend_alpha=1.0)
        if vp_solver is not None else None
    )
    safe_vp_tail = (
        _make_safe_varpro(vp_solver, _det_loss_fn, _vp_sample, guard_xi, guard_xb, require_basin=False, blend_alpha=0.5)
        if vp_solver is not None else None
    )

    vp_attempts, vp_accepts = 0, 0
    if safe_vp_early is not None:
        vp_attempts = 1
        net_params, vp_key, det_loss_prev, ok = safe_vp_early(net_params, vp_key)
        vp_accepts += int(ok)
    else:
        det_loss_prev = float(_det_loss_fn(net_params, probe_xi, probe_xb))

    data1, data2, key = _engd_sample(tkey)
    m_full = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_error, damp = float("inf"), 1e-3
    damp_min = 1e-5 if (probe_guard or sampler_mode != "rqmc") else 1e-6
    alpha_ceil_min = 0.03 if probe_guard else 0.06
    tail_start = int(0.60 * total_steps)
    taper_start = int(0.85 * total_steps)
    j_beta = -math.pi * (r ** 6) / 96.0 - math.pi * (r ** 3) / (8.0 * penalty)

    ema_start = int(0.80 * total_steps)
    ema_params = None
    ema_regime_gain = [0.0] * M
    regime_counts = [0] * M
    last_active_win = [0] * L
    unit_step_counts = [0] * L
    cur_regime, win_idx = 0, 0
    trace_records = []
    accept_count, tail_steps, tail_accepts = 0, 0, 0

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        alpha_ceil = alpha_ceil_min + 0.5 * (1.0 - alpha_ceil_min) * (1.0 + math.cos(math.pi * prog))
        is_tail = bool(probe_guard and (step >= tail_start))

        if mu_init > 0.0 and step >= taper_start:
            frac = float(step - taper_start) / float(max(1, total_steps - 1 - taper_start))
            mu_cur = mu_init * (1.0 - 0.5 * frac)
        else:
            mu_cur = mu_init

        sk_key, sk_step = jax.random.split(sk_key)
        net_params, m_full, loss_arr, alpha_arr = kernels[cur_regime](
            net_params,
            m_full,
            data1,
            data2,
            guard_xi,
            guard_xb,
            jnp.asarray(damp, dtype=jnp.float64),
            jnp.asarray(alpha_ceil, dtype=jnp.float64),
            jnp.asarray(mu_cur, dtype=jnp.float64),
            jnp.asarray(is_tail, dtype=jnp.bool_),
            sk_step,
        )
        alpha = float(alpha_arr)
        accept_count += int(alpha > 0.0)
        if is_tail:
            tail_steps += 1
            tail_accepts += int(alpha > 0.0)
        for uid in regimes[cur_regime][1]:
            unit_step_counts[uid] += 1

        if alpha >= 0.45 * alpha_ceil:
            damp = max(damp_min, damp * 0.85)
        elif alpha <= 0.01:
            damp = min(10.0, damp * (1.5 if is_tail else 2.5))

        if (safe_vp_early is not None) and (((step + 1) % vp_interval == 0) or (step + 1 == total_steps)):
            vp_attempts += 1
            vp_fn = safe_vp_tail if is_tail else safe_vp_early
            net_params, vp_key, _, ok = vp_fn(net_params, vp_key)
            vp_accepts += int(ok)

        if (not full_net) and (step + 1) % window_steps == 0:
            win_idx += 1
            regime_counts[cur_regime] += 1
            for uid in regimes[cur_regime][1]:
                last_active_win[uid] = win_idx
            det_loss_now = float(_det_loss_fn(net_params, probe_xi, probe_xb))
            scale_gap = max(1e-4, abs(det_loss_prev - j_beta))
            norm_drop = max(-0.5, min(1.0, (det_loss_prev - det_loss_now) / scale_gap))
            ema_regime_gain[cur_regime] = 0.65 * ema_regime_gain[cur_regime] + 0.35 * norm_drop
            det_loss_prev = det_loss_now
            if subspace_mode == "roundrobin":
                cur_regime = win_idx % M
            elif win_idx < M:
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
            trace_records.append({
                "step": step + 1,
                "regime": regimes[cur_regime][0],
                "damp": damp,
                "alpha": alpha,
                "alpha_ceil": alpha_ceil,
                "mu_cur": mu_cur,
                "det_loss": float(_det_loss_fn(net_params, guard_xi, guard_xb)),
            })

        if (step + 1) % 3 == 0:
            data1, data2, key = _engd_sample(key)

        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(
                f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished... "
                f"regime={regimes[cur_regime][0]} damp={damp:.2e} alpha={alpha:.3f} VP={vp_accepts}/{vp_attempts}"
            )

    if safe_vp_tail is not None:
        net_params, vp_key, _, _ = safe_vp_tail(net_params, vp_key)
    if ema_params is not None:
        if safe_vp_tail is not None:
            ema_params, vp_key, _, _ = safe_vp_tail(ema_params, vp_key)
        save_params(ema_params, ema_model_path)

    save_params(net_params, last_model_path)
    with open(trace_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "kind": kind,
            "arch": ops["arch"],
            "mu_init": mu_init,
            "sampler_mode": sampler_mode,
            "use_varpro": use_varpro,
            "subspace_mode": subspace_mode,
            "probe_guard": probe_guard,
            "nystrom_rank": nystrom_rank,
            "accept_rate": float(accept_count / float(max(1, total_steps))),
            "tail_accept_rate": float(tail_accepts / float(max(1, tail_steps))) if tail_steps > 0 else 1.0,
            "vp_accepts": vp_accepts,
            "vp_attempts": vp_attempts,
            "total_regime_counts": {regimes[i][0]: int(regime_counts[i]) for i in range(M)},
            "final_unit_step_frac": {unit_names[i]: float(unit_step_counts[i] / float(max(1, total_steps))) for i in range(L)},
            "snapshots": trace_records,
        }, f, indent=2)
    return load_params(best_model_path) if os.path.exists(best_model_path) else net_params


# ---------------------------------------------------------------------------
# ANaGRAM-SVD (ICLR 2025): SVD-Truncated Natural Gradient Baseline
# ---------------------------------------------------------------------------

def train_anagram_svd(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """ANaGRAM-inspired subspace natural gradient with adaptive SVD singular-value cutoff."""
    kind = "anagram_svd"
    r = float(params["radius"])
    penalty = float(params["penalty"])
    width = int(params["width"])
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    unit_names = [nm for nm, _ in specs]

    regimes = _build_spring_regimes(ops, specs, width, full_network=False)
    M = len(regimes)
    point_u_and_lap = ops["point_u_and_laplacian"]
    forward_scalar = ops["forward_scalar"]
    energy_bc_loss = ops["energy_bc_loss"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    def _mk_kernel(active_indices):
        active_paths = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, x_i, x_b, tau, alpha_ceil):
            vals0 = tuple(_get_at(p, pt) for pt in active_paths)
            th0, unravel = ravel_pytree(vals0)
            ni, nb = int(x_i.shape[0]), int(x_b.shape[0])

            def _put(th):
                cur = p
                for pt, v in zip(active_paths, unravel(th)):
                    cur = _set_at(cur, pt, v)
                return cur

            def _loss(th):
                return energy_bc_loss(_put(th), x_i, x_b)

            def _lap(th):
                _, lps = jax.vmap(point_u_and_lap, in_axes=(None, 0))(_put(th), x_i)
                return lps

            def _bdry(th):
                return jax.vmap(forward_scalar, in_axes=(None, 0))(_put(th), x_b)

            lv, g = jax.value_and_grad(_loss)(th0)
            O = jnp.concatenate([
                math.sqrt(math.pi * (r ** 2) / float(ni)) * jax.jacrev(_lap)(th0),
                math.sqrt(2.0 * math.pi * r * penalty / float(nb)) * jax.jacrev(_bdry)(th0),
            ], axis=0)
            _, S, Vt = jnp.linalg.svd(O, full_matrices=False)
            cutoff = tau * jnp.maximum(jnp.max(S), 1e-12)
            inv_s2 = jnp.where(S > cutoff, 1.0 / jnp.maximum(jnp.square(S), 1e-24), 0.0)
            raw_phi = Vt.T @ (inv_s2 * (Vt @ (-g)))
            raw_phi = jnp.where(jnp.isfinite(raw_phi), raw_phi, 0.0)
            step_dir = raw_phi * jnp.minimum(1.0, 5.0 / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(raw_phi)) + 1e-24), 1e-12))

            alphas = alpha_ceil * base_alphas
            closs = jax.lax.map(lambda a: _loss(th0 + a * step_dir), alphas)
            closs = jnp.where(jnp.isfinite(closs), closs, jnp.inf)
            bidx = jnp.argmin(closs)
            acc = closs[bidx] < lv
            balpha = jnp.where(acc, alphas[bidx], 0.0)
            return _put(th0 + balpha * step_dir), jnp.minimum(lv, closs[bidx]), balpha

        return _k

    kernels = [_mk_kernel(r_idx) for _, r_idx in regimes]
    vp_solver = _make_varpro_solver(ops, r, penalty, ridge=1e-8)

    @jax.jit
    def _det_loss(p, xi, xb):
        return energy_bc_loss(p, xi, xb)

    engd_ni, engd_nb = (512, 256) if width >= 32 else (1024, 512)

    @jax.jit
    def _esamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return sample_rqmc_disk(k1, r, engd_ni), sample_rqmc_surface(k2, r, engd_nb), kn

    @jax.jit
    def _vsamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return sample_rqmc_disk(k1, r, 4096), sample_rqmc_surface(k2, r, 1024), kn

    _, eval_rel_err, eval_bdry_err = _make_batch_and_eval_helpers(ops, params, sampler_mode="iid")
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path, last_path = os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    total_steps, write_step = int(params["trainStep"]), int(params["writeStep"])
    vk1, vk2, pk, tk, vpk = jax.random.split(rng_key, 5)
    val_data = generateData.sampleFromDisk(vk1, r, min(int(params.get("numQuad", 40000)), 8192))
    val_bdry = generateData.sampleFromSurface(vk2, r, min(int(params.get("bdryBatch", 1024)) * 2, 4096))
    pk1, pk2 = jax.random.split(pk, 2)
    probe_xi, probe_xb = sample_rqmc_disk(pk1, r, 2048), sample_rqmc_surface(pk2, r, 1024)
    safe_vp = _make_safe_varpro(vp_solver, _det_loss, _vsamp, probe_xi, probe_xb, require_basin=False, blend_alpha=1.0)
    net_params, vpk, dl_prev, _ = safe_vp(net_params, vpk)

    d1, d2, key = _esamp(tk)
    best_err, tau = float("inf"), 1e-3
    ema_gain, r_cnt, last_win = [0.0] * M, [0] * M, [0] * L
    cur_reg, win_idx = 0, 0
    j_beta = -math.pi * (r ** 6) / 96.0 - math.pi * (r ** 3) / (8.0 * penalty)

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        aceil = 0.05 + 0.5 * 0.95 * (1.0 + math.cos(math.pi * prog))
        net_params, la, aa = kernels[cur_reg](net_params, d1, d2, jnp.asarray(tau, dtype=jnp.float64), jnp.asarray(aceil, dtype=jnp.float64))
        al = float(aa)
        if al >= 0.45 * aceil:
            tau = max(1e-5, tau * 0.85)
        elif al <= 0.01:
            tau = min(5e-2, tau * 2.0)

        if ((step + 1) % 5 == 0) or (step + 1 == total_steps):
            net_params, vpk, _, _ = safe_vp(net_params, vpk)
        if (step + 1) % 10 == 0:
            win_idx += 1
            r_cnt[cur_reg] += 1
            for uid in regimes[cur_reg][1]:
                last_win[uid] = win_idx
            dl_now = float(_det_loss(net_params, probe_xi, probe_xb))
            gain = max(-0.5, min(1.0, (dl_prev - dl_now) / max(1e-4, abs(dl_prev - j_beta))))
            ema_gain[cur_reg] = 0.65 * ema_gain[cur_reg] + 0.35 * gain
            dl_prev = dl_now
            if win_idx < M:
                cur_reg = win_idx
            else:
                cur_reg = select_ucb_regime(ema_gain, last_win, r_cnt, regimes, win_idx)
        if (step + 1) % write_step == 0:
            best_err = _save_and_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, kind, eval_rel_err, eval_bdry_err)
        if (step + 1) % 3 == 0:
            d1, d2, key = _esamp(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished... tau={tau:.2e} alpha={al:.3f}")

    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


# ---------------------------------------------------------------------------
# Mechanistic Gradient Alignment & Operator Spectrum Diagnostics
# ---------------------------------------------------------------------------

def run_alignment_diagnostics(args):
    """Compare raw vs preconditioned gradient alignment, consecutive step coherence, and Hessian spectrum across optimizers."""
    os.makedirs(args.output_dir, exist_ok=True)
    r = float(args.radius)
    penalty = float(args.penalty)
    act_fn = get_act_ext(args.activation)
    ops = make_arch_ops(args.arch, act_fn, r, penalty)

    params = {
        "arch": args.arch, "radius": r, "d": 2, "dd": 1,
        "bodyBatch": int(args.body_batch), "bdryBatch": int(args.bdry_batch),
        "optimizer": "adam", "lr": float(args.lr), "preLr": float(args.pre_lr),
        "width": int(args.width), "nBlocks": int(args.n_blocks),
        "nHidden": int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks),
        "depth": int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks),
        "activation": args.activation, "numQuad": int(args.num_quad), "penalty": penalty,
        "writeStep": 500, "sampleStep": 10, "step_size": 5000, "gamma": 0.5,
        "lr_schedule": "cosine", "min_lr": 1e-5, "decay": 0.0,
        "preStep": int(args.prestep), "trainStep": int(args.train_step), "grad_clip": float(args.grad_clip),
    }

    rng = jax.random.PRNGKey(int(args.seed))
    k_init, k_pre, k_probe, k_eval = jax.random.split(rng, 4)
    p0 = unified_preTrain(ops, ops["init_fn"](k_init, params), k_pre, params, os.path.join(args.output_dir, "pre_diag.txt"))

    pk1, pk2 = jax.random.split(k_probe, 2)
    diag_xi = sample_rqmc_disk(pk1, r, 512)
    diag_xb = sample_rqmc_surface(pk2, r, 256)
    point_u_and_lap = ops["point_u_and_laplacian"]
    forward_scalar = ops["forward_scalar"]

    @jax.jit
    def _measure_state(p):
        th, unravel = ravel_pytree(p)

        def _e_int(t):
            u, lap = jax.vmap(point_u_and_lap, in_axes=(None, 0))(unravel(t), diag_xi)
            return jnp.mean(0.5 * lap * lap - u) * math.pi * (r ** 2)

        def _e_bc(t):
            u_b = jax.vmap(forward_scalar, in_axes=(None, 0))(unravel(t), diag_xb)
            g_b = jnp.asarray(exact(r, diag_xb)).reshape(-1)
            return jnp.mean((u_b - g_b) ** 2) * penalty * 2.0 * math.pi * r

        gi = jax.grad(_e_int)(th)
        gb = jax.grad(_e_bc)(th)
        cos_raw = jnp.dot(gi, gb) / ((jnp.linalg.norm(gi) + 1e-12) * (jnp.linalg.norm(gb) + 1e-12))
        ratio_bc_int = jnp.linalg.norm(gb) / (jnp.linalg.norm(gi) + 1e-12)
        res_balance = jnp.linalg.norm(gi + gb) / (jnp.linalg.norm(gi) + jnp.linalg.norm(gb) + 1e-12)

        O = jnp.concatenate([
            math.sqrt(math.pi * (r ** 2) / 512.0) * jax.jacrev(lambda t: jax.vmap(point_u_and_lap, in_axes=(None, 0))(unravel(t), diag_xi)[1])(th),
            math.sqrt(2.0 * math.pi * r * penalty / 256.0) * jax.jacrev(lambda t: jax.vmap(forward_scalar, in_axes=(None, 0))(unravel(t), diag_xb))(th),
        ], axis=0)
        # Dual Gram spectrum of O O^T (identical nonzero eigenvalues to G = O^T O)
        evals = jnp.linalg.eigvalsh(O @ O.T)
        evals = jnp.maximum(evals, 0.0)

        # Preconditioned alignment cos(P^{-1/2} gi, P^{-1/2} gb) for P = O^T O + lam I
        lam = 1e-3 * jnp.maximum(jnp.sum(evals) / float(th.shape[0]), 1e-6) + 1e-8
        U_s, S_s, Vt_s = jnp.linalg.svd(O, full_matrices=False)
        inv_sqrt_diff = (1.0 / jnp.sqrt(jnp.square(S_s) + lam)) - (1.0 / jnp.sqrt(lam))
        def _pre_half(v):
            pv = Vt_s @ v
            return (v / jnp.sqrt(lam)) + (Vt_s.T @ (inv_sqrt_diff * pv))
        pgi = _pre_half(gi)
        pgb = _pre_half(gb)
        cos_pre = jnp.dot(pgi, pgb) / ((jnp.linalg.norm(pgi) + 1e-12) * (jnp.linalg.norm(pgb) + 1e-12))
        return cos_raw, cos_pre, ratio_bc_int, res_balance, gi, gb, evals

    def _summarize(label: str, p_cur):
        cos_raw, cos_pre, ratio, bal, gi, gb, evals = _measure_state(p_cur)
        ev = jnp.sort(jnp.asarray(evals, dtype=jnp.float64))[::-1]
        pos = ev[ev > 1e-12 * jnp.maximum(ev[0], 1e-12)]
        k_1e3 = float((ev[0] + 1e-3) / (jnp.maximum(ev[-1], 0.0) + 1e-3))
        eff_rank = float(jnp.sum(ev) / jnp.maximum(ev[0], 1e-12))
        err_now = unified_evaluate(ops, p_cur, k_eval, params)
        rec = {
            "label": label,
            "test_error": float(err_now),
            "cos_int_bc_raw": float(cos_raw),
            "cos_int_bc_engd_precond": float(cos_pre),
            "ratio_bc_int": float(ratio),
            "equilibrium_residual": float(bal),
            "eig_top1": float(ev[0]),
            "eig_top10": float(ev[min(9, int(ev.shape[0]) - 1)]),
            "eig_median": float(jnp.median(ev)),
            "eig_min_pos": float(pos[-1]) if int(pos.shape[0]) > 0 else 0.0,
            "cond_lambda_1e3": k_1e3,
            "eff_rank": eff_rank,
        }
        return rec, gi, gb

    results = {}
    base_rec, _, _ = _summarize("pretrain", p0)
    results["pretrain"] = base_rec

    steps_short = min(int(args.train_step), 2500)
    diag_methods = [
        ("ad", lambda sub: train_ad_unified(ops, p0, jax.random.PRNGKey(int(args.seed)), {**params, "trainStep": steps_short, "grad_clip": 0.0, "lr": 0.01}, sub)),
        ("soap", lambda sub: train_soap(ops, p0, jax.random.PRNGKey(int(args.seed)), {**params, "trainStep": steps_short, "grad_clip": 1.0, "lr": 0.005}, sub)),
        ("muon", lambda sub: train_muon(ops, p0, jax.random.PRNGKey(int(args.seed)), {**params, "trainStep": steps_short, "grad_clip": 1.0, "lr": 0.005}, sub)),
        ("config", lambda sub: train_conflict_baseline(ops, p0, jax.random.PRNGKey(int(args.seed)), {**params, "trainStep": steps_short, "grad_clip": 1.0, "lr": 0.005}, sub, mode="config")),
        ("pcgrad", lambda sub: train_conflict_baseline(ops, p0, jax.random.PRNGKey(int(args.seed)), {**params, "trainStep": steps_short, "grad_clip": 1.0, "lr": 0.005}, sub, mode="pcgrad")),
        ("spring_qmc_v3", lambda sub: train_spring_qmc_v3(ops, p0, jax.random.PRNGKey(int(args.seed)), {**params, "trainStep": min(800, steps_short), "writeStep": 50}, sub, kind="spring_qmc_v3")),
    ]

    for mname, runner in diag_methods:
        mdir = os.path.join(args.output_dir, f"diag_{mname}")
        os.makedirs(mdir, exist_ok=True)
        t0 = time.time()
        p_best = runner(mdir)
        lp = os.path.join(mdir, f"last_model_{mname}.pkl")
        p_last = load_params(lp) if os.path.exists(lp) else p_best
        r_last, _, _ = _summarize(f"{mname}_last", p_last)
        r_best, _, _ = _summarize(f"{mname}_best", p_best)

        # Also measure step coherence & preconditioned SPRING cosine at p_best
        cos_hist = []
        tr_file = os.path.join(mdir, f"adaptive_trace_{mname}.json")
        tr_meta = json.load(open(tr_file, "r", encoding="utf-8")) if os.path.exists(tr_file) else None
        results[mname] = {"sec": time.time() - t0, "best": r_best, "last": r_last, "trace_meta": tr_meta}
        print(f"[diag_alignment] {mname}: BestErr={r_best['test_error']:.4e} LastErr={r_last['test_error']:.4e} cos_raw(last)={r_last['cos_int_bc_raw']:.6f} cond_1e3={r_last['cond_lambda_1e3']:.2e}")

    out_json = os.path.join(args.output_dir, f"metrics_{args.tag or 'diag_alignment'}.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"kind": "diag_alignment", "arch": args.arch, "penalty": penalty, "width": int(args.width), "results": results}, f, indent=2)


def run_one(args):
    if args.script == "diag_alignment":
        run_alignment_diagnostics(args)
        return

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

    act_fn = get_act_ext(params["activation"])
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
    if kind == "spring_qmc_v3":
        best_params = train_spring_qmc_v3(
            ops, net_params, train_key, params, args.output_dir,
            kind=kind,
            mu_init=float(args.mu),
            sampler_mode=args.sampler,
            use_varpro=bool(args.use_varpro),
            subspace_mode=args.subspace_mode,
            probe_guard=bool(args.probe_guard),
            nystrom_rank=int(args.nystrom_rank),
            engd_ni_override=int(args.engd_ni),
            engd_nb_override=int(args.engd_nb),
        )
    elif kind == "anagram_svd":
        best_params = train_anagram_svd(ops, net_params, train_key, params, args.output_dir)
    elif kind == "ad":
        best_params = train_ad_unified(ops, net_params, train_key, params, args.output_dir)
    elif kind == "adp_snr_lap":
        best_params = train_gated_unified(ops, net_params, train_key, params, args.output_dir, kind="adp_snr_lap", use_safe_varpro=False)
    elif kind == "adp_varpro_safe":
        best_params = train_gated_unified(ops, net_params, train_key, params, args.output_dir, kind="adp_varpro_safe", use_safe_varpro=True, vp_warmup=3000, vp_interval=500)
    elif kind == "soap":
        best_params = train_soap(ops, net_params, train_key, params, args.output_dir)
    elif kind == "muon":
        best_params = train_muon(ops, net_params, train_key, params, args.output_dir)
    elif kind == "lbfgs":
        best_params = train_lbfgs(ops, net_params, train_key, params, args.output_dir)
    elif kind == "config":
        best_params = train_conflict_baseline(ops, net_params, train_key, params, args.output_dir, mode="config")
    elif kind == "pcgrad":
        best_params = train_conflict_baseline(ops, net_params, train_key, params, args.output_dir, mode="pcgrad")
    else:
        raise ValueError(f"Unknown script: {kind}")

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

    lls_best, cond_best = solve_last_layer_variational(ops, best_params, solve_xi, solve_xb, r, penalty, ridge=1e-8)
    lls_last, cond_last = solve_last_layer_variational(ops, last_params, solve_xi, solve_xb, r, penalty, ridge=1e-8)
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
        "activation": args.activation,
        "tag": tag,
        "kind": kind,
        "seed": seed,
        "width": int(args.width),
        "n_blocks": int(args.n_blocks),
        "n_hidden": n_hidden,
        "penalty": penalty,
        "mu": float(args.mu) if kind == "spring_qmc_v3" else None,
        "sampler": args.sampler if kind == "spring_qmc_v3" else None,
        "use_varpro": int(args.use_varpro) if kind == "spring_qmc_v3" else None,
        "subspace_mode": args.subspace_mode if kind == "spring_qmc_v3" else None,
        "probe_guard": int(args.probe_guard) if kind == "spring_qmc_v3" else None,
        "nystrom_rank": int(args.nystrom_rank) if kind == "spring_qmc_v3" else 0,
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
        "test_bdry_loss": bdry_loss,
        "test_error_last": err_last,
        "test_bdry_loss_last": bdry_last,
        "ema_test_error": ema_err,
        "ema_test_bdry_loss": ema_bdry,
        "final_loss": final_loss,
        "lls_test_error_best": lls_err_best,
        "lls_cond_best": cond_best,
        "lls_test_error_last": lls_err_last,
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
        f"Last={err_last:.6e}{ema_str} | LLS(best)={lls_err_best:.6e} | "
        f"BdryLoss={bdry_loss:.4e} | Time={train_sec:.2f}s | PeakVRAM={peak_vram:.1f} MiB"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["plain_mlp", "resnet"], default="plain_mlp")
    p.add_argument(
        "--script",
        choices=[
            "spring_qmc_v3", "anagram_svd", "diag_alignment",
            "ad", "adp_snr_lap", "adp_varpro_safe", "soap", "muon", "lbfgs", "config", "pcgrad",
        ],
        required=True,
    )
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
    p.add_argument("--grad-clip", type=float, default=0.0)
    p.add_argument("--penalty", type=float, default=10000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=2000)
    p.add_argument("--write-step", type=int, default=50)
    p.add_argument("--sample-step", type=int, default=10)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--n-hidden", type=int, default=None)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mu", type=float, default=0.80)
    p.add_argument("--sampler", choices=["rqmc", "iid"], default="rqmc")
    p.add_argument("--use-varpro", type=int, default=1)
    p.add_argument("--subspace-mode", choices=["ucb", "roundrobin", "full"], default="ucb")
    p.add_argument("--probe-guard", type=int, default=1)
    p.add_argument("--nystrom-rank", type=int, default=0)
    p.add_argument("--engd-ni", type=int, default=0)
    p.add_argument("--engd-nb", type=int, default=0)
    run_one(p.parse_args())


if __name__ == "__main__":
    main()
