"""Adaptive non-AD partial differentiation trainers & ablations for Deep Ritz."""

import argparse
import json
import math
import os
import resource
import sys
import time
from itertools import combinations

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax

REPO_DIR = os.environ.get("DEEPRITZ_REPO_DIR", os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.environ.get("DEEPRITZ_EXP_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"))
for p in (REPO_DIR, EXP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import generateData
from jax_functional import jnp_flat_unit_grad, jnp_grad_window_stats, select_ucb_regime
from pde_core import (
    compute_energy_bc_loss,
    evaluate,
    evaluate_boundary,
    get_activation,
    init_ritz_params,
    load_params,
    preTrain,
    save_params,
)
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import (
    TRAINERS,
    _build_base_optimizer,
    _get_at,
    _lr_at_step,
    _make_batch_helpers,
    _run_training_loop,
    _save_and_log,
    _set_at,
    _unit_paths,
)
from diag_runner import ordered_layer_specs, solve_last_layer_variational


def _make_per_unit_adam_no_clip(params: dict):
    """Per-unit optimizer (decay + adam) after global norm clipping over active subset."""
    opt_name = str(params.get("optimizer", "adam")).lower()
    decay = float(params.get("decay", 0.0))
    transforms = []
    if decay > 0.0:
        transforms.append(optax.add_decayed_weights(decay))
    if opt_name == "sgd":
        transforms.append(optax.scale(-1.0))
    else:
        transforms.append(optax.scale_by_adam())
        transforms.append(optax.scale(-1.0))
    return optax.chain(*transforms)


def _clip_grad_tuple(g_vals: tuple, grad_clip: float) -> tuple:
    if grad_clip <= 0.0:
        return g_vals
    sq = sum(
        jnp.sum(jnp.square(leaf))
        for leaf in jax.tree_util.tree_leaves(g_vals)
    )
    gnorm = jnp.sqrt(sq + 1e-24)
    scale = jnp.minimum(1.0, grad_clip / jnp.maximum(gnorm, 1e-12))
    return jax.tree_util.tree_map(lambda x: x * scale, g_vals)


# ---------------------------------------------------------------------------
# Ablation 1 & 2: Shallow-to-Deep & Bidirectional Sequential Trainers
# ---------------------------------------------------------------------------

def train_s2d_layerwise(net_params: dict, rng_key, params: dict, outdir: str, kind: str = "s2d_layerwise") -> dict:
    """Shallow-to-deep progressive prefix unfreezing (reverse of layerwise)."""
    act_fn = get_activation(params.get("activation", "tanh"))
    r = float(params["radius"])
    penalty = float(params["penalty"])
    n_blocks = len(net_params["blocks"])
    # shallow -> deep: linearIn, b0.l1, b0.l2, ..., linearOut
    paths = tuple(reversed(_unit_paths(n_blocks, use_blocks=False)))
    num_units = len(paths)

    unit_opt = _build_base_optimizer(params)
    unit_states = tuple(unit_opt.init(_get_at(net_params, pth)) for pth in paths)

    def _make_stage_step(stage: int):
        active_paths = tuple(paths[: stage + 1])

        @jax.jit
        def _stage_step(p, states, d1, d2, lr_t):
            active_vals = tuple(_get_at(p, pth) for pth in active_paths)

            def _prefix_loss(vals):
                cur_p = p
                for pth, v in zip(active_paths, vals):
                    cur_p = _set_at(cur_p, pth, v)
                return compute_energy_bc_loss(cur_p, d1, d2, r, penalty, act_fn)

            loss_val, g_vals = jax.value_and_grad(_prefix_loss)(active_vals)
            new_states = list(states)
            for idx, pth in enumerate(active_paths):
                u_val = active_vals[idx]
                upd, st = unit_opt.update(g_vals[idx], new_states[idx], u_val)
                upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
                new_states[idx] = st
                p = _set_at(p, pth, optax.apply_updates(u_val, upd))
            return p, tuple(new_states), loss_val

        return _stage_step

    stage_fns = tuple(_make_stage_step(s) for s in range(num_units))
    return _run_training_loop(net_params, rng_key, params, outdir, kind, stage_fns, unit_states)


def train_bidir_layerwise(net_params: dict, rng_key, params: dict, outdir: str, kind: str = "bidir_layerwise") -> dict:
    """Alternating one Deep->Shallow round (8 steps) + one Shallow->Deep round (8 steps)."""
    act_fn = get_activation(params.get("activation", "tanh"))
    r = float(params["radius"])
    penalty = float(params["penalty"])
    n_blocks = len(net_params["blocks"])
    d2s_paths = tuple(_unit_paths(n_blocks, use_blocks=False))
    s2d_paths = tuple(reversed(d2s_paths))
    num_units = len(d2s_paths)
    # Map path -> canonical index 0..L-1 so unit states stay consistent across both directions
    path_to_idx = {pth: i for i, pth in enumerate(s2d_paths)}

    unit_opt = _build_base_optimizer(params)
    unit_states = tuple(unit_opt.init(_get_at(net_params, pth)) for pth in s2d_paths)

    def _make_active_step(active_paths):
        active_indices = tuple(path_to_idx[pth] for pth in active_paths)

        @jax.jit
        def _stage_step(p, states, d1, d2, lr_t):
            active_vals = tuple(_get_at(p, pth) for pth in active_paths)

            def _sub_loss(vals):
                cur_p = p
                for pth, v in zip(active_paths, vals):
                    cur_p = _set_at(cur_p, pth, v)
                return compute_energy_bc_loss(cur_p, d1, d2, r, penalty, act_fn)

            loss_val, g_vals = jax.value_and_grad(_sub_loss)(active_vals)
            new_states = list(states)
            for pos, pth in enumerate(active_paths):
                uid = active_indices[pos]
                u_val = active_vals[pos]
                upd, st = unit_opt.update(g_vals[pos], new_states[uid], u_val)
                upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
                new_states[uid] = st
                p = _set_at(p, pth, optax.apply_updates(u_val, upd))
            return p, tuple(new_states), loss_val

        return _stage_step

    stage_fns = []
    # Half round D2S (stages 0..L-1) then half round S2D (stages 0..L-1)
    for s in range(num_units):
        stage_fns.append(_make_active_step(d2s_paths[: s + 1]))
    for s in range(num_units):
        stage_fns.append(_make_active_step(s2d_paths[: s + 1]))
    return _run_training_loop(net_params, rng_key, params, outdir, kind, tuple(stage_fns), unit_states)


# ---------------------------------------------------------------------------
# Strict Partial Subset Regimes (<= 50% layers differentiated per step)
# ---------------------------------------------------------------------------

def _build_regime_catalog(n_blocks: int, mode: str):
    """Build catalog of strict partial active subsets (using shallow-to-deep layer indices 0..L-1)."""
    specs = ordered_layer_specs(n_blocks)
    L = len(specs)  # e.g. 8 for n_blocks=3, 10 for n_blocks=4
    paths = [pth for _, pth in specs]
    names = [nm for nm, _ in specs]

    if mode in ("adp_snr_lap", "adp_rand"):
        half = max(2, L // 2)
        mid_start = max(1, (L - half) // 2)
        mid_end = min(L - 1, mid_start + half)
        regimes = [
            ("R0_SHALLOW", tuple(range(0, half))),                      # e.g. (0,1,2,3)
            ("R1_DEEP", tuple(range(L - half, L))),                     # e.g. (4,5,6,7)
            ("R2_SHALLOW_HEAD", (0, 1, 2, L - 1)),                      # partition + head
            ("R3_MID_CORE", tuple(range(mid_start, mid_end))),          # e.g. (2,3,4,5)
            ("R4_IO_BRIDGE", (0, 1, L - 2, L - 1)),                     # boundary/amplitude bridge
            ("R5_HEAD_POLISH", tuple(range(max(0, L - 3), L))),         # e.g. (5,6,7)
        ]
    elif mode == "adp_blk2_snr":
        # 5 macro-blocks -> all C(5,2)=10 pairs; for general n_blocks: pairs of macro blocks (max <= 4 layers!)
        macro_blocks = [("in", (0,))]
        for b in range(n_blocks):
            macro_blocks.append((f"b{b}", (1 + 2 * b, 2 + 2 * b)))
        macro_blocks.append(("out", (L - 1,)))
        regimes = []
        for (na, ia), (nb, ib) in combinations(macro_blocks, 2):
            idx_tup = tuple(sorted(ia + ib))
            regimes.append((f"{na}+{nb}", idx_tup))
    else:
        raise ValueError(f"Unknown adaptive mode: {mode}")

    return specs, paths, names, regimes


def _make_partial_kernel(paths, active_indices, r: float, penalty: float, act_fn, unit_opt, grad_clip: float):
    """Compile partial-autodiff kernel differentiating ONLY active_indices."""
    active_paths = tuple(paths[i] for i in active_indices)

    @jax.jit
    def _kernel(p, states, d1, d2, lr_t):
        active_vals = tuple(_get_at(p, pth) for pth in active_paths)

        def _partial_loss(vals):
            cur_p = p
            for pth, v in zip(active_paths, vals):
                cur_p = _set_at(cur_p, pth, v)
            return compute_energy_bc_loss(cur_p, d1, d2, r, penalty, act_fn)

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


def _make_forward_laplacian_probe(n_blocks: int, act_fn, r: float, penalty: float):
    """Evaluate forward block-wise spatial Laplacian RMS and noise-free probe energy (no parameter AD!)."""
    @jax.jit
    def _probe(p, xi, xb):
        def _block_stack(pt):
            y = act_fn(pt @ p["linearIn"]["w"] + p["linearIn"]["b"])
            outs = [y]
            for blk in p["blocks"]:
                h = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"])
                h = act_fn(h @ blk["l2"]["w"] + blk["l2"]["b"])
                outs.append(h)
                y = y + h
            return jnp.stack(outs, axis=0)  # (1 + n_blocks, width)

        def _pt_lap(pt):
            hess = jax.hessian(_block_stack)(pt)  # (1 + n_blocks, width, 2, 2)
            return jnp.trace(hess, axis1=2, axis2=3)  # (1 + n_blocks, width)

        lap_all = jax.vmap(_pt_lap)(xi)  # (N_probe, 1 + n_blocks, width)
        blk_lap_rms = jnp.sqrt(jnp.mean(jnp.square(lap_all), axis=(0, 2)) + 1e-24)
        det_loss = compute_energy_bc_loss(p, xi, xb, r, penalty, act_fn)
        return blk_lap_rms, det_loss

    return _probe


def train_adaptive_partial(
    net_params: dict,
    rng_key,
    params: dict,
    outdir: str,
    kind: str,
    window_steps: int = 25,
    ucb_coef: float = 0.08,
    staleness_coef: float = 0.025,
    loss_gain_coef: float = 0.30,
) -> dict:
    """Adaptive SNR + Sign-Flip + Residual-Laplacian + DetProbe partial differentiator."""
    act_fn = get_activation(params.get("activation", "tanh"))
    r = float(params["radius"])
    penalty = float(params["penalty"])
    grad_clip = float(params.get("grad_clip", 0.0))
    n_blocks = len(net_params["blocks"])

    specs, paths, unit_names, regimes = _build_regime_catalog(n_blocks, kind)
    L = len(specs)
    M = len(regimes)

    unit_opt = _make_per_unit_adam_no_clip(params)
    unit_states = tuple(unit_opt.init(_get_at(net_params, pth)) for pth in paths)

    kernels = [
        _make_partial_kernel(paths, r_idx_tup, r, penalty, act_fn, unit_opt, grad_clip)
        for _, r_idx_tup in regimes
    ]
    probe_fn = _make_forward_laplacian_probe(n_blocks, act_fn, r, penalty)

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_model_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_model_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    trace_path = os.path.join(outdir, f"adaptive_trace_{kind}.json")
    with open(log_path, "w", encoding="utf-8"):
        pass

    resample, eval_rel_err, eval_bdry_err = _make_batch_helpers(params, act_fn)
    lr = float(params["lr"])
    step_size = int(params["step_size"])
    gamma = float(params["gamma"])
    lr_schedule = str(params.get("lr_schedule", "step")).lower()
    min_lr = float(params.get("min_lr", 1e-5))
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    sample_step = int(params["sampleStep"])

    val_int_key, val_bdry_key, probe_key, tkey = jax.random.split(rng_key, 4)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)

    pk1, pk2 = jax.random.split(probe_key, 2)
    probe_xi = generateData.sampleFromDisk(pk1, r, min(512, val_n))
    probe_xb = generateData.sampleFromSurface(pk2, r, min(512, val_bdry_n))

    data1, data2, key = resample(tkey)
    best_error = float("inf")

    # Adaptive discriminator state
    is_random = (kind == "adp_rand")
    rand_key = jax.random.PRNGKey(12345)
    ema_unit_util = [0.0] * L
    ema_regime_gain = [0.0] * M
    regime_counts = [0] * M
    last_active_win = [0] * L
    unit_step_counts = [0] * L
    epoch_regime_hist = [0] * M
    trace_records = []

    cur_regime = 0
    win_idx = 0
    win_grads = []  # collects g_vals tuples inside current window
    blk_lap_prev, det_loss_prev = probe_fn(net_params, probe_xi, probe_xb)
    det_loss_prev = float(det_loss_prev)

    def _map_layer_to_lap_share(blk_lap_arr):
        blk_j = jnp.asarray(blk_lap_arr, dtype=jnp.float64)
        shares = blk_j / (jnp.sum(blk_j) + 1e-12)
        out = [0.0] * L
        out[0] = float(shares[0])
        for b in range(n_blocks):
            val_b = float(shares[1 + b])
            out[1 + 2 * b] = val_b
            out[2 + 2 * b] = val_b
        out[L - 1] = float(jnp.mean(shares))
        return out

    for step in range(total_steps):
        lr_t = jnp.asarray(
            _lr_at_step(lr, step, step_size, gamma, lr_schedule, total_steps, min_lr),
            dtype=jnp.float64,
        )
        net_params, unit_states, loss_arr, g_vals = kernels[cur_regime](
            net_params, unit_states, data1, data2, lr_t
        )
        active_indices = regimes[cur_regime][1]
        for uid in active_indices:
            unit_step_counts[uid] += 1

        if (not is_random) and ((step % window_steps) >= max(0, window_steps - 15)):
            win_grads.append(tuple(jnp_flat_unit_grad(g) for g in g_vals))

        if (step + 1) % window_steps == 0:
            win_idx += 1
            regime_counts[cur_regime] += 1
            epoch_regime_hist[cur_regime] += 1

            if is_random:
                rand_key, rk_pick = jax.random.split(rand_key)
                cur_regime = int(jax.random.randint(rk_pick, (), 0, M))
            else:
                blk_lap_arr, det_loss_arr = probe_fn(net_params, probe_xi, probe_xb)
                det_loss_now = float(det_loss_arr)
                lap_share = _map_layer_to_lap_share(blk_lap_arr)

                # Normalized deterministic energy drop in this window
                raw_drop = det_loss_prev - det_loss_now
                # Scale relative to current excess energy gap to stay informative across early & late
                j_beta = -math.pi * (r ** 6) / 96.0 - math.pi * (r ** 3) / (8.0 * penalty)
                scale_gap = max(1e-4, abs(det_loss_prev - j_beta))
                norm_drop = max(-0.5, min(1.0, raw_drop / scale_gap))
                ema_regime_gain[cur_regime] = 0.65 * ema_regime_gain[cur_regime] + 0.35 * norm_drop
                det_loss_prev = det_loss_now

                # Compute per-active-unit SNR and sign-flip rate across window
                for pos, uid in enumerate(active_indices):
                    sig, noise, flips = jnp_grad_window_stats([wg[pos] for wg in win_grads])
                    snr = sig / (noise + 1e-12)
                    grad_util = math.log1p(snr) * max(0.05, 1.0 - flips) + 0.15 * lap_share[uid]
                    ema_unit_util[uid] = 0.6 * ema_unit_util[uid] + 0.4 * grad_util
                    last_active_win[uid] = win_idx
                win_grads.clear()

                # Warmup round-robin once over all regimes before adaptive picking
                if win_idx < M:
                    cur_regime = win_idx
                else:
                    cur_regime = select_ucb_regime(
                        ema_regime_gain, last_active_win, regime_counts, regimes, win_idx,
                        coef_gain=loss_gain_coef, coef_stale=staleness_coef, coef_ucb=ucb_coef,
                        ema_util=ema_unit_util, coef_util=1.0,
                    )

        if (step + 1) % write_step == 0:
            loss_val = float(loss_arr)
            best_error = _save_and_log(
                net_params, val_data, val_bdry, loss_val, step + 1, best_error,
                log_path, best_model_path, kind, eval_rel_err, eval_bdry_err,
            )
            if (step + 1) % max(write_step, 2500) == 0:
                blk_lap_arr, _ = probe_fn(net_params, probe_xi, probe_xb)
                trace_records.append({
                    "step": step + 1,
                    "regime_hist_window": {regimes[i][0]: int(epoch_regime_hist[i]) for i in range(M)},
                    "ema_unit_util": {unit_names[i]: float(ema_unit_util[i]) for i in range(L)},
                    "unit_step_frac": {unit_names[i]: float(unit_step_counts[i] / float(step + 1)) for i in range(L)},
                    "blk_lap_rms": [float(x) for x in jax.device_get(blk_lap_arr)],
                })
                epoch_regime_hist = [0] * M

        if (step + 1) % sample_step == 0:
            data1, data2, key = resample(key)

        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            pct = int(round(100.0 * (step + 1) / total_steps))
            print(f"[{kind}] {pct}% finished... current={regimes[cur_regime][0]}")

    save_params(net_params, last_model_path)
    with open(trace_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "kind": kind,
            "regimes": [{"name": nm, "units": [unit_names[u] for u in idxs]} for nm, idxs in regimes],
            "total_regime_counts": {regimes[i][0]: int(regime_counts[i]) for i in range(M)},
            "final_unit_step_frac": {unit_names[i]: float(unit_step_counts[i] / float(max(1, total_steps))) for i in range(L)},
            "snapshots": trace_records,
        }, f, indent=2)

    if os.path.exists(best_model_path):
        return load_params(best_model_path)
    save_params(net_params, best_model_path)
    return net_params


ADAPTIVE_TRAINERS = {
    **TRAINERS,
    "s2d_layerwise": train_s2d_layerwise,
    "bidir_layerwise": train_bidir_layerwise,
    "adp_rand": lambda np_, rk, pr, od: train_adaptive_partial(np_, rk, pr, od, kind="adp_rand"),
    "adp_snr_lap": lambda np_, rk, pr, od: train_adaptive_partial(np_, rk, pr, od, kind="adp_snr_lap"),
    "adp_blk2_snr": lambda np_, rk, pr, od: train_adaptive_partial(np_, rk, pr, od, kind="adp_blk2_snr"),
}


def run_adaptive_one(args):
    os.makedirs(args.output_dir, exist_ok=True)
    kind = args.script
    seed = int(args.seed)
    rng_key = jax.random.PRNGKey(seed)
    init_key, pre_key, train_key, eval_key = jax.random.split(rng_key, 4)
    eval_int_key, eval_bdry_key = jax.random.split(eval_key, 2)

    params = {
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
        "depth": 2 * int(args.n_blocks),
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

    net_params = init_ritz_params(init_key, params)
    pre_loss_txt = os.path.join(args.output_dir, f"pretrain_lossData_{kind}.txt")
    loss_txt = os.path.join(args.output_dir, f"lossData_{kind}.txt")

    vram_mon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = preTrain(net_params, pre_key, params, pre_loss_txt)
    pretrain_sec = time.time() - t0

    train_vram_mon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    best_params = ADAPTIVE_TRAINERS[kind](net_params, train_key, params, args.output_dir)
    train_sec = time.time() - t1
    train_peak_vram = train_vram_mon.stop()

    err = evaluate(best_params, eval_int_key, params)
    bdry_loss = evaluate_boundary(best_params, eval_bdry_key, params)

    last_path = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
    last_params = load_params(last_path) if os.path.exists(last_path) else best_params
    err_last = evaluate(last_params, eval_int_key, params)
    bdry_last = evaluate_boundary(last_params, eval_bdry_key, params)

    # Fair unsupervised Variational Last-Layer Solve evaluation on BOTH best and last models
    act_fn = get_activation(params["activation"])
    r = float(params["radius"])
    solve_k1, solve_k2 = jax.random.split(jax.random.PRNGKey(seed + 99991), 2)
    solve_xi = generateData.sampleFromDisk(solve_k1, r, min(int(params["numQuad"]), 16384))
    solve_xb = generateData.sampleFromSurface(solve_k2, r, min(int(params["numQuad"]), 4096))

    lls_best, cond_best = solve_last_layer_variational(best_params, solve_xi, solve_xb, r, float(params["penalty"]), act_fn)
    lls_last, cond_last = solve_last_layer_variational(last_params, solve_xi, solve_xb, r, float(params["penalty"]), act_fn)
    lls_err_best = evaluate(lls_best, eval_int_key, params)
    lls_bdry_best = evaluate_boundary(lls_best, eval_bdry_key, params)
    lls_err_last = evaluate(lls_last, eval_int_key, params)
    lls_bdry_last = evaluate_boundary(lls_last, eval_bdry_key, params)

    peak_vram = vram_mon.stop()
    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    best_val_err, final_loss = summarize_loss_file(loss_txt)

    metrics = {
        "kind": kind,
        "seed": seed,
        "width": int(args.width),
        "n_blocks": int(args.n_blocks),
        "penalty": float(args.penalty),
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
    with open(os.path.join(args.output_dir, f"metrics_{kind}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[{kind}] Summary: TestErr={err:.6e} (ln={metrics['ln_test_error']:.4f}) | "
        f"LLS(best)={lls_err_best:.6e} | LLS(last)={lls_err_last:.6e} | "
        f"BdryLoss={bdry_loss:.4e} | Time={train_sec:.2f}s | PeakVRAM={peak_vram:.1f} MiB"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", choices=list(ADAPTIVE_TRAINERS.keys()), required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--activation", default="tanh")
    p.add_argument("--optimizer", default="adam")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--pre-lr", type=float, default=0.01)
    p.add_argument("--lr-schedule", choices=["step", "cosine"], default="step")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--step-size", type=int, default=5000)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--penalty", type=float, default=2000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=50000)
    p.add_argument("--write-step", type=int, default=500)
    p.add_argument("--sample-step", type=int, default=10)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_adaptive_one(args)


if __name__ == "__main__":
    main()
