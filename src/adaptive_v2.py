"""Round 3 adaptive non-AD v2 trainers (head-reanchoring guard + faster W=20 SNR/Laplacian gating) and Round 3 runner."""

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

REPO_DIR = os.environ.get("DEEPRITZ_REPO_DIR", os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.environ.get("DEEPRITZ_EXP_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"))
for p in (REPO_DIR, EXP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import generateData
from jax_functional import jnp_flat_unit_grad, jnp_grad_window_stats, select_ucb_regime
from pde_core import (
    evaluate,
    evaluate_boundary,
    get_activation,
    init_ritz_params,
    load_params,
    preTrain,
    save_params,
)
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _get_at, _lr_at_step, _make_batch_helpers, _save_and_log
from diag_runner import ordered_layer_specs, solve_last_layer_variational
from adaptive_trainers import (
    ADAPTIVE_TRAINERS,
    _make_forward_laplacian_probe,
    _make_partial_kernel,
    _make_per_unit_adam_no_clip,
)


def _build_regime_catalog_v2(n_blocks: int, kind: str):
    specs = ordered_layer_specs(n_blocks)
    L = len(specs)
    paths = [pth for _, pth in specs]
    names = [nm for nm, _ in specs]

    if kind == "adp_snr_v2":
        # Strictly <= 4 units active out of L (8 for b=3, 10 for b=4 => >=50% / >=60% frozen)
        half = min(4, max(2, L // 2))
        mid_start = max(1, (L - half) // 2)
        mid_end = min(L - 1, mid_start + half)
        regimes = [
            ("R0_SHALLOW", tuple(range(0, half))),
            ("R1_DEEP", tuple(range(L - half, L))),
            ("R2_SHALLOW_HEAD", (0, 1, 2, L - 1)),
            ("R3_MID_CORE", tuple(range(mid_start, mid_end))),
            ("R4_IO_BRIDGE", (0, 1, L - 2, L - 1)),
            ("R5_HEAD_POLISH", tuple(range(max(0, L - 3), L))),
        ]
    elif kind == "adp_blk2_v2":
        # Any 2 of (n_blocks + 2) macro blocks => always <= 4 layers active (freezes >= 60%-75% blocks!)
        macro_blocks = [("in", (0,))]
        for b in range(n_blocks):
            macro_blocks.append((f"b{b}", (1 + 2 * b, 2 + 2 * b)))
        macro_blocks.append(("out", (L - 1,)))
        regimes = []
        for (na, ia), (nb, ib) in combinations(macro_blocks, 2):
            regimes.append((f"{na}+{nb}", tuple(sorted(ia + ib))))
    else:
        raise ValueError(f"Unknown v2 kind: {kind}")

    return specs, paths, names, regimes


def train_adaptive_v2(
    net_params: dict,
    rng_key,
    params: dict,
    outdir: str,
    kind: str,
    window_steps: int = 20,
    ucb_coef: float = 0.06,
    staleness_coef: float = 0.04,
    loss_gain_coef: float = 0.35,
    max_head_stale_windows: int = 12,
) -> dict:
    """Adaptive SNR + Flip + Residual-Laplacian + Head Re-anchoring partial differentiator (strictly <=4 layers/step)."""
    act_fn = get_activation(params.get("activation", "tanh"))
    r = float(params["radius"])
    penalty = float(params["penalty"])
    grad_clip = float(params.get("grad_clip", 0.0))
    n_blocks = len(net_params["blocks"])

    specs, paths, unit_names, regimes = _build_regime_catalog_v2(n_blocks, kind)
    L = len(specs)
    M = len(regimes)
    head_idx = L - 1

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

    ema_unit_util = [0.0] * L
    ema_regime_gain = [0.0] * M
    regime_counts = [0] * M
    last_active_win = [0] * L
    unit_step_counts = [0] * L
    epoch_regime_hist = [0] * M
    trace_records = []

    cur_regime = 0
    win_idx = 0
    win_grads = []
    j_beta = -math.pi * (r ** 6) / 96.0 - math.pi * (r ** 3) / (8.0 * penalty)
    _, det_loss_arr = probe_fn(net_params, probe_xi, probe_xb)
    det_loss_prev = float(det_loss_arr)
    grad_tail = min(12, window_steps)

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

        if (step % window_steps) >= max(0, window_steps - grad_tail):
            win_grads.append(tuple(jnp_flat_unit_grad(g) for g in g_vals))

        if (step + 1) % window_steps == 0:
            win_idx += 1
            regime_counts[cur_regime] += 1
            epoch_regime_hist[cur_regime] += 1

            blk_lap_arr, det_loss_arr = probe_fn(net_params, probe_xi, probe_xb)
            det_loss_now = float(det_loss_arr)
            lap_share = _map_layer_to_lap_share(blk_lap_arr)

            raw_drop = det_loss_prev - det_loss_now
            scale_gap = max(1e-4, abs(det_loss_prev - j_beta))
            norm_drop = max(-0.5, min(1.0, raw_drop / scale_gap))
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
                head_stale = win_idx - int(last_active_win[head_idx])
                best_i, best_s = 0, -1e300
                for m_idx, (_, m_units) in enumerate(regimes):
                    n_u = float(max(1, len(m_units)))
                    util_term = sum(ema_unit_util[u] for u in m_units) / n_u
                    stale_term = sum(math.sqrt(max(0, win_idx - last_active_win[u])) for u in m_units) / n_u
                    ucb_term = math.sqrt(math.log(win_idx + 2.0) / (regime_counts[m_idx] + 1.0))
                    # Re-anchoring pressure if linearOut has gone stale while interior/middle blocks moved
                    head_sync_bonus = 0.35 if (head_stale >= max_head_stale_windows and head_idx in m_units) else 0.0
                    sc = (
                        util_term
                        + staleness_coef * stale_term
                        + ucb_coef * ucb_term
                        + loss_gain_coef * ema_regime_gain[m_idx]
                        + head_sync_bonus
                    )
                    if sc > best_s:
                        best_s, best_i = sc, m_idx
                cur_regime = best_i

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


ALL_V2_TRAINERS = {
    **ADAPTIVE_TRAINERS,
    "adp_snr_v2": lambda np_, rk, pr, od: train_adaptive_v2(np_, rk, pr, od, kind="adp_snr_v2"),
    "adp_blk2_v2": lambda np_, rk, pr, od: train_adaptive_v2(np_, rk, pr, od, kind="adp_blk2_v2"),
}


def run_v2_one(args):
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
    best_params = ALL_V2_TRAINERS[kind](net_params, train_key, params, args.output_dir)
    train_sec = time.time() - t1
    train_peak_vram = train_vram_mon.stop()

    err = evaluate(best_params, eval_int_key, params)
    bdry_loss = evaluate_boundary(best_params, eval_bdry_key, params)

    last_path = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
    last_params = load_params(last_path) if os.path.exists(last_path) else best_params
    err_last = evaluate(last_params, eval_int_key, params)
    bdry_last = evaluate_boundary(last_params, eval_bdry_key, params)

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

    tag = args.tag or kind
    metrics = {
        "tag": tag,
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
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[{tag}] Summary: TestErr={err:.6e} (ln={metrics['ln_test_error']:.4f}) | "
        f"LLS(best)={lls_err_best:.6e} | LLS(last)={lls_err_last:.6e} | "
        f"BdryLoss={bdry_loss:.4e} | Time={train_sec:.2f}s | PeakVRAM={peak_vram:.1f} MiB"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--script", choices=list(ALL_V2_TRAINERS.keys()), required=True)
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
    run_v2_one(args)


if __name__ == "__main__":
    main()
