"""Round 16 Suite: Benchmark 2 ([0,1]^2 Navier Square) Extended - SPRING-v3, SOAP, Hybrid Muon->SPRING.

Imports core [0,1]^2 PDE definitions, RQMC samplers, and trainers from `pde2_suite.py`
and adds `spring_qmc_v3`, `soap`, and `muon_spring_hybrid` (Muon warmstart -> SPRING-v3 polish).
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

from jax_functional import jnp_cond, select_ucb_regime

from pde_core import get_activation, load_params, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _get_at, _lr_at_step, _save_and_log, _set_at
from spring_suite import _build_spring_regimes, _make_safe_varpro
from sota_suite import _global_clip_tree, _newton_schulz_5
from pde2_suite import (
    _J_MIN,
    _PERIM,
    _make_sq_helpers,
    _make_sq_varpro_solver,
    make_sq_arch_ops,
    sample_square_bdry_iid,
    sample_square_bdry_rqmc,
    sample_square_iid,
    sample_square_rqmc,
    sq_exact,
    sq_preTrain,
    train_sq_ad,
    train_sq_lbfgs,
    train_sq_muon,
    train_sq_snr_lap,
)


def train_sq_soap(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """SOAP (ICLR 2025) on the [0,1]^2 non-radial square Navier plate."""
    kind = "soap"
    grad_clip = float(params.get("grad_clip", 1.0))
    b1, b2, eps, pe = 0.90, 0.99, 1e-8, 1e-6
    leaves, treedef = jax.tree_util.tree_flatten(net_params)
    opt_state = tuple(
        {"m": jnp.zeros_like(a), "v": jnp.zeros_like(a), "L": pe * jnp.eye(a.shape[0], dtype=jnp.float64), "R": pe * jnp.eye(a.shape[1], dtype=jnp.float64), "QL": jnp.eye(a.shape[0], dtype=jnp.float64), "QR": jnp.eye(a.shape[1], dtype=jnp.float64)}
        if a.ndim == 2 else {"m": jnp.zeros_like(a), "v": jnp.zeros_like(a)}
        for a in leaves
    )
    resample, eval_rel_err, eval_bdry_err = _make_sq_helpers(ops, params, "iid")
    ebc = ops["energy_bc_loss"]

    def _eigh_s(m):
        _, v = jnp.linalg.eigh(0.5 * (m + m.T) + pe * jnp.eye(m.shape[0], dtype=jnp.float64))
        return v

    @jax.jit
    def _step(p, st, d1, d2, lr_t, s1):
        loss, gt = jax.value_and_grad(lambda c: ebc(c, d1, d2))(p)
        gt = _global_clip_tree(gt, grad_clip)
        pl, gl = jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(gt)
        bc1, bc2 = 1.0 - (b1 ** s1), 1.0 - (b2 ** s1)
        do_eig = (s1 % 25) == 1
        npl, nst = [], []
        for w, g, s in zip(pl, gl, st):
            m = b1 * s["m"] + (1.0 - b1) * g
            if w.ndim == 2:
                md, nd = w.shape
                L = b2 * s["L"] + (1.0 - b2) * (g @ g.T) if md > 1 else s["L"]
                R = b2 * s["R"] + (1.0 - b2) * (g.T @ g) if nd > 1 else s["R"]
                QL, QR = jax.lax.cond(
                    do_eig,
                    lambda a: (_eigh_s(a[0]) if md > 1 else jnp.eye(1, dtype=jnp.float64), _eigh_s(a[1]) if nd > 1 else jnp.eye(1, dtype=jnp.float64)),
                    lambda a: (a[2], a[3]),
                    (L, R, s["QL"], s["QR"]),
                )
                gr, mr = (QL.T @ g) @ QR, (QL.T @ m) @ QR
                vr = b2 * s["v"] + (1.0 - b2) * jnp.square(gr)
                upd = (QL @ ((mr / bc1) / (jnp.sqrt(vr / bc2) + eps))) @ QR.T
                npl.append(w - lr_t * upd)
                nst.append({"m": m, "v": vr, "L": L, "R": R, "QL": QL, "QR": QR})
            else:
                v = b2 * s["v"] + (1.0 - b2) * jnp.square(g)
                npl.append(w - lr_t * ((m / bc1) / (jnp.sqrt(v / bc2) + eps)))
                nst.append({"m": m, "v": v})
        return jax.tree_util.tree_unflatten(treedef, npl), tuple(nst), loss

    lr, min_lr = float(params["lr"]), float(params["min_lr"])
    total_steps, write_step, sample_step = int(params["trainStep"]), int(params["writeStep"]), int(params["sampleStep"])
    log_path, best_path, last_path = os.path.join(outdir, f"lossData_{kind}.txt"), os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()
    vk1, vk2, tk = jax.random.split(rng_key, 3)
    val_data, val_bdry = sample_square_iid(vk1, min(int(params["numQuad"]), 8192)), sample_square_bdry_iid(vk2, min(int(params["bdryBatch"]) * 2, 4096))
    d1, d2, key = resample(tk)
    best_err = float("inf")
    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, 5000, 0.5, "cosine", total_steps, min_lr), dtype=jnp.float64)
        net_params, opt_state, la = _step(net_params, opt_state, d1, d2, lr_t, jnp.asarray(step + 1, dtype=jnp.int64))
        if (step + 1) % write_step == 0:
            best_err = _save_and_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, kind, eval_rel_err, eval_bdry_err)
        if (step + 1) % sample_step == 0:
            d1, d2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished...")
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_sq_spring_v3(ops: dict, net_params: dict, rng_key, params: dict, outdir: str, kind: str = "spring_qmc_v3", step_offset: int = 0) -> dict:
    """SPRING-QMC v3 with probe-guarded tail polishing on [0,1]^2 Navier square."""
    penalty, width = float(params["penalty"]), int(params["width"])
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
            O = jnp.concatenate([math.sqrt(1.0 / float(ni)) * Jl, math.sqrt(8.0 * penalty / float(nb)) * Jb], axis=0)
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

    kernels = [_mk_kernel(ri) for _, ri in regimes]
    vp_solver = _make_sq_varpro_solver(ops, penalty)

    @jax.jit
    def _det_loss(p, xi, xb):
        return ebc(p, xi, xb)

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

    _, eval_rel_err, eval_bdry_err = _make_sq_helpers(ops, params, "iid")
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path, last_path, ema_path = os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl"), os.path.join(outdir, f"ema_model_{kind}.pkl")
    if step_offset == 0:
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
            gain = max(-0.5, min(1.0, (dl_prev - dl_now) / max(1e-4, abs(dl_prev - _J_MIN))))
            ema_gain[cur_reg] = 0.65 * ema_gain[cur_reg] + 0.35 * gain
            dl_prev = dl_now
            cur_reg = win_idx if win_idx < M else select_ucb_regime(ema_gain, last_win, r_cnt, regimes, win_idx)
        if step >= ema_start:
            ema_params = net_params if ema_params is None else _ema(ema_params, net_params)
        if (step + 1) % write_step == 0:
            best_err = _save_and_log(net_params, val_data, val_bdry, float(la), step_offset + step + 1, best_err, log_path, best_path, kind, eval_rel_err, eval_bdry_err)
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


def train_sq_muon_spring_hybrid(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """Hybrid schedule: 10,000 steps of Muon warmstart followed by 800 steps of SPRING-QMC v3 polishing."""
    k1, k2 = jax.random.split(rng_key, 2)
    muon_steps = int(params.get("muonWarmSteps", 10000))
    spring_steps = int(params.get("springPolishSteps", 800))

    warm_params = {**params, "trainStep": muon_steps, "writeStep": min(max(50, muon_steps // 4), max(1, muon_steps)), "lr": min(float(params["lr"]), 0.005)}
    warm_dir = os.path.join(outdir, "hybrid_warm")
    os.makedirs(warm_dir, exist_ok=True)
    p_warm = train_sq_muon(ops, net_params, k1, warm_params, warm_dir)
    last_w = os.path.join(warm_dir, "last_model_muon.pkl")
    if os.path.exists(last_w):
        p_warm = load_params(last_w)

    pol_params = {**params, "springSteps": spring_steps, "writeStep": min(int(params["writeStep"]), max(1, spring_steps))}
    return train_sq_spring_v3(ops, p_warm, k2, pol_params, outdir, kind="muon_spring_hybrid", step_offset=0)


def run_one(args):
    os.makedirs(args.output_dir, exist_ok=True)
    kind, arch, seed = args.script, args.arch, int(args.seed)
    n_hidden = int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks)
    rng_key = jax.random.PRNGKey(seed)
    ik, pk, tk, ek = jax.random.split(rng_key, 4)
    ek1, ek2 = jax.random.split(ek, 2)

    params = {
        "pde": "square_navier_multimode", "arch": arch, "radius": 1.0, "d": 2, "dd": 1,
        "bodyBatch": int(args.body_batch), "bdryBatch": int(args.bdry_batch), "optimizer": "adam",
        "lr": float(args.lr), "preLr": 0.01, "width": int(args.width), "nBlocks": int(args.n_blocks),
        "nHidden": n_hidden, "depth": n_hidden, "activation": args.activation,
        "numQuad": int(args.num_quad), "penalty": float(args.penalty), "writeStep": int(args.write_step),
        "sampleStep": int(args.sample_step), "step_size": 5000, "gamma": 0.5,
        "lr_schedule": args.lr_schedule, "min_lr": float(args.min_lr), "decay": 0.0,
        "preStep": int(args.prestep), "trainStep": int(args.train_step), "grad_clip": float(args.grad_clip),
        "muonWarmSteps": int(args.muon_warm_steps), "springPolishSteps": int(args.spring_polish_steps),
    }

    ops = make_sq_arch_ops(arch, get_activation(params["activation"]), float(params["penalty"]))
    net_params = ops["init_fn"](ik, params)
    pre_txt = os.path.join(args.output_dir, f"pretrain_lossData_{kind}.txt")
    loss_txt = os.path.join(args.output_dir, f"lossData_{kind}.txt")

    vmon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = sq_preTrain(ops, net_params, pk, params, pre_txt)
    pre_sec = time.time() - t0

    trainers = {
        "ad": train_sq_ad,
        "adp_snr_lap": train_sq_snr_lap,
        "muon": train_sq_muon,
        "lbfgs": train_sq_lbfgs,
        "soap": train_sq_soap,
        "spring_qmc_v3": train_sq_spring_v3,
        "muon_spring_hybrid": train_sq_muon_spring_hybrid,
    }
    tvmon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    best_params = trainers[kind](ops, net_params, tk, params, args.output_dir)
    train_sec = time.time() - t1
    train_vram = tvmon.stop()

    fb = ops["forward_batch"]

    @jax.jit
    def _eval_err(p, d):
        out, tgt = fb(p, d), sq_exact(d)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def _eval_bc(p, d):
        return jnp.mean(fb(p, d) ** 2) * _PERIM

    nq = int(params["numQuad"])
    ev_xi, ev_xb = sample_square_iid(ek1, nq), sample_square_bdry_iid(ek2, min(nq, 10000))
    err, bdry = float(_eval_err(best_params, ev_xi)), float(_eval_bc(best_params, ev_xb))

    lp = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
    last_params = load_params(lp) if os.path.exists(lp) else best_params
    err_last, bdry_last = float(_eval_err(last_params, ev_xi)), float(_eval_bc(last_params, ev_xb))

    ep = os.path.join(args.output_dir, f"ema_model_{kind}.pkl")
    ema_params = load_params(ep) if os.path.exists(ep) else None
    ema_err = float(_eval_err(ema_params, ev_xi)) if ema_params is not None else None

    s_ni, s_nb = (16384, 4096) if nq >= 16384 else (1024, 1024)
    sk1, sk2 = jax.random.split(jax.random.PRNGKey(seed + 99991), 2)
    vp_s = _make_sq_varpro_solver(ops, float(params["penalty"]))
    lls_best, H_b = vp_s(best_params, sample_square_iid(sk1, s_ni), sample_square_bdry_iid(sk2, s_nb))
    lls_last, _ = vp_s(last_params, sample_square_iid(sk1, s_ni), sample_square_bdry_iid(sk2, s_nb))
    lls_err_best, lls_err_last = float(_eval_err(lls_best, ev_xi)), float(_eval_err(lls_last, ev_xi))
    hb_j = jnp.asarray(H_b, dtype=jnp.float64)
    cond_b = jnp_cond(hb_j) if bool(jnp.all(jnp.isfinite(hb_j))) else float("inf")

    peak_vram = vmon.stop()
    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    bve, fl = summarize_loss_file(loss_txt)

    tag = args.tag or kind
    metrics = {
        "pde": "square_navier_multimode", "arch": arch, "tag": tag, "kind": kind, "seed": seed,
        "width": int(args.width), "n_blocks": int(args.n_blocks), "n_hidden": n_hidden,
        "penalty": float(args.penalty), "lr": float(args.lr), "train_steps": int(args.train_step),
        "pretrain_sec": pre_sec, "train_sec": train_sec,
        "ms_per_step": 1000.0 * train_sec / max(1, int(args.train_step)),
        "test_error": err, "ln_test_error": math.log(max(err, 1e-15)), "best_val_error": bve,
        "test_bdry_loss": bdry, "test_error_last": err_last, "test_bdry_loss_last": bdry_last,
        "ema_test_error": ema_err, "final_loss": fl,
        "lls_test_error_best": lls_err_best, "lls_test_error_last": lls_err_last, "lls_cond_best": cond_b,
        "peak_vram_mib": peak_vram, "train_peak_vram_mib": train_vram, "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{tag}] TestErr={err:.6e} | Last={err_last:.6e} | Time={train_sec:.2f}s | VRAM={peak_vram:.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["plain_mlp", "resnet"], default="plain_mlp")
    p.add_argument("--script", choices=["ad", "adp_snr_lap", "muon", "lbfgs", "soap", "spring_qmc_v3", "muon_spring_hybrid"], required=True)
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--activation", default="tanh")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--lr-schedule", choices=["step", "cosine"], default="cosine")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--penalty", type=float, default=10000.0)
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
