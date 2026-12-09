"""Diagnostic Deep Ritz runner: penalty error floor, per-layer gradient/SNR/sign-flip dynamics, and variational last-layer solve."""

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
import optax

REPO_DIR = os.environ.get("DEEPRITZ_REPO_DIR", os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from config import DEFAULTS as CFG
import generateData
from jax_functional import jnp_cond, jnp_flat_unit_grad, jnp_trapz
from pde_core import (
    compute_energy_bc_loss,
    evaluate,
    evaluate_boundary,
    exact,
    forward_batch,
    get_activation,
    init_ritz_params,
    load_params,
    point_u_and_laplacian,
    preTrain,
    save_params,
)
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _build_base_optimizer, _get_at, _lr_at_step, _make_batch_helpers, _save_and_log


def compute_penalty_floors(radius: float = 1.0, betas=(500.0, 2000.0, 10000.0, 50000.0)) -> dict:
    """Analytical & high-accuracy radial quadrature verification of penalty relaxation floor."""
    # Exact u*(rho) = ((r^2 - rho^2)^2)/64 + r^2*(r^2 - rho^2)/32
    # Minimizer of penalized Deep Ritz energy J_beta has constant shift c_beta = r / (4*beta)
    r = float(radius)
    rho = jnp.linspace(0.0, r, 100000, dtype=jnp.float64)
    s = rho * rho
    u_star = ((r**2 - s) ** 2) / 64.0 + (r**2) * (r**2 - s) / 32.0
    lap_star = (s - r**2) / 4.0
    # 2D disk integrals using radial weights 2*pi*rho drho
    w_rad = 2.0 * math.pi * rho
    u_l2_sq = float(jnp_trapz(w_rad * (u_star ** 2), rho))
    u_l2_rms = math.sqrt(u_l2_sq / (math.pi * r**2))
    # Analytical check: int_{disk} (u*)^2 dx = pi * r^10 / 64^2 * (38 / 15)
    u_l2_sq_analytic = math.pi * (r ** 10) * (38.0 / 15.0) / (64.0 ** 2)
    j_exact = float(jnp_trapz(w_rad * (0.5 * lap_star**2 - u_star), rho))
    j_exact_analytic = -math.pi * (r ** 6) / 96.0

    floors = {}
    for beta in betas:
        beta = float(beta)
        shift = r / (4.0 * beta)
        u_beta = u_star + shift
        rel_l2_num = math.sqrt(float(jnp_trapz(w_rad * ((u_beta - u_star) ** 2), rho)) / u_l2_sq)
        rel_l2_analytic = (math.sqrt(math.pi * r**2) * shift) / math.sqrt(u_l2_sq_analytic)
        j_beta_num = float(jnp_trapz(w_rad * (0.5 * lap_star**2 - u_beta), rho)) + beta * 2.0 * math.pi * r * (shift ** 2)
        j_beta_analytic = j_exact_analytic - math.pi * (r ** 3) / (8.0 * beta)
        bdry_loss_analytic = math.pi * (r ** 3) / (8.0 * (beta ** 2))
        floors[str(int(beta))] = {
            "beta": beta,
            "boundary_shift_u_R": shift,
            "rel_l2_floor_analytic": rel_l2_analytic,
            "rel_l2_floor_quad": rel_l2_num,
            "j_exact_analytic": j_exact_analytic,
            "j_beta_analytic": j_beta_analytic,
            "j_beta_quad": j_beta_num,
            "bdry_loss_floor_analytic": bdry_loss_analytic,
            "rel_diff_floor": abs(rel_l2_analytic - rel_l2_num) / max(rel_l2_analytic, 1e-15),
        }
    return {
        "radius": r,
        "u_l2_sq_analytic": u_l2_sq_analytic,
        "u_l2_rms": u_l2_rms,
        "j_exact_analytic": j_exact_analytic,
        "j_exact_quad": j_exact,
        "betas": floors,
    }


def ordered_layer_specs(n_blocks: int):
    """Return ordered shallow->deep [(name, path_tuple), ...]."""
    specs = [("linearIn", ("linearIn",))]
    for b in range(n_blocks):
        specs.append((f"b{b}.l1", ("blocks", b, "l1")))
        specs.append((f"b{b}.l2", ("blocks", b, "l2")))
    specs.append(("linearOut", ("linearOut",)))
    return specs


def extract_hidden_features(net_params: dict, data: jnp.ndarray, act_fn) -> jnp.ndarray:
    """Compute final residual stream representation y(x) of shape (N, width)."""
    def _phi_single(p, x_pt):
        y = act_fn(x_pt @ p["linearIn"]["w"] + p["linearIn"]["b"])
        for blk in p["blocks"]:
            h = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"])
            h = act_fn(h @ blk["l2"]["w"] + blk["l2"]["b"])
            y = y + h
        return y
    return jax.vmap(_phi_single, in_axes=(None, 0))(net_params, data)


def solve_last_layer_variational(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray, radius: float, penalty: float, act_fn, ridge: float = 1e-10):
    """Exact quadratic variational solve for linearOut.{w,b} keeping hidden layers frozen."""
    xi_j = jnp.asarray(x_int, dtype=jnp.float64)
    xb_j = jnp.asarray(x_bdry, dtype=jnp.float64)
    n_int = int(xi_j.shape[0])
    n_bdry = int(xb_j.shape[0])

    def _phi_vec(p, x_pt):
        y = act_fn(x_pt @ p["linearIn"]["w"] + p["linearIn"]["b"])
        for blk in p["blocks"]:
            h = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"])
            h = act_fn(h @ blk["l2"]["w"] + blk["l2"]["b"])
            y = y + h
        return y

    @jax.jit
    def _phi_and_lap(p, xi, xb):
        def _pt_phi_lap(pt):
            phi = _phi_vec(p, pt)
            # Hessian shape: (width, 2, 2) -> trace over spatial dims gives (width,)
            hess = jax.hessian(lambda q: _phi_vec(p, q))(pt)
            lap_phi = jnp.trace(hess, axis1=1, axis2=2)
            return phi, lap_phi

        phi_int, lap_int = jax.vmap(_pt_phi_lap)(xi)
        phi_bdry = jax.vmap(lambda q: _phi_vec(p, q))(xb)
        return phi_int, lap_int, phi_bdry

    @jax.jit
    def _solve_jnp(phi_int, lap_int, phi_bdry, xb):
        g_bdry = exact(radius, xb).reshape(-1)
        w_dim = int(phi_int.shape[1])
        F = jnp.hstack([phi_int, jnp.ones((n_int, 1), dtype=jnp.float64)])
        A = jnp.hstack([lap_int, jnp.zeros((n_int, 1), dtype=jnp.float64)])
        B = jnp.hstack([phi_bdry, jnp.ones((n_bdry, 1), dtype=jnp.float64)])
        c_int = math.pi * (radius ** 2) / float(n_int)
        c_bc = 2.0 * math.pi * radius * penalty / float(n_bdry)
        H = c_int * (A.T @ A) + 2.0 * c_bc * (B.T @ B)
        rhs = c_int * jnp.sum(F, axis=0) + 2.0 * c_bc * (B.T @ g_bdry)
        H_reg = H + ridge * jnp.eye(w_dim + 1, dtype=jnp.float64)
        coef = jnp.linalg.solve(H_reg, rhs)
        return H, coef

    phi_int, lap_int, phi_bdry = _phi_and_lap(net_params, xi_j, xb_j)
    H, coef = _solve_jnp(phi_int, lap_int, phi_bdry, xb_j)
    w_dim = int(phi_int.shape[1])

    new_params = {
        "linearIn": net_params["linearIn"],
        "blocks": net_params["blocks"],
        "linearOut": {
            "w": coef[:w_dim, None],
            "b": coef[w_dim : w_dim + 1],
        },
    }
    cond_h = jnp_cond(H) if bool(jnp.all(jnp.isfinite(H))) else float("inf")
    return new_params, cond_h


def _flat_unit(unit_dict: dict) -> jnp.ndarray:
    return jnp_flat_unit_grad(unit_dict)


def _compute_window_metrics(
    specs,
    g_tot_win,
    g_int_win,
    g_bc_win,
    cur_params,
    pre_params,
    prev_ckpt_params,
    hidden_feat: jnp.ndarray,
):
    eps = 1e-12
    # SVD of [phi, 1] feature matrix
    hf_j = jnp.asarray(hidden_feat, dtype=jnp.float64)
    feat_aug = jnp.hstack([hf_j, jnp.ones((int(hf_j.shape[0]), 1), dtype=jnp.float64)])
    svals = jnp.linalg.svd(feat_aug, compute_uv=False)
    smax = float(svals[0]) if int(svals.shape[0]) > 0 else 0.0
    smin = float(svals[-1]) if int(svals.shape[0]) > 0 else 0.0
    feat_cond = (smax / max(smin, 1e-15)) if smax > 0.0 else float("inf")
    eff_rank_1e3 = int(jnp.sum(svals > 1e-3 * smax))
    eff_rank_1e6 = int(jnp.sum(svals > 1e-6 * smax))

    layers = {}
    for name, path in specs:
        cur_u = _get_at(cur_params, path)
        pre_u = _get_at(pre_params, path)
        prv_u = _get_at(prev_ckpt_params, path)

        cur_w = jnp.ravel(jnp.asarray(cur_u["w"], dtype=jnp.float64))
        cur_b = jnp.ravel(jnp.asarray(cur_u["b"], dtype=jnp.float64))
        cur_all = jnp.concatenate([cur_w, cur_b])

        pre_all = _flat_unit(pre_u)
        prv_all = _flat_unit(prv_u)

        gw_seq = jnp.stack([jnp.ravel(jnp.asarray(_get_at(g, path)["w"], dtype=jnp.float64)) for g in g_tot_win], axis=0)
        gb_seq = jnp.stack([jnp.ravel(jnp.asarray(_get_at(g, path)["b"], dtype=jnp.float64)) for g in g_tot_win], axis=0)
        ga_seq = jnp.concatenate([gw_seq, gb_seq], axis=1)

        gi_seq = jnp.stack([_flat_unit(_get_at(g, path)) for g in g_int_win], axis=0)
        gbc_seq = jnp.stack([_flat_unit(_get_at(g, path)) for g in g_bc_win], axis=0)

        def _snr(seq):
            mean_v = jnp.mean(seq, axis=0)
            signal = float(jnp.linalg.norm(mean_v))
            noise = float(jnp.sqrt(jnp.mean(jnp.sum(jnp.square(seq - mean_v), axis=1))))
            return signal / (noise + eps)

        # Sign flip rate across consecutive steps (strict opposite sign to ignore exact zero gradients)
        if int(ga_seq.shape[0]) >= 2:
            sign_flip_all = float(jnp.mean((ga_seq[1:] * ga_seq[:-1]) < 0.0))
            sign_flip_w = float(jnp.mean((gw_seq[1:] * gw_seq[:-1]) < 0.0))
            sign_flip_b = float(jnp.mean((gb_seq[1:] * gb_seq[:-1]) < 0.0))
        else:
            sign_flip_all = sign_flip_w = sign_flip_b = 0.0

        # Interior vs boundary norms & cosine alignment (per-step mean)
        ni = jnp.linalg.norm(gi_seq, axis=1)
        nb = jnp.linalg.norm(gbc_seq, axis=1)
        dots = jnp.sum(gi_seq * gbc_seq, axis=1)
        cos_ib = jnp.mean(dots / (ni * nb + eps))

        layers[name] = {
            "param_norm": float(jnp.linalg.norm(cur_all)),
            "w_norm": float(jnp.linalg.norm(cur_w)),
            "b_norm": float(jnp.linalg.norm(cur_b)),
            "rel_disp_pre": float(jnp.linalg.norm(cur_all - pre_all) / (jnp.linalg.norm(pre_all) + eps)),
            "rel_step_change": float(jnp.linalg.norm(cur_all - prv_all) / (jnp.linalg.norm(cur_all) + eps)),
            "grad_norm_total": float(jnp.mean(jnp.linalg.norm(ga_seq, axis=1))),
            "grad_norm_w": float(jnp.mean(jnp.linalg.norm(gw_seq, axis=1))),
            "grad_norm_b": float(jnp.mean(jnp.linalg.norm(gb_seq, axis=1))),
            "grad_norm_int": float(jnp.mean(ni)),
            "grad_norm_bc": float(jnp.mean(nb)),
            "bc_to_int_ratio": float(jnp.mean(nb / (ni + eps))),
            "cos_int_bc": float(cos_ib),
            "snr_total": _snr(ga_seq),
            "snr_w": _snr(gw_seq),
            "snr_b": _snr(gb_seq),
            "sign_flip_total": sign_flip_all,
            "sign_flip_w": sign_flip_w,
            "sign_flip_b": sign_flip_b,
        }

    return {
        "feature_cond": feat_cond,
        "feature_eff_rank_1e3": eff_rank_1e3,
        "feature_eff_rank_1e6": eff_rank_1e6,
        "feature_svals": [float(x) for x in svals],
        "layers": layers,
    }


def run_diagnostic_ad(args):
    os.makedirs(args.output_dir, exist_ok=True)
    kind = args.tag

    floors = compute_penalty_floors(radius=args.radius)
    with open(os.path.join(args.output_dir, "penalty_floor.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(floors, f, indent=2)
    print("Penalty floor summary:")
    for bkey, bd in floors["betas"].items():
        print(
            f"  beta={bkey}: RelL2Floor={bd['rel_l2_floor_analytic']:.6e} | "
            f"J_beta*={bd['j_beta_analytic']:.12f} | BdryLossFloor={bd['bdry_loss_floor_analytic']:.6e}"
        )

    params = {
        "radius": float(args.radius),
        "d": 2,
        "dd": 1,
        "bodyBatch": int(args.body_batch),
        "bdryBatch": int(args.bdry_batch),
        "optimizer": "adam",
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

    rng_key = jax.random.PRNGKey(int(args.seed))
    init_key, pre_key, train_key, eval_key = jax.random.split(rng_key, 4)
    eval_int_key, eval_bdry_key = jax.random.split(eval_key, 2)

    net_params = init_ritz_params(init_key, params)
    pre_loss_txt = os.path.join(args.output_dir, f"pretrain_lossData_{kind}.txt")
    loss_txt = os.path.join(args.output_dir, f"lossData_{kind}.txt")
    best_model_path = os.path.join(args.output_dir, f"best_model_{kind}.pkl")
    last_model_path = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
    with open(loss_txt, "w", encoding="utf-8"):
        pass

    vram_mon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = preTrain(net_params, pre_key, params, pre_loss_txt)
    pretrain_sec = time.time() - t0
    pre_params = net_params
    prev_ckpt_params = pre_params

    act_fn = get_activation(params["activation"])
    r = float(params["radius"])
    penalty = float(params["penalty"])
    opt = _build_base_optimizer(params)
    opt_state = opt.init(net_params)
    resample, eval_rel_err, eval_bdry_err = _make_batch_helpers(params, act_fn)

    def _loss_int_fn(p, d1):
        # Match compute_energy_bc_loss exact interior term
        u_int, lap = jax.vmap(
            lambda pt: point_u_and_laplacian(p, pt, act_fn),
            in_axes=(0,),
        )(d1)
        return jnp.mean(0.5 * lap * lap - u_int) * math.pi * (r ** 2)

    def _loss_bc_fn(p, d2):
        out_bdry = forward_batch(p, d2, act_fn)
        target_b = exact(r, d2)
        return jnp.mean((out_bdry - target_b) ** 2) * penalty * 2.0 * math.pi * r

    def _loss_fn(p, d1, d2):
        return compute_energy_bc_loss(p, d1, d2, r, penalty, act_fn)

    @jax.jit
    def _step_fast(p, st, d1, d2, lr_t):
        loss, grads = jax.value_and_grad(_loss_fn)(p, d1, d2)
        upd, new_st = opt.update(grads, st, p)
        upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
        new_p = optax.apply_updates(p, upd)
        return new_p, new_st, loss

    @jax.jit
    def _step_diag(p, st, d1, d2, lr_t):
        loss, grads = jax.value_and_grad(_loss_fn)(p, d1, d2)
        g_int = jax.grad(_loss_int_fn)(p, d1)
        g_bc = jax.grad(_loss_bc_fn)(p, d2)
        upd, new_st = opt.update(grads, st, p)
        upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
        new_p = optax.apply_updates(p, upd)
        return new_p, new_st, loss, grads, g_int, g_bc

    @jax.jit
    def _feat_fn(p, data):
        return extract_hidden_features(p, data, act_fn)

    val_int_key, val_bdry_key, tkey = jax.random.split(train_key, 3)
    val_n = min(int(params["numQuad"]), 8192)
    val_bdry_n = min(int(params["bdryBatch"]) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, r, val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, r, val_bdry_n)
    data1, data2, key = resample(tkey)

    specs = ordered_layer_specs(int(params["nBlocks"]))
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    sample_step = int(params["sampleStep"])
    diag_window = int(args.diag_window)

    g_tot_win, g_int_win, g_bc_win = [], [], []
    diag_records = []
    best_error = float("inf")

    train_vram_mon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    for step in range(total_steps):
        lr_t = jnp.asarray(
            _lr_at_step(
                float(params["lr"]), step, int(params["step_size"]), float(params["gamma"]),
                params["lr_schedule"], total_steps, float(params["min_lr"])
            ),
            dtype=jnp.float64,
        )
        in_win = (step % write_step) >= max(0, write_step - diag_window)
        if in_win:
            net_params, opt_state, loss_arr, grads, g_int, g_bc = _step_diag(
                net_params, opt_state, data1, data2, lr_t
            )
            g_tot_win.append(grads)
            g_int_win.append(g_int)
            g_bc_win.append(g_bc)
        else:
            net_params, opt_state, loss_arr = _step_fast(net_params, opt_state, data1, data2, lr_t)

        if (step + 1) % write_step == 0:
            loss_val = float(loss_arr)
            best_error = _save_and_log(
                net_params, val_data, val_bdry, loss_val, step + 1, best_error,
                loss_txt, best_model_path, kind, eval_rel_err, eval_bdry_err
            )
            cur_host = net_params
            hidden_feat = _feat_fn(net_params, val_data)
            snap = _compute_window_metrics(
                specs, g_tot_win, g_int_win, g_bc_win, cur_host, pre_params, prev_ckpt_params, hidden_feat
            )
            snap["step"] = step + 1
            snap["lr"] = float(lr_t)
            snap["loss"] = loss_val
            snap["val_error"] = float(eval_rel_err(net_params, val_data))
            snap["val_bdry_loss"] = float(eval_bdry_err(net_params, val_bdry))

            # Run variational last-layer solve every 5000 steps (or final step) to quantify representation readiness
            if (step + 1) % 5000 == 0 or (step + 1) == total_steps:
                ll_params, cond_h = solve_last_layer_variational(
                    net_params, val_data, val_bdry, r, penalty, act_fn
                )
                snap["lls_val_error"] = float(eval_rel_err(ll_params, val_data))
                snap["lls_val_bdry_loss"] = float(eval_bdry_err(ll_params, val_bdry))
                snap["lls_hess_cond"] = cond_h
                print(
                    f"[{kind}] Step {step+1} LLS: val_err={snap['lls_val_error']:.6e} "
                    f"(vs Adam {snap['val_error']:.6e}), cond(H)={cond_h:.3e}"
                )

            diag_records.append(snap)
            g_tot_win.clear()
            g_int_win.clear()
            g_bc_win.clear()
            prev_ckpt_params = cur_host

        if (step + 1) % sample_step == 0:
            data1, data2, key = resample(key)

    train_sec = time.time() - t1
    train_peak_vram = train_vram_mon.stop()
    save_params(net_params, last_model_path)

    best_params = load_params(best_model_path) if os.path.exists(best_model_path) else net_params
    last_params = net_params

    test_err_best = evaluate(best_params, eval_int_key, params)
    test_bdry_best = evaluate_boundary(best_params, eval_bdry_key, params)
    test_err_last = evaluate(last_params, eval_int_key, params)
    test_bdry_last = evaluate_boundary(last_params, eval_bdry_key, params)

    # Fair unsupervised Variational Last-Layer Solve on fixed quadrature grid from val/eval? Use independent solve key!
    solve_k1, solve_k2 = jax.random.split(jax.random.PRNGKey(int(args.seed) + 99991), 2)
    solve_xi = generateData.sampleFromDisk(solve_k1, r, min(int(params["numQuad"]), 16384))
    solve_xb = generateData.sampleFromSurface(solve_k2, r, min(int(params["numQuad"]), 4096))

    lls_best, cond_best = solve_last_layer_variational(best_params, solve_xi, solve_xb, r, penalty, act_fn)
    lls_last, cond_last = solve_last_layer_variational(last_params, solve_xi, solve_xb, r, penalty, act_fn)
    lls_test_err_best = evaluate(lls_best, eval_int_key, params)
    lls_test_bdry_best = evaluate_boundary(lls_best, eval_bdry_key, params)
    lls_test_err_last = evaluate(lls_last, eval_int_key, params)
    lls_test_bdry_last = evaluate_boundary(lls_last, eval_bdry_key, params)

    peak_vram = vram_mon.stop()
    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    best_val_err, final_loss = summarize_loss_file(loss_txt)

    metrics = {
        "kind": kind,
        "seed": int(args.seed),
        "decay": float(args.decay),
        "grad_clip": float(args.grad_clip),
        "penalty": penalty,
        "train_steps": total_steps,
        "pretrain_sec": pretrain_sec,
        "train_sec": train_sec,
        "test_error": test_err_best,
        "ln_test_error": math.log(max(test_err_best, 1e-15)),
        "best_val_error": best_val_err,
        "test_bdry_loss": test_bdry_best,
        "final_loss": final_loss,
        "test_error_last": test_err_last,
        "test_bdry_loss_last": test_bdry_last,
        "lls_test_error_best": lls_test_err_best,
        "lls_test_bdry_loss_best": lls_test_bdry_best,
        "lls_cond_best": cond_best,
        "lls_test_error_last": lls_test_err_last,
        "lls_test_bdry_loss_last": lls_test_bdry_last,
        "lls_cond_last": cond_last,
        "peak_vram_mib": peak_vram,
        "train_peak_vram_mib": train_peak_vram,
        "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{kind}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.output_dir, f"diag_{kind}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"params": params, "summary": metrics, "checkpoints": diag_records}, f, indent=2)
    print(
        f"[{kind}] DONE | PureTestErr(best)={test_err_best:.6e} | LLS(best)={lls_test_err_best:.6e} | "
        f"LLS(last)={lls_test_err_last:.6e} | TrainTime={train_sec:.2f}s"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--pre-lr", type=float, default=0.01)
    p.add_argument("--lr-schedule", choices=["step", "cosine"], default="step")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--step-size", type=int, default=5000)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--penalty", type=float, default=2000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=50000)
    p.add_argument("--write-step", type=int, default=500)
    p.add_argument("--sample-step", type=int, default=10)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=8)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--activation", default="tanh")
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--diag-window", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--floors-only", action="store_true")
    args = p.parse_args()
    if args.floors_only:
        print(json.dumps(compute_penalty_floors(radius=args.radius), indent=2))
        return
    if not args.tag or not args.output_dir:
        p.error("--tag and --output-dir are required unless --floors-only is set")
    run_diagnostic_ad(args)


if __name__ == "__main__":
    main()
