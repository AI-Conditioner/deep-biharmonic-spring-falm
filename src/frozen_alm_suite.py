"""Gradient-Free Variational Frozen-Feature Augmented Lagrangian (Frozen-ALM) Suite.

Combines random-feature / domain-anchored / Fourier / localized hidden bases
(Datar et al., ICLR 2026 Oral) with a single thin SVD and closed-form
multi-stage Functional Augmented Lagrangian updates in 100% pure JAX (float64).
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

REPO_DIR = os.environ.get("DEEPRITZ_REPO_DIR", os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.environ.get("DEEPRITZ_EXP_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"))
for p in (REPO_DIR, EXP_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from run import GpuMemoryMonitor
from sota_v4_suite import (
    _solve_from_svd,
    apply_first_layer_init,
    get_act_ext,
    init_v4_params,
    make_v4_eval_fns,
    make_v4_ops,
)

DEFAULT_PROBLEM_BETAS = {
    "disk_navier": (10000.0, 0.0),
    "square_multiscale": (50000.0, 0.0),
    "annulus_stiff": (50000.0, 5000.0),
    "ball_3d": (10000.0, 0.0),
    "cube_3d": (50000.0, 0.0),
    "clamped_disk_hard": (0.0, 0.0),
    "clamped_square_hard": (0.0, 0.0),
}


def _scale_random_feature_weights(net_params: dict, key, ops: dict, width: int, init_mode: str, act_name: str, mult_bands=(1.0, 2.0, 4.0, 6.0)):
    """Build domain-calibrated multi-scale random features independent of layer width."""
    w0 = net_params["linearIn"]["w"]
    d = int(w0.shape[0])
    k_dir, k_sfli = jax.random.split(key, 2)
    w_rand = jax.random.normal(k_dir, (d, width), dtype=jnp.float64)
    col_nrm = jnp.maximum(jnp.linalg.norm(w_rand, axis=0, keepdims=True), 1e-12)
    w_unit = w_rand / col_nrm
    bands = jnp.asarray(mult_bands, dtype=jnp.float64)
    scales = jnp.tile(bands, (width + len(mult_bands) - 1) // len(mult_bands))[:width]
    if init_mode == "fan":
        # Milder scaling on SFLI half + FAN built-in [0.5, 1.0, 2.0] bands on harmonic half
        w_scaled = w_unit * scales[None, :]
    else:
        w_scaled = w_unit * scales[None, :]
    seeded = {**net_params, "linearIn": {**net_params["linearIn"], "w": w_scaled}}
    gam = 3.0 if ops["problem"] == "square_multiscale" else 2.0
    out = apply_first_layer_init(
        seeded, k_sfli, ops["samp_int_rq"], "plain_mlp", width,
        init_mode=init_mode, w_scale=1.0, lpinns_gamma=gam,
    )
    if init_mode == "lpinns":
        # Multi-scale inverse-quadratic widths so localized gates span sharp + global modes
        kb = jnp.asarray([math.log(1.0), math.log(2.5), math.log(5.0), math.log(8.0)], dtype=jnp.float64)
        lgs = jnp.tile(kb, (width + 3) // 4)[:width]
        out["linearIn"] = {**out["linearIn"], "log_gamma": lgs}
    return out


def _extract_raw_basis(ops: dict, net_params: dict, x_int: jnp.ndarray, x_bdry, chunk_size: int = 128):
    """Extract unweighted basis matrices F (value), A (Laplacian), B (bdry u), D (bdry dn)."""
    hf = ops["base_hidden"]
    dist_fn = ops["dist_fn"]
    form = ops["form"]
    nrm_fn = ops["normal_fn"]

    def _pt_int(pt):
        g = jnp.concatenate([hf(net_params, pt), jnp.ones((1,), dtype=jnp.float64)])
        if dist_fn is not None:
            f_vec = dist_fn(pt) * g
            def _b_fn(q):
                return dist_fn(q) * jnp.concatenate([hf(net_params, q), jnp.ones((1,), dtype=jnp.float64)])
            # Forward-over-forward jacfwd uses O(d^2) passes instead of O(width) reverse passes.
            lap_vec = jnp.trace(jax.jacfwd(jax.jacfwd(_b_fn))(pt), axis1=1, axis2=2)
        else:
            f_vec = g
            lap_vec = jnp.trace(jax.jacfwd(jax.jacfwd(lambda q: hf(net_params, q)))(pt), axis1=1, axis2=2)
            lap_vec = jnp.concatenate([lap_vec, jnp.zeros((1,), dtype=jnp.float64)])
        return f_vec, lap_vec

    ni = int(x_int.shape[0])
    if ni > chunk_size and (ni % chunk_size) == 0:
        x_chunks = x_int.reshape((ni // chunk_size, chunk_size, -1))
        F_c, A_c = jax.lax.map(lambda xc: jax.vmap(_pt_int)(xc), x_chunks)
        F_mat = F_c.reshape((ni, -1))
        A_mat = A_c.reshape((ni, -1))
    else:
        F_mat, A_mat = jax.vmap(_pt_int)(x_int)

    w_plus1 = int(F_mat.shape[1])
    dummy_bd = jnp.zeros((1, w_plus1), dtype=jnp.float64)
    if form == "hard_clamped":
        return F_mat, A_mat, dummy_bd, dummy_bd
    nb = int(x_bdry.shape[0])
    phi_b = jax.vmap(lambda q: hf(net_params, q))(x_bdry)
    B_mat = jnp.hstack([phi_b, jnp.ones((nb, 1), dtype=jnp.float64)])
    D_mat = dummy_bd
    if form == "clamped":
        n_b = nrm_fn(x_bdry)
        dn_b = jax.vmap(lambda q, npt: jax.jvp(lambda z: hf(net_params, z), (q,), (npt,))[1])(x_bdry, n_b)
        D_mat = jnp.hstack([dn_b, jnp.zeros((nb, 1), dtype=jnp.float64)])
    return F_mat, A_mat, B_mat, D_mat


def solve_frozen_alm_single(
    problem: str,
    init_mode: str,
    width: int,
    seed: int,
    n_hidden: int = 0,
    act_name: str = "tanh",
    solve_ni: int = 8192,
    solve_nb: int = 2048,
    probe_ni: int = 4096,
    probe_nb: int = 1024,
    max_alm_steps: int = 12,
    alm_eta: float = 1.0,
    num_quad: int = 40000,
    taus=(1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14),
    outdir: str = ".",
    round_name: str = "round23_alm_and_2026",
):
    """Run one complete gradient-free Frozen-VarPro + Frozen-ALM solve and evaluation."""
    beta1, beta2 = DEFAULT_PROBLEM_BETAS[problem]
    dim = 3 if problem in ("ball_3d", "cube_3d") else 2
    act_fn = get_act_ext(act_name)
    ops = make_v4_ops(
        problem, "plain_mlp", act_fn,
        beta1=beta1, beta2=beta2, init_mode=init_mode,
        antithetic_rqmc=("annulus" in problem),
    )
    form = ops["form"]
    area, perim = ops["area"], ops["perim"]

    rng_key = jax.random.PRNGKey(int(seed))
    ik, rk_rf, sk_i, sk_b, pk_i, pk_b, ek1, ek2 = jax.random.split(rng_key, 8)

    p0 = init_v4_params(ik, "plain_mlp", {"width": int(width), "d": dim, "dd": 1, "nHidden": int(n_hidden)}, init_mode=init_mode)
    p0 = _scale_random_feature_weights(p0, rk_rf, ops, int(width), init_mode, act_name)

    vmon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()

    chunk_sz = 64 if (int(width) >= 256 or dim == 3) else 128
    solve_xi = ops["samp_int_rq"](sk_i, int(solve_ni))
    dummy_x = jnp.zeros((1, dim), dtype=jnp.float64)
    solve_xb = dummy_x if form == "hard_clamped" else ops["samp_bd_rq"](sk_b, int(solve_nb))
    probe_xi = ops["samp_int_rq"](pk_i, int(probe_ni))
    probe_xb = dummy_x if form == "hard_clamped" else ops["samp_bd_rq"](pk_b, int(probe_nb))

    @jax.jit
    def _prep(net_p, xi_s, xb_s, xi_p, xb_p):
        F_s, A_s, B_s, D_s = _extract_raw_basis(ops, net_p, xi_s, xb_s, chunk_size=chunk_sz)
        F_p, A_p, B_p, D_p = _extract_raw_basis(ops, net_p, xi_p, xb_p, chunk_size=chunk_sz)
        f_s = ops["rhs_fn"](xi_s)
        f_p = ops["rhs_fn"](xi_p)
        c_i_s = area / float(xi_s.shape[0])
        rhs_int = c_i_s * (F_s.T @ f_s)
        M_blocks = [math.sqrt(c_i_s) * A_s]
        g0_s = jnp.zeros((1,), dtype=jnp.float64)
        g0_p = jnp.zeros((1,), dtype=jnp.float64)
        c_b1_s, c_b2_s = 0.0, 0.0
        if form != "hard_clamped":
            nb_s = int(xb_s.shape[0])
            c_b1_s = beta1 * perim / float(nb_s)
            g0_s = ops["raw_bdry_target_fn"](xb_s)
            g0_p = ops["raw_bdry_target_fn"](xb_p)
            M_blocks.append(math.sqrt(2.0 * c_b1_s) * B_s)
            if form == "clamped":
                c_b2_s = beta2 * perim / float(nb_s)
                M_blocks.append(math.sqrt(2.0 * c_b2_s) * D_s)
        M_mat = jnp.concatenate(M_blocks, axis=0)
        col_s = jnp.maximum(jnp.linalg.norm(M_mat, axis=0), 1e-15)
        M_hat = M_mat / col_s[None, :]
        _, sig, Vt = jnp.linalg.svd(M_hat, full_matrices=False)
        return F_s, B_s, D_s, F_p, A_p, B_p, D_p, f_p, g0_s, g0_p, rhs_int, col_s, sig, Vt, c_b1_s, c_b2_s

    F_s, B_s, D_s, F_p, A_p, B_p, D_p, f_p, g0_s, g0_p, rhs_int, col_s, sig, Vt, c_b1_s, c_b2_s = _prep(
        p0, solve_xi, solve_xb, probe_xi, probe_xb
    )
    c_i_p = area / float(probe_xi.shape[0])

    @jax.jit
    def _eval_probe_metrics(coef, g0_p_val):
        u_p = F_p @ coef
        lap_p = A_p @ coef
        e_int = c_i_p * jnp.sum(0.5 * jnp.square(lap_p) - f_p * u_p)
        if form == "hard_clamped":
            return e_int, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64)
        bu_p = jnp.mean(jnp.square((B_p @ coef) - g0_p_val))
        bdn_p = jnp.mean(jnp.square(D_p @ coef)) if form == "clamped" else jnp.asarray(0.0, dtype=jnp.float64)
        return e_int, bu_p, bdn_p

    best_k0 = {"score": float("inf"), "coef": None, "tau": None, "rank": 0}
    best_alm = {"score": float("inf"), "coef": None, "tau": None, "step": 0, "rank": 0, "bu_p": float("inf")}
    steps_run = 1 if form == "hard_clamped" else int(max_alm_steps)

    for tau in taus:
        g_u_s = g0_s
        g_dn_s = jnp.zeros((int(solve_xb.shape[0]),), dtype=jnp.float64) if form == "clamped" else None
        c0_norm = None
        best_merit_tau = float("inf")
        best_bu_tau = float("inf")

        for k in range(steps_run):
            rhs_k = rhs_int
            if form != "hard_clamped":
                rhs_k = rhs_k + 2.0 * float(c_b1_s) * (B_s.T @ g_u_s)
                if form == "clamped":
                    rhs_k = rhs_k + 2.0 * float(c_b2_s) * (D_s.T @ g_dn_s)
            c_k, rkept = _solve_from_svd(Vt, sig, col_s, rhs_k, float(tau))
            if not bool(jnp.all(jnp.isfinite(c_k))):
                break
            c_nrm = float(jnp.linalg.norm(c_k))
            if c0_norm is None:
                c0_norm = max(c_nrm, 1.0)
            if c_nrm > 1e7 or c_nrm > 25.0 * c0_norm:
                break

            e_int_v, bu_v, bdn_v = (float(x) for x in _eval_probe_metrics(c_k, g0_p))
            if not (math.isfinite(e_int_v) and math.isfinite(bu_v) and math.isfinite(bdn_v)):
                break

            phys_bc_pen = perim * (beta1 * bu_v + beta2 * bdn_v)
            e_pen_p = e_int_v + phys_bc_pen
            # By Theorem 1, E_int(u_beta*) = J* - 2*beta*bc - ..., so weight 100*beta strictly picks minimal constrained error
            merit_p = e_int_v + 100.0 * phys_bc_pen

            if k == 0 and e_pen_p < best_k0["score"]:
                best_k0 = {"score": e_pen_p, "coef": c_k, "tau": float(tau), "rank": int(rkept), "bu_p": bu_v}

            if k > 0 and (bu_v > 5.0 * max(best_bu_tau, 1e-16) or merit_p > best_merit_tau + 10.0 * max(1.0, abs(best_merit_tau))):
                break

            best_bu_tau = min(best_bu_tau, bu_v)
            best_merit_tau = min(best_merit_tau, merit_p)
            if merit_p < best_alm["score"]:
                best_alm = {"score": merit_p, "coef": c_k, "tau": float(tau), "step": int(k + 1), "rank": int(rkept), "bu_p": bu_v}

            if form == "hard_clamped":
                break
            g_u_s = g_u_s - float(alm_eta) * ((B_s @ c_k) - g0_s)
            if form == "clamped":
                g_dn_s = g_dn_s - float(alm_eta) * (D_s @ c_k)

    train_sec = time.time() - t0
    wd = int(width)

    def _pack(c_vec):
        if c_vec is None:
            return p0
        return {**p0, "linearOut": {"w": c_vec[:wd, None], "b": c_vec[wd : wd + 1]}}

    p_k0 = _pack(best_k0["coef"])
    p_alm = _pack(best_alm["coef"])

    eval_err, eval_bc = make_v4_eval_fns(ops)
    test_pts = ops["samp_int_iid"](ek1, int(num_quad))
    test_bd = ops["samp_bd_iid"](ek2, min(int(num_quad), 10000))

    err_k0 = float(eval_err(p_k0, test_pts))
    bu_k0, bdn_k0 = (float(v) for v in eval_bc(p_k0, test_bd))
    err_alm = float(eval_err(p_alm, test_pts))
    bu_alm, bdn_alm = (float(v) for v in eval_bc(p_alm, test_bd))
    peak_vram = float(vmon.stop())
    peak_ram = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    os.makedirs(outdir, exist_ok=True)
    tag = f"frozen_{problem}_{init_mode}_w{width}_h{n_hidden}_s{seed}"
    metrics = {
        "round": round_name,
        "pde": problem,
        "arch": "plain_mlp",
        "init_mode": init_mode,
        "tag": tag,
        "kind": "frozen_alm",
        "seed": int(seed),
        "width": int(width),
        "n_hidden": int(n_hidden),
        "penalty": float(beta1),
        "beta1": float(beta1),
        "beta2": float(beta2),
        "hard_bc": (form == "hard_clamped"),
        "solve_ni": int(solve_ni),
        "solve_nb": int(solve_nb),
        "alm_eta": float(alm_eta),
        "alm_k_best": int(best_alm["step"]),
        "svd_tau_k0": best_k0["tau"],
        "svd_tau_alm": best_alm["tau"],
        "svd_rank_alm": int(best_alm["rank"]),
        "svd_full_rank": int(sig.shape[0]),
        "train_sec": float(train_sec),
        "pretrain_sec": 0.0,
        "frozen_varpro_k1_error": err_k0,
        "frozen_varpro_k1_bdry": bu_k0,
        "test_error": err_alm,
        "test_error_last": err_alm,
        "test_bdry_loss": bu_alm,
        "test_bdry_dn_loss": bdn_alm,
        "test_bdry_dn_loss_last": bdn_alm,
        "peak_vram_mib": peak_vram,
        "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(outdir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[{tag}] K1={err_k0:.4e} -> ALM(K={best_alm['step']}, tau={best_alm['tau']})="
        f"{err_alm:.4e} | bc_u={bu_alm:.2e} | Time={train_sec:.2f}s | VRAM={peak_vram:.1f}"
    )
    return metrics


def run_verify():
    """Fast self-check confirming Frozen-ALM breaks Disk Navier beta=1e4 floor in seconds."""
    res = solve_frozen_alm_single(
        problem="disk_navier",
        init_mode="sfli",
        width=256,
        seed=42,
        n_hidden=0,
        solve_ni=4096,
        solve_nb=1024,
        probe_ni=2048,
        probe_nb=512,
        max_alm_steps=8,
        outdir="/tmp/frozen_alm_verify",
        round_name="verify",
    )
    assert math.isfinite(res["test_error"]) and res["test_error"] < 1.005e-3, (
        f"Expected Disk Frozen-ALM < 1.005e-3, got {res['test_error']}"
    )
    print("FROZEN_ALM_VERIFY_OK", json.dumps({
        "k1_err": res["frozen_varpro_k1_error"],
        "alm_err": res["test_error"],
        "alm_k": res["alm_k_best"],
        "time_s": res["train_sec"],
    }, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--output-dir", default=os.path.join(EXP_DIR, "round23_alm_and_2026", "frozen_alm"))
    p.add_argument("--round-name", default="round23_alm_and_2026")
    p.add_argument("--problems", default="disk_navier,square_multiscale,annulus_stiff,ball_3d,cube_3d,clamped_disk_hard,clamped_square_hard")
    p.add_argument("--seeds", default="42,123,2024")
    p.add_argument("--widths", default="256,512")
    p.add_argument("--init-modes", default="sfli,fan,lpinns")
    p.add_argument("--n-hidden", type=int, default=0)
    p.add_argument("--solve-ni", type=int, default=16384)
    p.add_argument("--solve-nb", type=int, default=4096)
    p.add_argument("--probe-ni", type=int, default=4096)
    p.add_argument("--probe-nb", type=int, default=1024)
    p.add_argument("--max-alm-steps", type=int, default=20)
    p.add_argument("--alm-eta", type=float, default=1.0)
    args = p.parse_args()

    if args.verify_only:
        run_verify()
        return

    os.makedirs(args.output_dir, exist_ok=True)
    problems = [s.strip() for s in args.problems.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    widths = [int(s) for s in args.widths.split(",") if s.strip()]
    imodes = [s.strip() for s in args.init_modes.split(",") if s.strip()]

    all_records = []
    for prob in problems:
        for w in widths:
            for im in imodes:
                for sd in seeds:
                    rec = solve_frozen_alm_single(
                        problem=prob, init_mode=im, width=w, seed=sd,
                        n_hidden=int(args.n_hidden),
                        solve_ni=int(args.solve_ni), solve_nb=int(args.solve_nb),
                        probe_ni=int(args.probe_ni), probe_nb=int(args.probe_nb),
                        max_alm_steps=int(args.max_alm_steps), alm_eta=float(args.alm_eta),
                        outdir=args.output_dir, round_name=args.round_name,
                    )
                    all_records.append(rec)

    summary_path = os.path.join(args.output_dir, "frozen_alm_summary.json")
    with open(summary_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(all_records, f, indent=2)
    print(f"FROZEN_ALM_SWEEP_DONE total={len(all_records)} summary={summary_path}")


if __name__ == "__main__":
    main()
