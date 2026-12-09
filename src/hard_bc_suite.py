"""Hard-Enforced Boundary Ansatz vs Soft Penalty & Probe-Always Stiff Annulus Suite.

Tests distance-function hard-BC architectures u(x) = d(x) * u_tilde(x) with zero penalty bias
across AD, Muon, L-BFGS-B, and SPRING-QMC v3 (Disk Navier, Clamped Disk, Clamped Square), plus
high-stiffness multiply-connected Annulus (beta1=5e5, beta2=5e4) with continuous probe guarding.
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
from jax_functional import jnp_cond, pure_jax_lbfgs, select_ucb_regime
from pde_core import errorFun, exact, load_params, rough, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _get_at, _lr_at_step, _set_at
from spring_suite import (
    _build_spring_regimes,
    _make_safe_varpro,
    make_arch_ops,
    sample_rqmc_disk,
)
from spring_v3_suite import get_act_ext
from sota_suite import _global_clip_tree, _newton_schulz_5
from pde2_suite import sample_square_bdry_iid, sample_square_iid, sample_square_rqmc
from clamped_pde3_suite import (
    _make_clamped_helpers,
    _make_clamped_varpro_solver,
    cl_disk_exact,
    cl_disk_normals,
    cl_disk_rhs,
    cl_disk_rough,
    cl_sq_exact,
    cl_sq_normals,
    cl_sq_rhs,
    cl_sq_rough,
    clamped_pretrain,
    train_cl_first_order,
    verify_clamped_math,
)
from annulus_multiscale_suite import make_pde5_ops


def _disk_ones(pts: jnp.ndarray) -> jnp.ndarray:
    return jnp.ones((pts.shape[0],), dtype=jnp.float64)


def make_hard_bc_ops(problem: str, arch: str, act_fn) -> dict:
    """Build hard-BC ops wrapper where u(x) = d(x) * u_tilde(x) satisfies homogeneous BCs identically."""
    base = make_arch_ops(arch, act_fn, 1.0, 0.0)

    if problem == "disk_navier_hard":
        dist_fn = lambda pt: 1.0 - jnp.sum(jnp.square(pt))
        rhs_fn, exact_fn, rough_fn = _disk_ones, lambda pts: exact(1.0, pts), lambda pts: rough(1.0, pts)
        area, is_clamped = math.pi, False
        nrm_fn = cl_disk_normals
        samp_int_rq = lambda k, n: sample_rqmc_disk(k, 1.0, n)
        samp_int_iid = lambda k, n: generateData.sampleFromDisk(k, 1.0, n)
        samp_bd_iid = lambda k, n: generateData.sampleFromSurface(k, 1.0, n)
    elif problem == "clamped_disk_hard":
        dist_fn = lambda pt: (1.0 - jnp.sum(jnp.square(pt))) ** 2
        rhs_fn, exact_fn, rough_fn = cl_disk_rhs, cl_disk_exact, cl_disk_rough
        area, is_clamped = math.pi, True
        nrm_fn = cl_disk_normals
        samp_int_rq = lambda k, n: sample_rqmc_disk(k, 1.0, n)
        samp_int_iid = lambda k, n: generateData.sampleFromDisk(k, 1.0, n)
        samp_bd_iid = lambda k, n: generateData.sampleFromSurface(k, 1.0, n)
    elif problem == "clamped_square_hard":
        dist_fn = lambda pt: (16.0 * pt[0] * (1.0 - pt[0]) * pt[1] * (1.0 - pt[1])) ** 2
        rhs_fn, exact_fn, rough_fn = cl_sq_rhs, cl_sq_exact, cl_sq_rough
        area, is_clamped = 1.0, True
        nrm_fn = cl_sq_normals
        samp_int_rq = sample_square_rqmc
        samp_int_iid = sample_square_iid
        samp_bd_iid = sample_square_bdry_iid
    else:
        raise ValueError(f"Unsupported hard-BC problem: {problem}")

    base_scalar = base["forward_scalar"]
    hidden_features = base["hidden_features"]

    def forward_scalar(net_params: dict, pt: jnp.ndarray) -> jnp.ndarray:
        return dist_fn(pt) * base_scalar(net_params, pt)

    def forward_batch(net_params: dict, pts: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, pts)[:, None]

    def point_u_and_laplacian(net_params: dict, pt: jnp.ndarray):
        u_fn = lambda q: forward_scalar(net_params, q)
        return u_fn(pt), jnp.trace(jax.hessian(u_fn)(pt))

    def point_normal_deriv(net_params: dict, pt: jnp.ndarray, nrm: jnp.ndarray) -> jnp.ndarray:
        return jnp.dot(jax.grad(lambda q: forward_scalar(net_params, q))(pt), nrm)

    def energy_bc_loss(net_params: dict, x_int: jnp.ndarray, _x_bdry: jnp.ndarray = None) -> jnp.ndarray:
        u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
        f_int = rhs_fn(x_int)
        return jnp.mean(0.5 * lap * lap - f_int * u_int) * area

    return {
        "problem": problem,
        "arch": arch,
        "area": area,
        "is_clamped": is_clamped,
        "dist_fn": dist_fn,
        "rhs_fn": rhs_fn,
        "exact_fn": exact_fn,
        "rough_fn": rough_fn,
        "normal_fn": nrm_fn,
        "samp_int_rq": samp_int_rq,
        "samp_int_iid": samp_int_iid,
        "samp_bd_iid": samp_bd_iid,
        "init_fn": base["init_fn"],
        "hidden_features": hidden_features,
        "layer_stack": base["layer_stack"],
        "layer_specs": base["layer_specs"],
        "forward_scalar": forward_scalar,
        "forward_batch": forward_batch,
        "point_u_and_laplacian": point_u_and_laplacian,
        "point_normal_deriv": point_normal_deriv,
        "energy_bc_loss": energy_bc_loss,
    }


def _make_hard_varpro_solver(ops: dict, ridge: float = 1e-8):
    """Exact closed-form last-layer linear solve on the hard-BC interior variational energy."""
    hidden_features = ops["hidden_features"]
    dist_fn = ops["dist_fn"]
    rhs_fn = ops["rhs_fn"]
    area = ops["area"]

    @jax.jit
    def _solve(net_params, x_int, _x_bdry):
        def _pt_basis_and_lap(pt):
            g = jnp.concatenate([hidden_features(net_params, pt), jnp.ones((1,), dtype=jnp.float64)])
            f_vec = dist_fn(pt) * g

            def _b_fn(q):
                gq = jnp.concatenate([hidden_features(net_params, q), jnp.ones((1,), dtype=jnp.float64)])
                return dist_fn(q) * gq

            lap_vec = jnp.trace(jax.hessian(_b_fn)(pt), axis1=1, axis2=2)
            return f_vec, lap_vec

        F_mat, A_mat = jax.vmap(_pt_basis_and_lap)(x_int)
        f_int = rhs_fn(x_int)
        ni = x_int.shape[0]
        w_dim = F_mat.shape[1] - 1
        c_int = area / float(ni)
        H = c_int * (A_mat.T @ A_mat)
        rhs = c_int * (F_mat.T @ f_int)
        reg = jnp.maximum(ridge, ridge * jnp.trace(H) / float(w_dim + 1))
        coef = jnp.linalg.solve(H + reg * jnp.eye(w_dim + 1, dtype=jnp.float64), rhs)
        return {**net_params, "linearOut": {"w": coef[:w_dim, None], "b": coef[w_dim : w_dim + 1]}}, H

    return _solve


def verify_hard_bc_math():
    """Verify exact PDE residuals, exact zeroing on boundaries, and VarPro energy monotonicity."""
    cl_checks = verify_clamped_math()
    key = jax.random.PRNGKey(0)
    res = {"clamped_checks": cl_checks}
    for prob in ["disk_navier_hard", "clamped_disk_hard", "clamped_square_hard"]:
        ops = make_hard_bc_ops(prob, "plain_mlp", jnp.tanh)
        params = {"arch": "plain_mlp", "d": 2, "dd": 1, "width": 8, "nHidden": 3, "nBlocks": 2}
        net_p = ops["init_fn"](jax.random.PRNGKey(1), params)
        xb = ops["samp_bd_iid"](key, 128)
        u_b = jnp.abs(ops["forward_batch"](net_p, xb))
        res[f"{prob}_max_ub"] = float(jnp.max(u_b))
        if ops["is_clamped"]:
            nrm = ops["normal_fn"](xb)
            dn = jnp.abs(jax.vmap(ops["point_normal_deriv"], in_axes=(None, 0, 0))(net_p, xb, nrm))
            res[f"{prob}_max_dnb"] = float(jnp.max(dn))
            assert res[f"{prob}_max_dnb"] < 1e-14
        assert res[f"{prob}_max_ub"] < 1e-14

        xi = ops["samp_int_rq"](jax.random.PRNGKey(2), 512)
        e0 = float(ops["energy_bc_loss"](net_p, xi, xb))
        vp = _make_hard_varpro_solver(ops)
        vp_p, H = vp(net_p, xi, xb)
        e1 = float(ops["energy_bc_loss"](vp_p, xi, xb))
        res[f"{prob}_vp_drop"] = e0 - e1
        assert e1 <= e0 + 1e-10
        assert bool(jnp.all(jnp.isfinite(H)))
    return res


def _make_hard_helpers(ops: dict):
    fb, ex = ops["forward_batch"], ops["exact_fn"]
    pt_dn, nrm_fn = ops["point_normal_deriv"], ops["normal_fn"]
    is_clamped = ops["is_clamped"]

    @jax.jit
    def _eval_err(p, pts):
        out, tgt = fb(p, pts), ex(pts)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def _eval_bc(p, xb):
        bu = jnp.mean(jnp.square(fb(p, xb)))
        if is_clamped:
            dn = jax.vmap(pt_dn, in_axes=(None, 0, 0))(p, xb, nrm_fn(xb))
            return bu, jnp.mean(jnp.square(dn))
        return bu, jnp.asarray(0.0, dtype=jnp.float64)

    def eval_err(p, pts):
        return float(_eval_err(p, pts))

    def eval_bc(p, xb):
        bu, bdn = _eval_bc(p, xb)
        return float(bu), float(bdn)

    return eval_err, eval_bc


def _save_log_hard(p, vd, vb, lv, step, be, lp, bp, eval_err, eval_bc):
    err = eval_err(p, vd)
    bu, bdn = eval_bc(p, vb)
    with open(lp, "a", encoding="utf-8") as f:
        f.write(f"{step} {lv} {err} {bu}\n")
    if step % 500 == 0 or step <= 50:
        print(f"Step {step}: Loss={lv:.6f}, Error={err:.6f}, BdryU={bu:.3e}, BdryDn={bdn:.3e}")
    if err < be:
        save_params(p, bp)
        be = err
    return be


def hard_pretrain(ops: dict, net_params: dict, rng_key, params: dict, log_path: str) -> dict:
    """Cosine-scheduled Adam pretraining against smooth analytical shape."""
    fb, rough_fn, samp = ops["forward_batch"], ops["rough_fn"], ops["samp_int_rq"]
    steps = int(params["preStep"])
    batch_sz = int(params["bodyBatch"])
    pre_lr = float(params["preLr"])
    sched = optax.cosine_decay_schedule(init_value=pre_lr, decay_steps=max(1, steps), alpha=0.05)
    opt = optax.adam(learning_rate=sched)
    ost = opt.init(net_params)

    @jax.jit
    def _step(p, os_st, xi):
        def _loss(q):
            return jnp.mean(jnp.square(fb(q, xi) - rough_fn(xi)))
        lv, g = jax.value_and_grad(_loss)(p)
        up, nos = opt.update(g, os_st, p)
        return optax.apply_updates(p, up), nos, lv

    @jax.jit
    def _samp(k):
        k1, kn = jax.random.split(k)
        return samp(k1, batch_sz), kn

    with open(log_path, "w", encoding="utf-8"):
        pass
    xi, key = _samp(rng_key)
    for st in range(steps):
        net_params, ost, lv = _step(net_params, ost, xi)
        if (st + 1) % 10 == 0:
            xi, key = _samp(key)
        if (st + 1) % 500 == 0:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{st + 1} {float(lv):.6f}\n")
    return net_params


def train_hard_first_order(ops: dict, net_params: dict, rng_key, params: dict, outdir: str, kind: str) -> dict:
    """AD or Muon optimizer on pure interior hard-BC energy."""
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    bsz = int(params["bodyBatch"])
    gclip = float(params.get("grad_clip", 1.0))
    ebc = ops["energy_bc_loss"]
    eval_err, eval_bc = _make_hard_helpers(ops)

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    k_vi, k_vb, key = jax.random.split(rng_key, 3)
    vd = ops["samp_int_iid"](k_vi, min(int(params["numQuad"]), 8192))
    vb = ops["samp_bd_iid"](k_vb, 2048)

    if kind == "ad":
        opt = optax.adam(learning_rate=1.0)
        st = opt.init(net_params)

        @jax.jit
        def _step(p, state, xi, lr_s):
            lv, g = jax.value_and_grad(lambda q: ebc(q, xi, vb))(p)
            if gclip > 0.0:
                g = _global_clip_tree(g, gclip)
            up, nst = opt.update(g, state, p)
            return optax.apply_updates(p, jax.tree_util.tree_map(lambda u: lr_s * u, up)), nst, lv
    elif kind == "muon":
        m_buf = jax.tree_util.tree_map(jnp.zeros_like, net_params)
        adam_opt = optax.adam(learning_rate=1.0)
        adam_st = adam_opt.init(net_params)
        st = (m_buf, adam_st)

        @jax.jit
        def _step(p, state, xi, lr_s):
            mb, ast = state
            lv, g = jax.value_and_grad(lambda q: ebc(q, xi, vb))(p)
            if gclip > 0.0:
                g = _global_clip_tree(g, gclip)
            nmb = jax.tree_util.tree_map(lambda m, gg: 0.95 * m + gg, mb, g)
            nest = jax.tree_util.tree_map(lambda gg, m: gg + 0.95 * m, g, nmb)
            aup, nast = adam_opt.update(g, ast, p)

            def _upd(param, gg, ns_g, au):
                if param.ndim == 2 and min(param.shape) >= 4:
                    ortho = _newton_schulz_5(ns_g)
                    scale = 0.2 * math.sqrt(float(max(param.shape)))
                    return param - (lr_s * scale) * ortho
                return param + lr_s * au

            np_new = jax.tree_util.tree_map(_upd, p, g, nest, aup)
            return np_new, (nmb, nast), lv
    else:
        raise ValueError(kind)

    @jax.jit
    def _samp(k):
        k1, kn = jax.random.split(k)
        return ops["samp_int_rq"](k1, bsz), kn

    xi, key = _samp(key)
    best_err = float("inf")
    base_lr = float(params["lr"])
    min_lr = float(params.get("min_lr", 1e-5))
    sched_kind = str(params.get("lr_schedule", "cosine"))
    for step in range(total_steps):
        lr_now = _lr_at_step(base_lr, step, 5000, 0.5, sched_kind, total_steps, min_lr)
        net_params, st, lv = _step(net_params, st, xi, jnp.asarray(lr_now, dtype=jnp.float64))
        if (step + 1) % write_step == 0:
            best_err = _save_log_hard(net_params, vd, vb, float(lv), step + 1, best_err, log_path, best_path, eval_err, eval_bc)
        if (step + 1) % 10 == 0:
            xi, key = _samp(key)
        if (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% LR={lr_now:.2e}")

    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_hard_lbfgs(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """L-BFGS-B SciML quasi-Newton baseline on RQMC hard-BC points."""
    kind = "lbfgs"
    maxiter, write_step = int(params["trainStep"]), int(params["writeStep"])
    ebc = ops["energy_bc_loss"]
    eval_err, eval_bc = _make_hard_helpers(ops)

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    k_vi, k_vb, k_f = jax.random.split(rng_key, 3)
    vd = ops["samp_int_iid"](k_vi, min(int(params["numQuad"]), 8192))
    vb = ops["samp_bd_iid"](k_vb, 2048)
    fix_xi = ops["samp_int_rq"](k_f, min(8192, max(1024, int(params["numQuad"]))))
    theta0, unravel = ravel_pytree(net_params)

    @jax.jit
    def _vg(th):
        return jax.value_and_grad(lambda t: ebc(unravel(t), fix_xi, vb))(th)

    st = {"it": 0, "be": float("inf"), "ll": float("nan")}
    w_every = max(1, write_step)

    def _cb(xk_vec, f_val, nit):
        st["it"] = int(nit)
        st["ll"] = float(f_val)
        st["be"] = _save_log_hard(unravel(xk_vec), vd, vb, float(f_val), int(nit), st["be"], log_path, best_path, eval_err, eval_bc)

    res = pure_jax_lbfgs(
        _vg, theta0,
        maxiter=maxiter, maxcor=50, ftol=1e-13, gtol=1e-10,
        callback=_cb, callback_every=w_every,
    )
    print(f"[lbfgs] nit={res['nit']} status={res['status']}")
    fp = unravel(res["x"])
    _save_log_hard(fp, vd, vb, float(res["fun"]) if math.isfinite(res["fun"]) else st["ll"], max(1, int(res["nit"])), st["be"], log_path, best_path, eval_err, eval_bc)
    save_params(fp, last_path)
    return load_params(best_path) if os.path.exists(best_path) else fp


def train_hard_spring_v3(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """Woodbury Subspace SPRING-QMC v3 with pure-interior Gauss-Newton metric O and probe-guarded tail."""
    kind = "spring_qmc_v3"
    width, area = int(params["width"]), float(ops["area"])
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    regimes = _build_spring_regimes(ops, specs, width, full_network=False)
    M = len(regimes)
    pt_ul, ebc = ops["point_u_and_laplacian"], ops["energy_bc_loss"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    def _mk_kernel(active_indices):
        ap = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, mf, x_i, g_xi, damp, aceil, mu_t, probe_active):
            av = tuple(_get_at(p, pt) for pt in ap)
            pv = tuple(_get_at(mf, pt) for pt in ap)
            th0, unravel = ravel_pytree(av)
            pp, _ = ravel_pytree(pv)
            p_sub, ni = int(th0.shape[0]), int(x_i.shape[0])

            def _put(th):
                cur = p
                for pt, v in zip(ap, unravel(th)):
                    cur = _set_at(cur, pt, v)
                return cur

            def _loss(th):
                return ebc(_put(th), x_i, None)

            def _gloss(th):
                return ebc(_put(th), g_xi, None)

            lv, g = jax.value_and_grad(_loss)(th0)
            if ni > 512 and (ni % 256) == 0:
                x_chunks = x_i.reshape((ni // 256, 256, -1))
                Jl = jax.lax.map(
                    lambda xc: jax.jacrev(lambda t: jax.vmap(pt_ul, in_axes=(None, 0))(_put(t), xc)[1])(th0),
                    x_chunks,
                ).reshape((ni, p_sub))
            else:
                Jl = jax.jacrev(lambda t: jax.vmap(pt_ul, in_axes=(None, 0))(_put(t), x_i)[1])(th0)

            O = math.sqrt(area / float(ni)) * Jl
            reg = damp * jnp.maximum(jnp.sum(jnp.square(O)) / float(p_sub), 1e-6) + 1e-8
            rhs = -g + reg * mu_t * pp
            if p_sub <= ni:
                raw_phi = jnp.linalg.solve((O.T @ O) + reg * jnp.eye(p_sub, dtype=jnp.float64), rhs)
            else:
                K = (O @ O.T) + reg * jnp.eye(ni, dtype=jnp.float64)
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
                gl_raw = jax.lax.map(lambda a: _gloss(th0 + a * sdir), ca)
                gl = jnp.where(jnp.isfinite(gl_raw), gl_raw, jnp.inf)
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
    vp_solver = _make_hard_varpro_solver(ops, ridge=1e-8)

    @jax.jit
    def _det_loss(p, xi, xb):
        return ebc(p, xi, xb)

    en_i = 512 if width >= 32 else 1024

    @jax.jit
    def _esamp(k):
        k1, kn = jax.random.split(k)
        return ops["samp_int_rq"](k1, en_i), kn

    @jax.jit
    def _vpsamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, 2048), ops["samp_bd_iid"](k2, 512), kn

    @jax.jit
    def _ema(ep, cp):
        return jax.tree_util.tree_map(lambda e, x: 0.90 * e + 0.10 * x, ep, cp)

    eval_err, eval_bc = _make_hard_helpers(ops)
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    ema_path = os.path.join(outdir, f"ema_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    k_vi, k_vb, k_pr, tkey, vpk, k_gd = jax.random.split(rng_key, 6)
    vd = ops["samp_int_iid"](k_vi, min(int(params["numQuad"]), 8192))
    vb = ops["samp_bd_iid"](k_vb, 2048)
    pxi = ops["samp_int_rq"](k_pr, 1024)
    gxi = ops["samp_int_rq"](k_gd, 2048)
    pxb = ops["samp_bd_iid"](jax.random.PRNGKey(99), 256)

    svp_e = _make_safe_varpro(vp_solver, _det_loss, _vpsamp, pxi, pxb, require_basin=False, blend_alpha=1.0)
    svp_t = _make_safe_varpro(vp_solver, _det_loss, _vpsamp, gxi, pxb, require_basin=False, blend_alpha=1.0)
    net_params, vpk, dl_prev, _ = svp_e(net_params, vpk)

    d1, key = _esamp(tkey)
    mf = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_err, damp = float("inf"), 1e-3
    ema_params, ema_gain, r_cnt, last_win, cur_reg, win_idx = None, [0.0] * M, [0] * M, [0] * L, 0, 0
    vp_att, vp_acc = 0, 0
    total_steps, write_step = int(params["trainStep"]), int(params["writeStep"])
    tail_start, taper_start, ema_start = int(0.60 * total_steps), int(0.85 * total_steps), int(0.80 * total_steps)

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        aceil = 0.03 + 0.5 * 0.97 * (1.0 + math.cos(math.pi * prog))
        is_tail = step >= tail_start
        mu_cur = 0.80 * (1.0 - 0.5 * (step - taper_start) / float(max(1, total_steps - 1 - taper_start))) if step >= taper_start else 0.80
        net_params, mf, la, aa = kernels[cur_reg](net_params, mf, d1, gxi, jnp.asarray(damp), jnp.asarray(aceil), jnp.asarray(mu_cur), jnp.asarray(is_tail, dtype=jnp.bool_))
        al = float(aa)
        if al >= 0.45 * aceil:
            damp = max(1e-5, damp * 0.85)
        elif al <= 0.01:
            damp = min(10.0, damp * (1.5 if is_tail else 2.5))
        if ((step + 1) % 5 == 0) or (step + 1 == total_steps):
            vp_att += 1
            net_params, vpk, _, ok = (svp_t if is_tail else svp_e)(net_params, vpk)
            vp_acc += int(ok)
        if (step + 1) % 10 == 0:
            win_idx += 1
            r_cnt[cur_reg] += 1
            for uid in regimes[cur_reg][1]:
                last_win[uid] = win_idx
            dl_now = float(_det_loss(net_params, pxi, None))
            gain = max(-0.5, min(1.0, (dl_prev - dl_now) / max(1e-4, abs(dl_prev) + 0.1)))
            ema_gain[cur_reg] = 0.65 * ema_gain[cur_reg] + 0.35 * gain
            dl_prev = dl_now
            cur_reg = win_idx if win_idx < M else select_ucb_regime(ema_gain, last_win, r_cnt, regimes, win_idx)
        if step >= ema_start:
            ema_params = net_params if ema_params is None else _ema(ema_params, net_params)
        if (step + 1) % write_step == 0:
            best_err = _save_log_hard(net_params, vd, vb, float(la), step + 1, best_err, log_path, best_path, eval_err, eval_bc)
        if (step + 1) % 3 == 0:
            d1, key = _esamp(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% regime={regimes[cur_reg][0]} damp={damp:.2e} alpha={al:.3f} VP={vp_acc}/{vp_att}")

    net_params, vpk, _, _ = svp_t(net_params, vpk)
    if ema_params is not None:
        ema_params, vpk, _, _ = svp_t(ema_params, vpk)
        save_params(ema_params, ema_path)
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_ann_stiff_v3_guarded(ops: dict, net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    """Continuous deterministic-probe guarded 3-block SPRING-QMC v3 for stiff multiply-connected Annulus."""
    kind = "spring_qmc_v3"
    beta1, beta2, width = float(params["beta1"]), float(params["beta2"]), int(params["width"])
    area, perim = ops["area"], ops["perim"]
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    regimes = _build_spring_regimes(ops, specs, width, full_network=False)
    M = len(regimes)
    pt_ul, fs, pt_dn, nrm_fn, ebc = ops["point_u_and_laplacian"], ops["forward_scalar"], ops["point_normal_deriv"], ops["normal_fn"], ops["energy_bc_loss"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)

    def _mk_k(active_indices):
        ap = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, mf, x_i, x_b, g_xi, g_xb, damp, aceil, mu_t):
            av = tuple(_get_at(p, pt) for pt in ap)
            pv = tuple(_get_at(mf, pt) for pt in ap)
            th0, unravel = ravel_pytree(av)
            pp, _ = ravel_pytree(pv)
            p_sub, ni, nb = int(th0.shape[0]), int(x_i.shape[0]), int(x_b.shape[0])
            n_tot = ni + 2 * nb
            nb_vec = nrm_fn(x_b)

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
            Ju = jax.jacrev(lambda t: jax.vmap(fs, in_axes=(None, 0))(_put(t), x_b))(th0)
            Jd = jax.jacrev(lambda t: jax.vmap(pt_dn, in_axes=(None, 0, 0))(_put(t), x_b, nb_vec))(th0)
            O = jnp.concatenate([
                math.sqrt(area / float(ni)) * Jl,
                math.sqrt(2.0 * beta1 * perim / float(nb)) * Ju,
                math.sqrt(2.0 * beta2 * perim / float(nb)) * Jd,
            ], axis=0)
            reg = damp * jnp.maximum(jnp.sum(jnp.square(O)) / float(p_sub), 1e-6) + 1e-8
            rhs = -g + reg * mu_t * pp
            if p_sub <= n_tot:
                raw_phi = jnp.linalg.solve((O.T @ O) + reg * jnp.eye(p_sub, dtype=jnp.float64), rhs)
            else:
                K = (O @ O.T) + reg * jnp.eye(n_tot, dtype=jnp.float64)
                raw_phi = (rhs - (O.T @ jnp.linalg.solve(K, O @ rhs))) / reg
            raw_phi = jnp.where(jnp.isfinite(raw_phi), raw_phi, 0.0)
            sdir = raw_phi * jnp.minimum(1.0, 5.0 / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(raw_phi)) + 1e-24), 1e-12))

            # Continuous deterministic-probe line-search on EVERY step eliminates noisy MC blowups
            alphas = aceil * base_alphas
            cg = _gloss(th0)
            gl_raw = jax.lax.map(lambda a: _gloss(th0 + a * sdir), alphas)
            gl = jnp.where(jnp.isfinite(gl_raw), gl_raw, jnp.inf)
            gi = jnp.argmin(gl)
            gok = gl[gi] < cg
            best_a = jnp.where(gok, alphas[gi], 0.0)
            final_l = jnp.where(gok, _loss(th0 + best_a * sdir), lv)

            nmf = jax.tree_util.tree_map(lambda x: mu_t * x, mf)
            for pt, v in zip(ap, unravel(jnp.where(best_a > 0.0, sdir, 0.25 * mu_t * pp))):
                nmf = _set_at(nmf, pt, v)
            return _put(th0 + best_a * sdir), nmf, final_l, best_a

        return _k

    kernels = [_mk_k(ri) for _, ri in regimes]
    vp_solver = _make_clamped_varpro_solver(ops, beta1, beta2, ridge=1e-8)

    @jax.jit
    def _det_loss(p, xi, xb):
        return ebc(p, xi, xb)

    en_i, en_b = 512, 256  # N_tot = 1024 exact power-of-2

    @jax.jit
    def _esamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, en_i), ops["samp_bd_rq"](k2, en_b), kn

    @jax.jit
    def _vsamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, 4096), ops["samp_bd_rq"](k2, 1024), kn

    @jax.jit
    def _ema(ep, cp):
        return jax.tree_util.tree_map(lambda e, x: 0.90 * e + 0.10 * x, ep, cp)

    _, eval_err, eval_bc_u, _ = _make_clamped_helpers(ops, params)
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    ema_path = os.path.join(outdir, f"ema_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    total_steps, write_step = int(params["trainStep"]), int(params["writeStep"])
    vk1, vk2, gk, tk, vpk = jax.random.split(rng_key, 5)
    vd = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192))
    vb = ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    gk1, gk2 = jax.random.split(gk, 2)
    guard_xi, guard_xb = ops["samp_int_rq"](gk1, 2048), ops["samp_bd_rq"](gk2, 1024)

    svp = _make_safe_varpro(vp_solver, _det_loss, _vsamp, guard_xi, guard_xb, require_basin=False, blend_alpha=1.0)
    vp_att, vp_acc = 1, 0
    net_params, vpk, dl_prev, ok = svp(net_params, vpk)
    vp_acc += int(ok)

    d1, d2, key = _esamp(tk)
    mf = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_err, damp, ema_params = float("inf"), 1e-3, None
    ema_gain, r_cnt, last_win, cur_reg, win_idx = [0.0] * M, [0] * M, [0] * L, 0, 0
    taper_start, ema_start = int(0.85 * total_steps), int(0.80 * total_steps)

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        aceil = 0.03 + 0.5 * 0.97 * (1.0 + math.cos(math.pi * prog))
        mu_cur = 0.80 * (1.0 - 0.5 * (step - taper_start) / float(max(1, total_steps - 1 - taper_start))) if step >= taper_start else 0.80
        net_params, mf, la, aa = kernels[cur_reg](net_params, mf, d1, d2, guard_xi, guard_xb, jnp.asarray(damp), jnp.asarray(aceil), jnp.asarray(mu_cur))
        al = float(aa)
        if al >= 0.45 * aceil:
            damp = max(1e-5, damp * 0.85)
        elif al <= 0.01:
            damp = min(10.0, damp * 1.5)
        if ((step + 1) % 5 == 0) or (step + 1 == total_steps):
            vp_att += 1
            net_params, vpk, _, ok = svp(net_params, vpk)
            vp_acc += int(ok)
        if (step + 1) % 10 == 0:
            win_idx += 1
            r_cnt[cur_reg] += 1
            for uid in regimes[cur_reg][1]:
                last_win[uid] = win_idx
            dl_now = float(_det_loss(net_params, guard_xi, guard_xb))
            gain = max(-0.5, min(1.0, (dl_prev - dl_now) / max(1e-4, abs(dl_prev) + 0.5)))
            ema_gain[cur_reg] = 0.65 * ema_gain[cur_reg] + 0.35 * gain
            dl_prev = dl_now
            cur_reg = win_idx if win_idx < M else select_ucb_regime(ema_gain, last_win, r_cnt, regimes, win_idx)
        if step >= ema_start:
            ema_params = net_params if ema_params is None else _ema(ema_params, net_params)
        if (step + 1) % write_step == 0:
            err = eval_err(net_params, vd)
            bu = eval_bc_u(net_params, vb)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {float(la)} {err} {bu}\n")
            if (step + 1) % 250 == 0:
                print(f"[ann_stiff] Step {step + 1}: Loss={float(la):.4f}, Error={err:.6f}, BdryU={bu:.3e}")
            if err < best_err:
                save_params(net_params, best_path)
                best_err = err
        if (step + 1) % 3 == 0:
            d1, d2, key = _esamp(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% regime={regimes[cur_reg][0]} damp={damp:.2e} alpha={al:.3f} VP={vp_acc}/{vp_att}")

    net_params, vpk, _, _ = svp(net_params, vpk)
    if ema_params is not None:
        ema_params, vpk, _, _ = svp(ema_params, vpk)
        save_params(ema_params, ema_path)
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def run_one(args):
    if args.verify_only:
        print("MATH_VERIFY_OK", json.dumps(verify_hard_bc_math()))
        return

    os.makedirs(args.output_dir, exist_ok=True)
    kind, arch, seed = args.script, args.arch, int(args.seed)
    n_hidden = int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks)
    is_ann_stiff = (args.problem == "annulus_stiff")

    params = {
        "problem": args.problem, "arch": arch, "radius": 1.0, "d": 2, "dd": 1,
        "bodyBatch": int(args.body_batch), "bdryBatch": int(args.bdry_batch),
        "optimizer": "adam", "lr": float(args.lr), "preLr": float(args.pre_lr),
        "width": int(args.width), "nBlocks": int(args.n_blocks), "nHidden": n_hidden, "depth": n_hidden,
        "activation": args.activation, "numQuad": int(args.num_quad),
        "beta1": float(args.beta1), "beta2": float(args.beta2),
        "penalty": float(args.beta1) if is_ann_stiff else 0.0,
        "hard_bc": not is_ann_stiff,
        "writeStep": int(args.write_step), "sampleStep": int(args.sample_step),
        "lr_schedule": "cosine", "min_lr": float(args.min_lr), "decay": 0.0,
        "preStep": int(args.prestep), "trainStep": int(args.train_step), "grad_clip": float(args.grad_clip),
    }

    key = jax.random.PRNGKey(seed)
    k_init, k_pre, k_tr, k_ti, k_tb = jax.random.split(key, 5)
    vmon = GpuMemoryMonitor(interval=0.5).start()

    if is_ann_stiff:
        ops = make_pde5_ops("annulus_clamped", arch, get_act_ext(args.activation), float(args.beta1), float(args.beta2))
        net_params = ops["init_fn"](k_init, params)
        t0 = time.time()
        net_params = clamped_pretrain(ops, net_params, k_pre, params, os.path.join(args.output_dir, f"preTrainLossData_{kind}.txt"))
        pre_sec = time.time() - t0
        tvmon = GpuMemoryMonitor(interval=0.5).start()
        t1 = time.time()
        if kind == "spring_qmc_v3":
            best_p = train_ann_stiff_v3_guarded(ops, net_params, k_tr, params, args.output_dir)
        elif kind in ("ad", "muon"):
            best_p = train_cl_first_order(ops, net_params, k_tr, params, args.output_dir, kind=kind)
        else:
            raise ValueError(f"annulus_stiff supports spring_qmc_v3/ad/muon, got {kind}")
        train_sec = time.time() - t1
        train_vram = tvmon.stop()
        _, eval_err, eval_bc_u, eval_bc_dn = _make_clamped_helpers(ops, params)
        test_pts = ops["samp_int_iid"](k_ti, int(args.num_quad))
        test_bd = ops["samp_bd_iid"](k_tb, min(int(args.num_quad), 4096))
        err, bu, bdn = float(eval_err(best_p, test_pts)), float(eval_bc_u(best_p, test_bd)), float(eval_bc_dn(best_p, test_bd))
        lp = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
        last_p = load_params(lp) if os.path.exists(lp) else best_p
        err_last, bu_last, bdn_last = float(eval_err(last_p, test_pts)), float(eval_bc_u(last_p, test_bd)), float(eval_bc_dn(last_p, test_bd))
        vp = _make_clamped_varpro_solver(ops, float(args.beta1), float(args.beta2), ridge=1e-8)
        vpxi = ops["samp_int_rq"](jax.random.PRNGKey(seed + 777), 4096)
        vpxb = ops["samp_bd_rq"](jax.random.PRNGKey(seed + 888), 1024)
    else:
        ops = make_hard_bc_ops(args.problem, arch, get_act_ext(args.activation))
        net_params = ops["init_fn"](k_init, params)
        t0 = time.time()
        net_params = hard_pretrain(ops, net_params, k_pre, params, os.path.join(args.output_dir, f"preTrainLossData_{kind}.txt"))
        pre_sec = time.time() - t0
        save_params(net_params, os.path.join(args.output_dir, f"pretrained_{kind}.pkl"))
        tvmon = GpuMemoryMonitor(interval=0.5).start()
        t1 = time.time()
        if kind == "spring_qmc_v3":
            best_p = train_hard_spring_v3(ops, net_params, k_tr, params, args.output_dir)
        elif kind in ("ad", "muon"):
            best_p = train_hard_first_order(ops, net_params, k_tr, params, args.output_dir, kind)
        elif kind == "lbfgs":
            best_p = train_hard_lbfgs(ops, net_params, k_tr, params, args.output_dir)
        else:
            raise ValueError(kind)
        train_sec = time.time() - t1
        train_vram = float(tvmon.stop())
        eval_err, eval_bc = _make_hard_helpers(ops)
        test_pts = ops["samp_int_iid"](k_ti, int(args.num_quad))
        test_bd = ops["samp_bd_iid"](k_tb, min(int(args.num_quad), 4096))
        err = float(eval_err(best_p, test_pts))
        bu, bdn = (float(v) for v in eval_bc(best_p, test_bd))
        lp = os.path.join(args.output_dir, f"last_model_{kind}.pkl")
        last_p = load_params(lp) if os.path.exists(lp) else best_p
        err_last = float(eval_err(last_p, test_pts))
        bu_last, bdn_last = (float(v) for v in eval_bc(last_p, test_bd))
        vp = _make_hard_varpro_solver(ops)
        vpxi = ops["samp_int_rq"](jax.random.PRNGKey(seed + 777), min(int(args.num_quad), 4096))
        vpxb = ops["samp_bd_iid"](jax.random.PRNGKey(seed + 888), 512)

    ep = os.path.join(args.output_dir, f"ema_model_{kind}.pkl")
    ema_err = float(eval_err(load_params(ep), test_pts)) if os.path.exists(ep) else None
    vp_b, Hb = vp(best_p, vpxi, vpxb)
    vp_l, _ = vp(last_p, vpxi, vpxb)
    hb_j = jnp.asarray(Hb, dtype=jnp.float64)
    cond_h = jnp_cond(hb_j) if bool(jnp.all(jnp.isfinite(hb_j))) else float("inf")

    bve, fl = summarize_loss_file(os.path.join(args.output_dir, f"lossData_{kind}.txt"))
    peak_vram = float(vmon.stop())
    peak_ram = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    tag = args.tag or f"{args.problem}_{kind}_s{seed}"

    metrics = {
        "pde": args.problem, "arch": arch, "tag": tag, "kind": kind, "seed": seed,
        "width": int(args.width), "n_blocks": int(args.n_blocks), "n_hidden": n_hidden,
        "penalty": float(params["penalty"]), "beta1": float(args.beta1) if is_ann_stiff else 0.0,
        "beta2": float(args.beta2) if is_ann_stiff else 0.0, "hard_bc": not is_ann_stiff,
        "lr": float(args.lr), "train_steps": int(args.train_step),
        "pretrain_sec": float(pre_sec), "train_sec": float(train_sec),
        "ms_per_step": 1000.0 * float(train_sec) / max(1, int(args.train_step)),
        "test_error": float(err), "ln_test_error": math.log(max(float(err), 1e-15)),
        "best_val_error": float(bve) if bve is not None else None,
        "test_bdry_loss": float(bu), "test_bdry_dn_loss": float(bdn),
        "test_error_last": float(err_last), "test_bdry_loss_last": float(bu_last), "test_bdry_dn_loss_last": float(bdn_last),
        "ema_test_error": ema_err, "final_loss": float(fl) if fl is not None else None,
        "lls_test_error_best": float(eval_err(vp_b, test_pts)), "lls_test_error_last": float(eval_err(vp_l, test_pts)), "lls_cond_best": cond_h,
        "peak_vram_mib": peak_vram, "train_peak_vram_mib": float(train_vram), "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
    print(f"[{tag}] TestErr={err:.6e} | Last={err_last:.6e} | Time={train_sec:.2f}s | VRAM={peak_vram:.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--problem", choices=["disk_navier_hard", "clamped_disk_hard", "clamped_square_hard", "annulus_stiff"], default="disk_navier_hard")
    p.add_argument("--arch", choices=["plain_mlp", "resnet"], default="plain_mlp")
    p.add_argument("--script", choices=["spring_qmc_v3", "ad", "muon", "lbfgs"], default="spring_qmc_v3")
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", default=".")
    p.add_argument("--activation", default="tanh")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--pre-lr", type=float, default=0.01)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--beta1", type=float, default=500000.0)
    p.add_argument("--beta2", type=float, default=50000.0)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=2000)
    p.add_argument("--write-step", type=int, default=50)
    p.add_argument("--sample-step", type=int, default=10)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--n-hidden", type=int, default=None)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    run_one(p.parse_args())


if __name__ == "__main__":
    main()
