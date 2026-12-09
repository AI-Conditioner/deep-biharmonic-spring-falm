"""Second PDE Benchmark: Non-Radial Multi-Frequency Navier Biharmonic Plate on [0,1]^2.

Solves:
    Delta^2 u(x,y) = f(x,y)   in Omega = (0,1)^2
    u = 0, Delta u = 0        on partial Omega  (Navier hinged plate boundary)

Analytical multi-mode non-radial ground truth (anisotropic 5x frequency stiffness ratio):
    u*(x,y) = 0.05 * [sin(pi*x)sin(pi*y) + 0.35*sin(2*pi*x)sin(pi*y) - 0.25*sin(pi*x)sin(2*pi*y)]
    f(x,y)  = 0.05 * [(2*pi^2)^2 sin(pi*x)sin(pi*y) + 0.35*(5*pi^2)^2 sin(2*pi*x)sin(pi*y) - 0.25*(5*pi^2)^2 sin(pi*x)sin(2*pi*y)]

Evaluates all methods on 40,000 IID interior + 10,000 IID boundary points:
    ad, adp_snr_lap, muon, lbfgs, adp_spring_qmc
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

from jax_functional import jnp_cond, jnp_flat_unit_grad, jnp_grad_window_stats, pure_jax_lbfgs, select_ucb_regime

from pde_core import _init_linear, get_activation, init_ritz_params, load_params, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _build_base_optimizer, _get_at, _lr_at_step, _save_and_log, _set_at
from adaptive_trainers import _clip_grad_tuple, _make_per_unit_adam_no_clip
from spring_suite import _build_gated_regimes, _build_spring_regimes, _make_safe_varpro, init_mlp_params
from sota_suite import _global_clip_tree, _newton_schulz_5


# ---------------------------------------------------------------------------
# Square [0,1]^2 Geometry, Multi-Mode RHS/Exact, IID & RQMC Samplers
# ---------------------------------------------------------------------------

_R2_G1 = 0.7548776662466927
_R2_G2 = 0.5698402909980532
_AREA = 1.0
_PERIM = 4.0
_AMP = 0.05
_J_MIN = -0.5 * (_AMP ** 2) * 0.25 * ((2.0 * math.pi ** 2) ** 2 + (0.35 ** 2 + 0.25 ** 2) * ((5.0 * math.pi ** 2) ** 2))


def sq_exact(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    val = (
        jnp.sin(math.pi * x) * jnp.sin(math.pi * y)
        + 0.35 * jnp.sin(2.0 * math.pi * x) * jnp.sin(math.pi * y)
        - 0.25 * jnp.sin(math.pi * x) * jnp.sin(2.0 * math.pi * y)
    )
    return (_AMP * val)[:, None]


def sq_rhs(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    c11 = (2.0 * (math.pi ** 2)) ** 2
    c21 = (5.0 * (math.pi ** 2)) ** 2
    val = (
        c11 * jnp.sin(math.pi * x) * jnp.sin(math.pi * y)
        + 0.35 * c21 * jnp.sin(2.0 * math.pi * x) * jnp.sin(math.pi * y)
        - 0.25 * c21 * jnp.sin(math.pi * x) * jnp.sin(2.0 * math.pi * y)
    )
    return _AMP * val


def sq_rough(pts: jnp.ndarray) -> jnp.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    return (0.25 * x * (1.0 - x) * y * (1.0 - y))[:, None]


def sample_square_iid(key, n: int) -> jnp.ndarray:
    return jax.random.uniform(key, (n, 2), dtype=jnp.float64)


def sample_square_bdry_iid(key, n: int) -> jnp.ndarray:
    n_side = n // 4
    rem = n - 4 * n_side
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    t0 = jax.random.uniform(k1, (n_side + rem,), dtype=jnp.float64)
    t1 = jax.random.uniform(k2, (n_side,), dtype=jnp.float64)
    t2 = jax.random.uniform(k3, (n_side,), dtype=jnp.float64)
    t3 = jax.random.uniform(k4, (n_side,), dtype=jnp.float64)
    s0 = jnp.stack([t0, jnp.zeros_like(t0)], axis=1)
    s1 = jnp.stack([t1, jnp.ones_like(t1)], axis=1)
    s2 = jnp.stack([jnp.zeros_like(t2), t2], axis=1)
    s3 = jnp.stack([jnp.ones_like(t3), t3], axis=1)
    pts = jnp.concatenate([s0, s1, s2, s3], axis=0)
    return jax.random.permutation(k5, pts) if n <= 4096 else pts


def sample_square_rqmc(key, n: int) -> jnp.ndarray:
    shift = jax.random.uniform(key, (2,), dtype=jnp.float64)
    idx = jnp.arange(1, n + 1, dtype=jnp.float64)
    return jnp.stack([jnp.mod(idx * _R2_G1 + shift[0], 1.0), jnp.mod(idx * _R2_G2 + shift[1], 1.0)], axis=1)


def sample_square_bdry_rqmc(key, n: int) -> jnp.ndarray:
    n_side = max(1, n // 4)
    shifts = jax.random.uniform(key, (4,), dtype=jnp.float64)
    base = jnp.arange(n_side, dtype=jnp.float64) / float(n_side)
    t0 = jnp.mod(base + shifts[0], 1.0)
    t1 = jnp.mod(base + shifts[1], 1.0)
    t2 = jnp.mod(base + shifts[2], 1.0)
    t3 = jnp.mod(base + shifts[3], 1.0)
    return jnp.concatenate([
        jnp.stack([t0, jnp.zeros_like(t0)], axis=1),
        jnp.stack([t1, jnp.ones_like(t1)], axis=1),
        jnp.stack([jnp.zeros_like(t2), t2], axis=1),
        jnp.stack([jnp.ones_like(t3), t3], axis=1),
    ], axis=0)


def make_sq_arch_ops(arch: str, act_fn, penalty: float) -> dict:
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
            return [("linearIn", ("linearIn",))] + [(f"h{j}", ("hidden", j)) for j in range(n_hidden)] + [("linearOut", ("linearOut",))]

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
        return (hidden_features(net_params, x_pt) @ net_params["linearOut"]["w"] + net_params["linearOut"]["b"])[0]

    def forward_batch(net_params: dict, data: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, data)[:, None]

    def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray):
        u_fn = lambda pt: forward_scalar(net_params, pt)
        return u_fn(x_pt), jnp.trace(jax.hessian(u_fn)(x_pt))

    def energy_bc_loss(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray) -> jnp.ndarray:
        u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
        f_int = sq_rhs(x_int)
        loss_int = jnp.mean(0.5 * lap * lap - f_int * u_int) * _AREA
        out_bdry = forward_batch(net_params, x_bdry)
        loss_bc = jnp.mean(out_bdry ** 2) * penalty * _PERIM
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


def _make_sq_helpers(ops: dict, params: dict, sampler_mode: str = "iid"):
    body_n = int(params["bodyBatch"])
    bdry_n = int(params["bdryBatch"])
    fb = ops["forward_batch"]

    @jax.jit
    def resample(key):
        k1, k2, kn = jax.random.split(key, 3)
        if sampler_mode == "rqmc":
            return sample_square_rqmc(k1, body_n), sample_square_bdry_rqmc(k2, bdry_n), kn
        return sample_square_iid(k1, body_n), sample_square_bdry_iid(k2, bdry_n), kn

    @jax.jit
    def eval_rel_err(p, d1):
        out, tgt = fb(p, d1), sq_exact(d1)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def eval_bdry_err(p, d2):
        return jnp.mean(fb(p, d2) ** 2) * _PERIM

    return resample, eval_rel_err, eval_bdry_err


def sq_preTrain(ops: dict, net_params: dict, rng_key, params: dict, log_path: str) -> dict:
    pre_step = int(params.get("preStep", 0))
    with open(log_path, "w", encoding="utf-8"):
        pass
    if pre_step <= 0:
        return net_params
    fb = ops["forward_batch"]
    batch_size = int(params["bodyBatch"])
    write_step = int(params["writeStep"])
    opt = optax.adam(learning_rate=float(params.get("preLr", 0.01)))
    opt_state = opt.init(net_params)

    @jax.jit
    def _pre_step(p, st, k):
        k, sk = jax.random.split(k)
        x = sample_square_iid(sk, batch_size)
        loss, grads = jax.value_and_grad(lambda cur: jnp.mean((fb(cur, x) - sq_rough(x)) ** 2))(p)
        upd, new_st = opt.update(grads, st, p)
        return optax.apply_updates(p, upd), new_st, k, loss, x

    @jax.jit
    def _eval(p, x):
        diff = fb(p, x) - sq_exact(x)
        ref = sq_exact(x)
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(ref * ref))

    key = rng_key
    for step in range(pre_step):
        net_params, opt_state, key, lv, x = _pre_step(net_params, opt_state, key)
        if (step + 1) % write_step == 0:
            er, lvf = float(_eval(net_params, x)), float(lv)
            print(f"PreStep {step + 1}: Loss={lvf:.6f}, Error={er:.6f}")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {lvf} {er}\n")
    return net_params


def _make_sq_varpro_solver(ops: dict, penalty: float, ridge: float = 1e-10):
    hf = ops["hidden_features"]

    @jax.jit
    def _solve(net_params, x_int, x_bdry):
        def _pt_phi_lap(pt):
            phi = hf(net_params, pt)
            hess = jax.hessian(lambda q: hf(net_params, q))(pt)
            return phi, jnp.trace(hess, axis1=1, axis2=2)

        phi_int, lap_int = jax.vmap(_pt_phi_lap)(x_int)
        phi_bdry = jax.vmap(lambda q: hf(net_params, q))(x_bdry)
        f_int = sq_rhs(x_int)

        ni, nb, w_dim = x_int.shape[0], x_bdry.shape[0], phi_int.shape[1]
        F = jnp.hstack([phi_int, jnp.ones((ni, 1), dtype=jnp.float64)])
        A = jnp.hstack([lap_int, jnp.zeros((ni, 1), dtype=jnp.float64)])
        B = jnp.hstack([phi_bdry, jnp.ones((nb, 1), dtype=jnp.float64)])

        c_int = _AREA / float(ni)
        c_bc = _PERIM * penalty / float(nb)
        H = c_int * (A.T @ A) + 2.0 * c_bc * (B.T @ B)
        rhs = c_int * (F.T @ f_int)
        reg = jnp.maximum(ridge, ridge * jnp.trace(H) / float(w_dim + 1))
        coef = jnp.linalg.solve(H + reg * jnp.eye(w_dim + 1, dtype=jnp.float64), rhs)
        return {**net_params, "linearOut": {"w": coef[:w_dim, None], "b": coef[w_dim : w_dim + 1]}}, H

    return _solve


# ---------------------------------------------------------------------------
# Trainers on [0,1]^2 Multi-Mode Biharmonic Navier Plate
# ---------------------------------------------------------------------------

def train_sq_ad(ops, net_params, rng_key, params, outdir):
    kind = "ad"
    opt = _build_base_optimizer(params)
    opt_state = opt.init(net_params)
    resample, eval_rel_err, eval_bdry_err = _make_sq_helpers(ops, params, "iid")
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _step_fn(p, st, d1, d2, lr_t):
        loss, grads = jax.value_and_grad(lambda cur: energy_bc_loss(cur, d1, d2))(p)
        upd, new_st = opt.update(grads, st, p)
        upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
        return optax.apply_updates(p, upd), new_st, loss

    return _sq_first_order_driver(ops, net_params, opt_state, lambda p, st, d1, d2, lr, _: _step_fn(p, st, d1, d2, lr), resample, eval_rel_err, eval_bdry_err, rng_key, params, outdir, kind)


def train_sq_muon(ops, net_params, rng_key, params, outdir):
    kind = "muon"
    grad_clip = float(params.get("grad_clip", 1.0))
    mu_m, b1, b2, eps = 0.95, 0.90, 0.999, 1e-8
    leaves, treedef = jax.tree_util.tree_flatten(net_params)
    is_m = [arr.ndim == 2 and min(arr.shape) >= 4 for arr in leaves]
    opt_state = tuple({"B": jnp.zeros_like(arr)} if m else {"m": jnp.zeros_like(arr), "v": jnp.zeros_like(arr)} for arr, m in zip(leaves, is_m))
    resample, eval_rel_err, eval_bdry_err = _make_sq_helpers(ops, params, "iid")
    energy_bc_loss = ops["energy_bc_loss"]

    @jax.jit
    def _step_fn(p, st_t, d1, d2, lr_t, step_ob):
        loss, g_tree = jax.value_and_grad(lambda cur: energy_bc_loss(cur, d1, d2))(p)
        g_tree = _global_clip_tree(g_tree, grad_clip)
        p_l, g_l = jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(g_tree)
        bc1, bc2 = 1.0 - (b1 ** step_ob), 1.0 - (b2 ** step_ob)
        np_l, nst = [], []
        for w, g, s, um in zip(p_l, g_l, st_t, is_m):
            if um:
                B = mu_m * s["B"] + g
                orth = _newton_schulz_5(g + mu_m * B)
                np_l.append(w - (lr_t * 0.2 * math.sqrt(float(max(w.shape)))) * orth)
                nst.append({"B": B})
            else:
                m = b1 * s["m"] + (1.0 - b1) * g
                v = b2 * s["v"] + (1.0 - b2) * jnp.square(g)
                np_l.append(w - lr_t * (m / bc1) / (jnp.sqrt(v / bc2) + eps))
                nst.append({"m": m, "v": v})
        return jax.tree_util.tree_unflatten(treedef, np_l), tuple(nst), loss

    return _sq_first_order_driver(ops, net_params, opt_state, _step_fn, resample, eval_rel_err, eval_bdry_err, rng_key, params, outdir, kind)


def _sq_first_order_driver(ops, net_params, opt_state, step_fn, resample, eval_rel_err, eval_bdry_err, rng_key, params, outdir, kind):
    lr, step_size, gamma = float(params["lr"]), int(params["step_size"]), float(params["gamma"])
    lr_sched, min_lr = str(params.get("lr_schedule", "cosine")).lower(), float(params.get("min_lr", 1e-5))
    total_steps, write_step, sample_step = int(params["trainStep"]), int(params["writeStep"]), int(params["sampleStep"])
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path, last_path = os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    vk1, vk2, tk = jax.random.split(rng_key, 3)
    val_data = sample_square_iid(vk1, min(int(params.get("numQuad", 40000)), 8192))
    val_bdry = sample_square_bdry_iid(vk2, min(int(params.get("bdryBatch", 1024)) * 2, 4096))
    d1, d2, key = resample(tk)
    best_err = float("inf")
    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, step_size, gamma, lr_sched, total_steps, min_lr), dtype=jnp.float64)
        net_params, opt_state, loss_arr = step_fn(net_params, opt_state, d1, d2, lr_t, jnp.asarray(step + 1, dtype=jnp.int64))
        if (step + 1) % write_step == 0:
            best_err = _save_and_log(net_params, val_data, val_bdry, float(loss_arr), step + 1, best_err, log_path, best_path, kind, eval_rel_err, eval_bdry_err)
        if (step + 1) % sample_step == 0:
            d1, d2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished...")
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_sq_snr_lap(ops, net_params, rng_key, params, outdir):
    kind = "adp_snr_lap"
    grad_clip = float(params.get("grad_clip", 1.0))
    specs = ops["layer_specs"](net_params)
    L, paths, unit_names = len(specs), [pth for _, pth in specs], [nm for nm, _ in specs]
    regimes = _build_gated_regimes(specs)
    M = len(regimes)

    unit_opt = _make_per_unit_adam_no_clip(params)
    unit_states = tuple(unit_opt.init(_get_at(net_params, pth)) for pth in paths)
    energy_bc_loss, layer_stack = ops["energy_bc_loss"], ops["layer_stack"]

    def _mk_kernel(active_indices):
        active_paths = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, states, d1, d2, lr_t):
            av = tuple(_get_at(p, pt) for pt in active_paths)

            def _pl(vals):
                cp = p
                for pt, v in zip(active_paths, vals):
                    cp = _set_at(cp, pt, v)
                return energy_bc_loss(cp, d1, d2)

            lv, gv = jax.value_and_grad(_pl)(av)
            gc = _clip_grad_tuple(gv, grad_clip)
            ns = list(states)
            for pos, pt in enumerate(active_paths):
                uid = active_indices[pos]
                upd, st = unit_opt.update(gc[pos], ns[uid], av[pos])
                upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
                ns[uid] = st
                p = _set_at(p, pt, optax.apply_updates(av[pos], upd))
            return p, tuple(ns), lv, gv

        return _k

    kernels = [_mk_kernel(r_idx) for _, r_idx in regimes]

    @jax.jit
    def _probe(p, xi, xb):
        lap_all = jax.vmap(lambda pt: jnp.trace(jax.hessian(lambda q: layer_stack(p, q))(pt), axis1=2, axis2=3))(xi)
        return jnp.sqrt(jnp.mean(jnp.square(lap_all), axis=(0, 2)) + 1e-24), energy_bc_loss(p, xi, xb)

    resample, eval_rel_err, eval_bdry_err = _make_sq_helpers(ops, params, "iid")
    lr, step_size, gamma = float(params["lr"]), int(params["step_size"]), float(params["gamma"])
    lr_sched, min_lr = str(params.get("lr_schedule", "cosine")).lower(), float(params.get("min_lr", 1e-5))
    total_steps, write_step, sample_step, window_steps = int(params["trainStep"]), int(params["writeStep"]), int(params["sampleStep"]), 25

    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path, last_path = os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    vk1, vk2, pk, tk = jax.random.split(rng_key, 4)
    val_data = sample_square_iid(vk1, min(int(params.get("numQuad", 40000)), 8192))
    val_bdry = sample_square_bdry_iid(vk2, min(int(params.get("bdryBatch", 1024)) * 2, 4096))
    pk1, pk2 = jax.random.split(pk, 2)
    probe_xi, probe_xb = sample_square_iid(pk1, 512), sample_square_bdry_iid(pk2, 512)
    _, dla = _probe(net_params, probe_xi, probe_xb)
    det_loss_prev = float(dla)

    d1, d2, key = resample(tk)
    best_err, cur_regime, win_idx = float("inf"), 0, 0
    ema_unit_util, ema_regime_gain = [0.0] * L, [0.0] * M
    regime_counts, last_active_win = [0] * M, [0] * L
    win_grads, grad_tail = [], 15

    for step in range(total_steps):
        lr_t = jnp.asarray(_lr_at_step(lr, step, step_size, gamma, lr_sched, total_steps, min_lr), dtype=jnp.float64)
        net_params, unit_states, loss_arr, g_vals = kernels[cur_regime](net_params, unit_states, d1, d2, lr_t)
        active_indices = regimes[cur_regime][1]
        if (step % window_steps) >= max(0, window_steps - grad_tail):
            win_grads.append(tuple(jnp_flat_unit_grad(g) for g in g_vals))

        if (step + 1) % window_steps == 0:
            win_idx += 1
            regime_counts[cur_regime] += 1
            ll_arr, dl_arr = _probe(net_params, probe_xi, probe_xb)
            sh_j = jnp.asarray(ll_arr, dtype=jnp.float64)
            sh_j = sh_j / (jnp.sum(sh_j) + 1e-12)
            lap_share = [float(sh_j[i]) for i in range(L - 1)] + [float(jnp.mean(sh_j))]
            dl_now = float(dl_arr)
            ndrop = max(-0.5, min(1.0, (det_loss_prev - dl_now) / max(1e-4, abs(det_loss_prev - _J_MIN))))
            ema_regime_gain[cur_regime] = 0.65 * ema_regime_gain[cur_regime] + 0.35 * ndrop
            det_loss_prev = dl_now
            for pos, uid in enumerate(active_indices):
                sig, noise, flips = jnp_grad_window_stats([wg[pos] for wg in win_grads])
                snr = sig / (noise + 1e-12)
                ema_unit_util[uid] = 0.6 * ema_unit_util[uid] + 0.4 * (math.log1p(snr) * max(0.05, 1.0 - flips) + 0.15 * lap_share[uid])
                last_active_win[uid] = win_idx
            win_grads.clear()
            if win_idx < M:
                cur_regime = win_idx
            else:
                cur_regime = select_ucb_regime(
                    ema_regime_gain, last_active_win, regime_counts, regimes, win_idx,
                    coef_gain=0.30, coef_stale=0.025, coef_ucb=0.08, ema_util=ema_unit_util, coef_util=1.0,
                )

        if (step + 1) % write_step == 0:
            best_err = _save_and_log(net_params, val_data, val_bdry, float(loss_arr), step + 1, best_err, log_path, best_path, kind, eval_rel_err, eval_bdry_err)
        if (step + 1) % sample_step == 0:
            d1, d2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished... current={regimes[cur_regime][0]}")

    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


def train_sq_lbfgs(ops, net_params, rng_key, params, outdir):
    kind = "lbfgs"
    maxiter, write_step = int(params["trainStep"]), int(params["writeStep"])
    energy_bc_loss = ops["energy_bc_loss"]
    _, eval_rel_err, eval_bdry_err = _make_sq_helpers(ops, params, "iid")
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path, last_path = os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    vk1, vk2, qk1, qk2 = jax.random.split(rng_key, 4)
    val_data = sample_square_iid(vk1, min(int(params.get("numQuad", 40000)), 8192))
    val_bdry = sample_square_bdry_iid(vk2, min(int(params.get("bdryBatch", 1024)) * 2, 4096))
    fix_xi, fix_xb = sample_square_rqmc(qk1, 8192), sample_square_bdry_rqmc(qk2, 2048)
    theta0, unravel = ravel_pytree(net_params)

    @jax.jit
    def _vg(th):
        return jax.value_and_grad(lambda x: energy_bc_loss(unravel(x), fix_xi, fix_xb))(th)

    st = {"it": 0, "best": float("inf"), "last_loss": float("nan")}
    w_every = max(1, write_step)

    def _cb(xk_vec, f_val, nit):
        st["it"] = int(nit)
        st["last_loss"] = float(f_val)
        st["best"] = _save_and_log(unravel(xk_vec), val_data, val_bdry, float(f_val), int(nit), st["best"], log_path, best_path, kind, eval_rel_err, eval_bdry_err)

    res = pure_jax_lbfgs(
        _vg, theta0,
        maxiter=maxiter, maxcor=50, ftol=1e-13, gtol=1e-10,
        callback=_cb, callback_every=w_every,
    )
    fp = unravel(res["x"])
    if int(res["nit"]) % w_every != 0 or int(res["nit"]) == 0:
        st["best"] = _save_and_log(fp, val_data, val_bdry, float(res["fun"]), max(1, int(res["nit"])), st["best"], log_path, best_path, kind, eval_rel_err, eval_bdry_err)
    save_params(fp, last_path)
    return load_params(best_path) if os.path.exists(best_path) else fp


def train_sq_spring_qmc(ops, net_params, rng_key, params, outdir, mu: float = 0.80):
    kind = "adp_spring_qmc"
    penalty, width = float(params["penalty"]), int(params["width"])
    specs = ops["layer_specs"](net_params)
    L, paths, unit_names = len(specs), [pth for _, pth in specs], [nm for nm, _ in specs]
    regimes = _build_spring_regimes(ops, specs, width, full_network=False)
    M = len(regimes)
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)
    point_u_and_lap, forward_scalar, energy_bc_loss = ops["point_u_and_laplacian"], ops["forward_scalar"], ops["energy_bc_loss"]

    def _mk_spring(active_indices):
        active_paths = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, m_full, x_i, x_b, damp, alpha_ceil):
            av = tuple(_get_at(p, pt) for pt in active_paths)
            pv = tuple(_get_at(m_full, pt) for pt in active_paths)
            th_s, unravel = ravel_pytree(av)
            ph_p, _ = ravel_pytree(pv)
            p_sub, ni, nb = int(th_s.shape[0]), int(x_i.shape[0]), int(x_b.shape[0])
            n_tot = ni + nb

            def _put(th):
                cp = p
                for pt, v in zip(active_paths, unravel(th)):
                    cp = _set_at(cp, pt, v)
                return cp

            lv, g = jax.value_and_grad(lambda th: energy_bc_loss(_put(th), x_i, x_b))(th_s)
            J_lap = jax.jacrev(lambda th: jax.vmap(point_u_and_lap, in_axes=(None, 0))(_put(th), x_i)[1])(th_s)
            J_b = jax.jacrev(lambda th: jax.vmap(forward_scalar, in_axes=(None, 0))(_put(th), x_b))(th_s)

            O = jnp.concatenate([math.sqrt(_AREA / float(ni)) * J_lap, math.sqrt(2.0 * _PERIM * penalty / float(nb)) * J_b], axis=0)
            reg = damp * jnp.maximum(jnp.sum(jnp.square(O)) / float(p_sub), 1e-6) + 1e-8
            rhs = -g + reg * mu * ph_p
            if p_sub <= n_tot:
                raw_phi = jnp.linalg.solve((O.T @ O) + reg * jnp.eye(p_sub, dtype=jnp.float64), rhs)
            else:
                K = (O @ O.T) + reg * jnp.eye(n_tot, dtype=jnp.float64)
                raw_phi = (rhs - (O.T @ jnp.linalg.solve(K, O @ rhs))) / reg

            raw_phi = jnp.where(jnp.isfinite(raw_phi), raw_phi, 0.0)
            step_dir = raw_phi * jnp.minimum(1.0, 5.0 / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(raw_phi)) + 1e-24), 1e-12))
            alphas = alpha_ceil * base_alphas
            closs = jax.vmap(lambda a: energy_bc_loss(_put(th_s + a * step_dir), x_i, x_b))(alphas)
            closs = jnp.where(jnp.isfinite(closs), closs, jnp.inf)
            bidx = jnp.argmin(closs)
            acc = closs[bidx] < lv
            balpha = jnp.where(acc, alphas[bidx], 0.0)
            np_ = _put(th_s + balpha * step_dir)
            mf = jax.tree_util.tree_map(lambda x: mu * x, m_full)
            for pt, v in zip(active_paths, unravel(jnp.where(acc, step_dir, 0.25 * mu * ph_p))):
                mf = _set_at(mf, pt, v)
            return np_, mf, jnp.minimum(lv, closs[bidx]), balpha

        return _k

    kernels = [_mk_spring(r_idx) for _, r_idx in regimes]
    vp_solver = _make_sq_varpro_solver(ops, penalty)

    @jax.jit
    def _det_loss(p, xi, xb):
        return energy_bc_loss(p, xi, xb)

    en_i, en_b = (512, 256) if width >= 32 else (1024, 512)

    @jax.jit
    def _esamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return sample_square_rqmc(k1, en_i), sample_square_bdry_rqmc(k2, en_b), kn

    @jax.jit
    def _vsamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return sample_square_iid(k1, 4096), sample_square_bdry_iid(k2, 1024), kn

    @jax.jit
    def _ema(ep, cp):
        return jax.tree_util.tree_map(lambda e, x: 0.92 * e + 0.08 * x, ep, cp)

    _, eval_rel_err, eval_bdry_err = _make_sq_helpers(ops, params, "iid")
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path, last_path, ema_path = os.path.join(outdir, f"best_model_{kind}.pkl"), os.path.join(outdir, f"last_model_{kind}.pkl"), os.path.join(outdir, f"ema_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    total_steps, write_step = int(params["trainStep"]), int(params["writeStep"])
    vk1, vk2, pk, tk, vpk = jax.random.split(rng_key, 5)
    val_data = sample_square_iid(vk1, min(int(params.get("numQuad", 40000)), 8192))
    val_bdry = sample_square_bdry_iid(vk2, min(int(params.get("bdryBatch", 1024)) * 2, 4096))
    pk1, pk2 = jax.random.split(pk, 2)
    probe_xi, probe_xb = sample_square_iid(pk1, 1024), sample_square_bdry_iid(pk2, 512)
    safe_vp = _make_safe_varpro(vp_solver, _det_loss, _vsamp, probe_xi, probe_xb, require_basin=False, blend_alpha=1.0)

    vp_att, vp_acc = 1, 0
    net_params, vpk, dl_prev, ok = safe_vp(net_params, vpk)
    vp_acc += int(ok)
    d1, d2, key = _esamp(tk)
    m_full = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_err, damp, ema_params = float("inf"), 1e-3, None
    ema_gain, r_cnt, last_win = [0.0] * M, [0] * M, [0] * L
    cur_reg, win_idx = 0, 0
    ema_start = int(0.75 * total_steps)

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        aceil = 0.15 + 0.5 * 0.85 * (1.0 + math.cos(math.pi * prog))
        net_params, m_full, la, aa = kernels[cur_reg](net_params, m_full, d1, d2, jnp.asarray(damp, dtype=jnp.float64), jnp.asarray(aceil, dtype=jnp.float64))
        al = float(aa)
        if al >= 0.45 * aceil:
            damp = max(1e-5, damp * 0.85)
        elif al <= 0.03:
            damp = min(10.0, damp * 2.5)
        if ((step + 1) % 5 == 0) or (step + 1 == total_steps):
            vp_att += 1
            net_params, vpk, _, ok = safe_vp(net_params, vpk)
            vp_acc += int(ok)
        if (step + 1) % 10 == 0:
            win_idx += 1
            r_cnt[cur_reg] += 1
            for uid in regimes[cur_reg][1]:
                last_win[uid] = win_idx
            dl_now = float(_det_loss(net_params, probe_xi, probe_xb))
            gain = max(-0.5, min(1.0, (dl_prev - dl_now) / max(1e-4, abs(dl_prev - _J_MIN))))
            ema_gain[cur_reg] = 0.65 * ema_gain[cur_reg] + 0.35 * gain
            dl_prev = dl_now
            if win_idx < M:
                cur_reg = win_idx
            else:
                cur_reg = select_ucb_regime(ema_gain, last_win, r_cnt, regimes, win_idx)
        if step >= ema_start:
            ema_params = net_params if ema_params is None else _ema(ema_params, net_params)
        if (step + 1) % write_step == 0:
            best_err = _save_and_log(net_params, val_data, val_bdry, float(la), step + 1, best_err, log_path, best_path, kind, eval_rel_err, eval_bdry_err)
        if (step + 1) % 3 == 0:
            d1, d2, key = _esamp(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% finished... regime={regimes[cur_reg][0]} damp={damp:.2e} alpha={al:.3f} VP={vp_acc}/{vp_att}")

    if ema_params is not None:
        ema_params, vpk, _, _ = safe_vp(ema_params, vpk)
        save_params(ema_params, ema_path)
    save_params(net_params, last_path)
    return load_params(best_path) if os.path.exists(best_path) else net_params


SQ_TRAINERS = {
    "ad": train_sq_ad,
    "adp_snr_lap": train_sq_snr_lap,
    "muon": train_sq_muon,
    "lbfgs": train_sq_lbfgs,
    "adp_spring_qmc": train_sq_spring_qmc,
}


def run_one(args):
    os.makedirs(args.output_dir, exist_ok=True)
    kind, arch, seed = args.script, args.arch, int(args.seed)
    n_hidden = int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks)
    rng_key = jax.random.PRNGKey(seed)
    init_key, pre_key, train_key, eval_key = jax.random.split(rng_key, 4)
    ek1, ek2 = jax.random.split(eval_key, 2)

    params = {
        "pde": "square_navier_multimode", "arch": arch, "radius": 1.0, "d": 2, "dd": 1,
        "bodyBatch": int(args.body_batch), "bdryBatch": int(args.bdry_batch), "optimizer": "adam",
        "lr": float(args.lr), "preLr": 0.01, "width": int(args.width), "nBlocks": int(args.n_blocks),
        "nHidden": n_hidden, "depth": n_hidden, "activation": args.activation,
        "numQuad": int(args.num_quad), "penalty": float(args.penalty), "writeStep": int(args.write_step),
        "sampleStep": int(args.sample_step), "step_size": 5000, "gamma": 0.5,
        "lr_schedule": args.lr_schedule, "min_lr": float(args.min_lr), "decay": 0.0,
        "preStep": int(args.prestep), "trainStep": int(args.train_step), "grad_clip": float(args.grad_clip),
    }

    ops = make_arch_ops = make_sq_arch_ops(arch, get_activation(params["activation"]), float(params["penalty"]))
    net_params = ops["init_fn"](init_key, params)
    pre_txt = os.path.join(args.output_dir, f"pretrain_lossData_{kind}.txt")
    loss_txt = os.path.join(args.output_dir, f"lossData_{kind}.txt")

    vmon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = sq_preTrain(ops, net_params, pre_key, params, pre_txt)
    pretrain_sec = time.time() - t0

    tvmon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    best_params = SQ_TRAINERS[kind](ops, net_params, train_key, params, args.output_dir)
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
    ev_xi = sample_square_iid(ek1, nq)
    ev_xb = sample_square_bdry_iid(ek2, min(nq, 10000))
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
    cond_best = jnp_cond(hb_j) if bool(jnp.all(jnp.isfinite(hb_j))) else float("inf")

    peak_vram = vmon.stop()
    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    bve, fl = summarize_loss_file(loss_txt)

    tag = args.tag or kind
    metrics = {
        "pde": "square_navier_multimode", "arch": arch, "tag": tag, "kind": kind, "seed": seed,
        "width": int(args.width), "n_blocks": int(args.n_blocks), "n_hidden": n_hidden,
        "penalty": float(args.penalty), "lr": float(args.lr), "train_steps": int(args.train_step),
        "pretrain_sec": pretrain_sec, "train_sec": train_sec, "ms_per_step": 1000.0 * train_sec / max(1, int(args.train_step)),
        "test_error": err, "ln_test_error": math.log(max(err, 1e-15)), "best_val_error": bve,
        "test_bdry_loss": bdry, "test_error_last": err_last, "test_bdry_loss_last": bdry_last,
        "ema_test_error": ema_err, "final_loss": fl, "lls_test_error_best": lls_err_best,
        "lls_test_error_last": lls_err_last, "lls_cond_best": cond_best,
        "peak_vram_mib": peak_vram, "train_peak_vram_mib": train_vram, "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)
    ema_s = f" | EMA={ema_err:.6e}" if ema_err is not None else ""
    print(f"[{tag}] Summary: TestErr={err:.6e} (ln={metrics['ln_test_error']:.4f}) | Last={err_last:.6e}{ema_s} | LLS(best)={lls_err_best:.6e} | BdryLoss={bdry:.4e} | Time={train_sec:.2f}s | PeakVRAM={peak_vram:.1f} MiB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=["plain_mlp", "resnet"], default="plain_mlp")
    p.add_argument("--script", choices=list(SQ_TRAINERS.keys()), required=True)
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--activation", default="tanh")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--lr-schedule", choices=["step", "cosine"], default="cosine")
    p.add_argument("--min-lr", type=float, default=1e-5)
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
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    run_one(p.parse_args())


if __name__ == "__main__":
    main()
