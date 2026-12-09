"""JAX training strategies for 2D Biharmonic Deep Ritz: ad, layerwise, blockwise, layerpartial, blockpartial."""

import math
import os
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax

import generateData
from pde_core import (
    compute_energy_bc_loss,
    exact,
    forward_batch,
    get_activation,
    load_params,
    save_params,
)


def _unit_paths(n_blocks: int, use_blocks: bool):
    """Deep-to-shallow PyTree paths: head -> (l2, l1) or block per block -> input."""
    paths = [("linearOut",)]
    for j in reversed(range(n_blocks)):
        if use_blocks:
            paths.append(("blocks", j))
        else:
            paths.append(("blocks", j, "l2"))
            paths.append(("blocks", j, "l1"))
    paths.append(("linearIn",))
    return paths


def _get_at(tree: dict, path: tuple):
    cur = tree
    for key in path:
        cur = cur[key]
    return cur


def _set_at(tree: dict, path: tuple, val):
    if len(path) == 1:
        k = path[0]
        return {**tree, k: val}
    if len(path) == 2:
        k, idx = path
        new_list = list(tree[k])
        new_list[idx] = val
        return {**tree, k: new_list}
    if len(path) == 3:
        k, idx, sub = path
        new_list = list(tree[k])
        new_list[idx] = {**new_list[idx], sub: val}
        return {**tree, k: new_list}
    raise ValueError(f"Unsupported PyTree path: {path}")


def _build_base_optimizer(params: dict):
    """Build unit-step optimizer direction (lr=1.0), scaled externally by outer StepLR."""
    opt_name = str(params.get("optimizer", "adam")).lower()
    decay = float(params.get("decay", 0.0))
    grad_clip = float(params.get("grad_clip", 0.0))

    transforms = []
    if grad_clip > 0.0:
        transforms.append(optax.clip_by_global_norm(grad_clip))
    if decay > 0.0:
        transforms.append(optax.add_decayed_weights(decay))
    if opt_name == "sgd":
        transforms.append(optax.scale(-1.0))
    else:
        transforms.append(optax.scale_by_adam())
        transforms.append(optax.scale(-1.0))
    return optax.chain(*transforms)


def _lr_at_step(
    base_lr: float,
    step: int,
    step_size: int,
    gamma: float,
    schedule: str = "step",
    total_steps: int = 1,
    min_lr: float = 0.0,
) -> float:
    if str(schedule).lower() == "cosine":
        denom = float(max(1, total_steps - 1))
        t = min(max(step, 0), max(1, total_steps - 1)) / denom
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * t))
    return base_lr * (gamma ** (step // max(1, step_size)))


def _make_batch_helpers(params: dict, act_fn):
    r = float(params["radius"])
    body_n = int(params["bodyBatch"])
    bdry_n = int(params["bdryBatch"])

    @jax.jit
    def resample(key):
        k1, k2, k_next = jax.random.split(key, 3)
        d1 = generateData.sampleFromDisk(k1, r, body_n)
        d2 = generateData.sampleFromSurface(k2, r, bdry_n)
        return d1, d2, k_next

    @jax.jit
    def eval_rel_err(net_params, data1):
        out = forward_batch(net_params, data1, act_fn)
        tgt = exact(r, data1)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def eval_bdry_err(net_params, data2):
        out = forward_batch(net_params, data2, act_fn)
        tgt = exact(r, data2)
        mse = jnp.mean((out - tgt) ** 2)
        return mse * 2.0 * math.pi * r

    return resample, eval_rel_err, eval_bdry_err


def _save_and_log(net_params, val_data, val_bdry, loss_val: float, step_idx: int, best_error: float, log_path: str, best_model_path: str, kind: str, eval_err_fn, eval_bdry_fn) -> float:
    err = float(eval_err_fn(net_params, val_data))
    bdry_loss = float(eval_bdry_fn(net_params, val_bdry))
    print(f"[{kind}] Step {step_idx}: Loss={loss_val:.6f}, Error={err:.6f}, BdryLoss={bdry_loss:.6e}")
    if err < best_error:
        best_error = err
        save_params(net_params, best_model_path)
        print(f"  -> Best model saved (best error: {best_error:.6f})")
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"{step_idx} {loss_val} {err} {bdry_loss}\n")
    return best_error


def _run_training_loop(net_params: dict, rng_key, params: dict, outdir: str, kind: str, step_fn_or_stages, opt_state):
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_model_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_model_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    with open(log_path, "w", encoding="utf-8"):
        pass

    act_fn = get_activation(params.get("activation", "tanh"))
    resample, eval_rel_err, eval_bdry_err = _make_batch_helpers(params, act_fn)

    lr = float(params["lr"])
    step_size = int(params["step_size"])
    gamma = float(params["gamma"])
    lr_schedule = str(params.get("lr_schedule", "step")).lower()
    min_lr = float(params.get("min_lr", 1e-5))
    total_steps = int(params["trainStep"])
    write_step = int(params["writeStep"])
    sample_step = int(params["sampleStep"])

    val_int_key, val_bdry_key, rng_key = jax.random.split(rng_key, 3)
    val_n = min(int(params.get("numQuad", 40000)), 8192)
    val_bdry_n = min(int(params.get("bdryBatch", 1024)) * 2, 4096)
    val_data = generateData.sampleFromDisk(val_int_key, float(params["radius"]), val_n)
    val_bdry = generateData.sampleFromSurface(val_bdry_key, float(params["radius"]), val_bdry_n)

    data1, data2, key = resample(rng_key)
    best_error = float("inf")
    is_staged = isinstance(step_fn_or_stages, (list, tuple))
    num_stages = len(step_fn_or_stages) if is_staged else 1

    for step in range(total_steps):
        lr_t = jnp.asarray(
            _lr_at_step(lr, step, step_size, gamma, lr_schedule, total_steps, min_lr),
            dtype=jnp.float64,
        )
        step_fn = step_fn_or_stages[step % num_stages] if is_staged else step_fn_or_stages
        net_params, opt_state, loss_arr = step_fn(net_params, opt_state, data1, data2, lr_t)

        if (step + 1) % write_step == 0:
            loss_val = float(loss_arr)
            best_error = _save_and_log(
                net_params, val_data, val_bdry, loss_val, step + 1, best_error,
                log_path, best_model_path, kind, eval_rel_err, eval_bdry_err,
            )
        if (step + 1) % sample_step == 0:
            data1, data2, key = resample(key)
        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            pct = int(round(100.0 * (step + 1) / total_steps))
            print(f"[{kind}] {pct}% finished...")

    save_params(net_params, last_model_path)
    if os.path.exists(best_model_path):
        return load_params(best_model_path)
    save_params(net_params, best_model_path)
    return net_params

# ---------------------------------------------------------------------------
# 1. End-to-end autograd trainer
# ---------------------------------------------------------------------------

def train_ad(net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    act_fn = get_activation(params.get("activation", "tanh"))
    r = float(params["radius"])
    penalty = float(params["penalty"])
    opt = _build_base_optimizer(params)
    opt_state = opt.init(net_params)

    def _loss_fn(p, d1, d2):
        return compute_energy_bc_loss(p, d1, d2, r, penalty, act_fn)

    @jax.jit
    def _step_fn(p, st, d1, d2, lr_t):
        loss, grads = jax.value_and_grad(_loss_fn)(p, d1, d2)
        upd, new_st = opt.update(grads, st, p)
        upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
        new_p = optax.apply_updates(p, upd)
        return new_p, new_st, loss

    return _run_training_loop(net_params, rng_key, params, outdir, "ad", _step_fn, opt_state)


# ---------------------------------------------------------------------------
# 2. Sequential (layerwise / blockwise) & Partial (layerpartial / blockpartial)
# ---------------------------------------------------------------------------

def _train_sequential(net_params: dict, rng_key, params: dict, outdir: str, kind: str, use_blocks: bool) -> dict:
    """Progressive deep-to-shallow suffix update with minimal memory (layerwise / blockwise).

    Each local stage update counts as 1 step (1 full round over L units = L steps:
    8 steps for layerwise, 5 steps for blockwise with nBlocks=3).
    At step s -> stage = s % L: shallow units {stage+1..L-1} are frozen, only the
    active suffix {0..stage} is differentiated and updated, and all intermediate
    activations/gradients are discarded immediately at the end of that step.
    """
    act_fn = get_activation(params.get("activation", "tanh"))
    r = float(params["radius"])
    penalty = float(params["penalty"])
    n_blocks = len(net_params["blocks"])
    paths = _unit_paths(n_blocks, use_blocks)
    num_units = len(paths)

    unit_opt = _build_base_optimizer(params)
    unit_states = tuple(unit_opt.init(_get_at(net_params, pth)) for pth in paths)

    def _make_stage_step(stage: int):
        active_paths = tuple(paths[: stage + 1])

        @jax.jit
        def _stage_step(p, states, d1, d2, lr_t):
            active_vals = tuple(_get_at(p, pth) for pth in active_paths)

            def _suffix_loss(vals):
                cur_p = p
                for pth, v in zip(active_paths, vals):
                    cur_p = _set_at(cur_p, pth, v)
                return compute_energy_bc_loss(cur_p, d1, d2, r, penalty, act_fn)

            loss_val, g_vals = jax.value_and_grad(_suffix_loss)(active_vals)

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

def _train_partial(net_params: dict, rng_key, params: dict, outdir: str, kind: str, use_blocks: bool) -> dict:
    """Staged deep-to-shallow partial-gradient update (layerpartial / blockpartial).

    Aligned with layerwise / blockwise: each local stage update counts as 1 outer step
    (1 full round over L units = L steps: 8 steps for layerpartial, 5 steps for blockpartial
    with nBlocks=3).
    At step s -> stage = s % L:
      - stage == 0: differentiate w.r.t. unit 0 (and unit 1 if L > 1), update unit 0,
        and carry unit 1's gradient slice to stage 1.
      - stage > 0: differentiate w.r.t. deeper units {0..stage-1} (and unit stage+1 if
        stage < L - 1), update unit `stage` with the delayed gradient carried from
        stage - 1, update {0..stage-1} with current gradients, and carry unit stage+1's
        gradient slice (or None at stage == L - 1).
    """
    act_fn = get_activation(params.get("activation", "tanh"))
    r = float(params["radius"])
    penalty = float(params["penalty"])
    n_blocks = len(net_params["blocks"])
    paths = _unit_paths(n_blocks, use_blocks)
    num_units = len(paths)

    unit_opt = _build_base_optimizer(params)
    unit_states = tuple(unit_opt.init(_get_at(net_params, pth)) for pth in paths)

    def _make_stage_step(stage: int):
        has_next = stage + 1 < num_units
        curr_update_indices = (0,) if stage == 0 else tuple(range(stage))
        grad_indices = curr_update_indices + ((stage + 1,) if has_next else ())
        grad_paths = tuple(paths[i] for i in grad_indices)

        @jax.jit
        def _stage_step(p, opt_state, d1, d2, lr_t):
            states, prev_grad = opt_state
            grad_vals = tuple(_get_at(p, pth) for pth in grad_paths)

            def _partial_loss(vals):
                cur_p = p
                for pth, v in zip(grad_paths, vals):
                    cur_p = _set_at(cur_p, pth, v)
                return compute_energy_bc_loss(cur_p, d1, d2, r, penalty, act_fn)

            loss_val, g_vals = jax.value_and_grad(_partial_loss)(grad_vals)
            state_list = list(states)

            def _apply_grad(params_tree, idx, g_val):
                path = paths[idx]
                u_val = _get_at(params_tree, path)
                upd, st = unit_opt.update(g_val, state_list[idx], u_val)
                upd = jax.tree_util.tree_map(lambda u: lr_t * u, upd)
                state_list[idx] = st
                return _set_at(params_tree, path, optax.apply_updates(u_val, upd))

            if stage > 0:
                p = _apply_grad(p, stage, prev_grad)

            for pos, idx in enumerate(curr_update_indices):
                p = _apply_grad(p, idx, g_vals[pos])

            next_prev_grad = g_vals[-1] if has_next else None
            return p, (tuple(state_list), next_prev_grad), loss_val

        return _stage_step

    stage_fns = tuple(_make_stage_step(s) for s in range(num_units))
    init_opt_state = (unit_states, None)
    return _run_training_loop(net_params, rng_key, params, outdir, kind, stage_fns, init_opt_state)


def train_layerwise(net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    return _train_sequential(net_params, rng_key, params, outdir, kind="layerwise", use_blocks=False)


def train_blockwise(net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    return _train_sequential(net_params, rng_key, params, outdir, kind="blockwise", use_blocks=True)


def train_layerpartial(net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    return _train_partial(net_params, rng_key, params, outdir, kind="layerpartial", use_blocks=False)


def train_blockpartial(net_params: dict, rng_key, params: dict, outdir: str) -> dict:
    return _train_partial(net_params, rng_key, params, outdir, kind="blockpartial", use_blocks=True)


TRAINERS = {
    "ad": train_ad,
    "layerwise": train_layerwise,
    "blockwise": train_blockwise,
    "layerpartial": train_layerpartial,
    "blockpartial": train_blockpartial,
}
