"""Shared PDE definition, RitzNet PyTree model, JAX Laplacian, pretraining, and evaluation."""

import math
import os
import pickle

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax

import generateData


def _srelu(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.square(jax.nn.relu(x))


def get_activation(name: str):
    name = (name or "tanh").lower()
    if name == "relu":
        return jax.nn.relu
    if name in ("srelu", "squared_relu"):
        return _srelu
    if name == "tanh":
        return jnp.tanh
    return jnp.tanh


def _init_linear(key, in_dim: int, out_dim: int, dtype=jnp.float64) -> dict:
    """Xavier normal initialization matching PyTorch nn.init.xavier_normal_ + zero bias."""
    std = math.sqrt(2.0 / (in_dim + out_dim))
    w = std * jax.random.normal(key, (in_dim, out_dim), dtype=dtype)
    b = jnp.zeros((out_dim,), dtype=dtype)
    return {"w": w, "b": b}


def init_ritz_params(key, params: dict) -> dict:
    """Initialize RitzNet parameters as a float64 PyTree."""
    width = int(params["width"])
    d = int(params["d"])
    dd = int(params["dd"])
    n_blocks = int(params.get("nBlocks", max(1, int(params.get("depth", 6)) // 2)))

    keys = jax.random.split(key, 2 + 2 * n_blocks)
    blocks = []
    for j in range(n_blocks):
        blocks.append({
            "l1": _init_linear(keys[1 + 2 * j], width, width),
            "l2": _init_linear(keys[2 + 2 * j], width, width),
        })
    return {
        "linearIn": _init_linear(keys[0], d, width),
        "blocks": blocks,
        "linearOut": _init_linear(keys[-1], width, dd),
    }


def forward_scalar(net_params: dict, x_pt: jnp.ndarray, act_fn) -> jnp.ndarray:
    """Evaluate scalar network output u(x) for a single point x_pt of shape (d,)."""
    x_pt = jnp.asarray(x_pt, dtype=jnp.float64)
    y = act_fn(x_pt @ net_params["linearIn"]["w"] + net_params["linearIn"]["b"])
    for blk in net_params["blocks"]:
        h = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"])
        h = act_fn(h @ blk["l2"]["w"] + blk["l2"]["b"])
        y = y + h
    out = y @ net_params["linearOut"]["w"] + net_params["linearOut"]["b"]
    return out[0]


def forward_batch(net_params: dict, data: jnp.ndarray, act_fn) -> jnp.ndarray:
    """Evaluate network output of shape (N, 1) over a batch (N, d)."""
    return jax.vmap(forward_scalar, in_axes=(None, 0, None))(net_params, data, act_fn)[:, None]


def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray, act_fn):
    """Compute scalar u(x) and exact Laplacian Δu(x) via JAX Hessian trace."""
    u_fn = lambda pt: forward_scalar(net_params, pt, act_fn)
    u_val = u_fn(x_pt)
    lap = jnp.trace(jax.hessian(u_fn)(x_pt))
    return u_val, lap


def laplacian(net_params: dict, data: jnp.ndarray, act_fn) -> jnp.ndarray:
    """Compute Laplacian Δu of shape (N, 1) over batch data (N, d)."""
    _, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0, None))(net_params, data, act_fn)
    return lap[:, None]


def ffun(data: jnp.ndarray) -> jnp.ndarray:
    return jnp.ones((data.shape[0], 1), dtype=jnp.float64)


def exact(r: float, data: jnp.ndarray) -> jnp.ndarray:
    """Exact solution u(x) satisfying Δ^2 u = 1 on disk of radius r."""
    s = jnp.sum(data * data, axis=1)
    output = (r ** 2 - s) ** 2 / 64.0 + r ** 2 * (r ** 2 - s) / 32.0
    return output[:, None]


def rough(r: float, data: jnp.ndarray) -> jnp.ndarray:
    """Smooth paraboloid teacher for pretraining, zero on boundary and peak-matched (3/64 * r^4) to exact."""
    s = jnp.sum(data * data, axis=1)
    output = (3.0 / 64.0) * (r ** 2) * (r ** 2 - s)
    return output[:, None]


def errorFun(output: jnp.ndarray, target: jnp.ndarray, params: dict = None) -> float:
    diff = output - target
    err = jnp.mean(diff * diff)
    ref = jnp.mean(target * target)
    return float(jnp.sqrt(err) / jnp.sqrt(ref))


def compute_energy_bc_loss(
    net_params: dict,
    x_int: jnp.ndarray,
    x_bdry: jnp.ndarray,
    r: float,
    penalty: float,
    act_fn,
) -> jnp.ndarray:
    """Deep Ritz biharmonic energy on interior + boundary L2 penalty."""
    u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0, None))(net_params, x_int, act_fn)
    loss_int = jnp.mean(0.5 * lap * lap - u_int) * math.pi * (r ** 2)
    out_bdry = forward_batch(net_params, x_bdry, act_fn)
    target_b = exact(r, x_bdry)
    loss_bc = jnp.mean((out_bdry - target_b) ** 2) * penalty * 2.0 * math.pi * r
    return loss_int + loss_bc


def save_params(net_params: dict, path: str):
    host_tree = jax.tree_util.tree_map(jax.device_get, net_params)
    with open(path, "wb") as f:
        pickle.dump(host_tree, f)


def load_params(path: str) -> dict:
    with open(path, "rb") as f:
        host_tree = pickle.load(f)
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=jnp.float64), host_tree)


def preTrain(net_params: dict, rng_key, params: dict, log_path: str) -> dict:
    pre_step = int(params.get("preStep", 0))
    with open(log_path, "w", encoding="utf-8"):
        pass
    if pre_step <= 0:
        return net_params

    act_fn = get_activation(params.get("activation", "tanh"))
    r = float(params["radius"])
    batch_size = int(params["bodyBatch"])
    write_step = int(params["writeStep"])
    pre_lr = float(params.get("preLr", 0.01))

    opt = optax.adam(learning_rate=pre_lr)
    opt_state = opt.init(net_params)

    def _loss_fn(p, x):
        out = forward_batch(p, x, act_fn)
        tgt = rough(r, x)
        return jnp.mean((out - tgt) ** 2) * math.pi * (r ** 2)

    @jax.jit
    def _pre_step(p, state, key):
        key, sample_key = jax.random.split(key)
        data = generateData.sampleFromDisk(sample_key, r, batch_size)
        loss, grads = jax.value_and_grad(_loss_fn)(p, data)
        updates, new_state = opt.update(grads, state, p)
        new_p = optax.apply_updates(p, updates)
        return new_p, new_state, key, loss, data

    @jax.jit
    def _eval_batch(p, data):
        out = forward_batch(p, data, act_fn)
        ref = exact(r, data)
        diff = out - ref
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(ref * ref))

    key = rng_key
    for step in range(pre_step):
        net_params, opt_state, key, loss_val, data = _pre_step(net_params, opt_state, key)
        if (step + 1) % write_step == 0:
            err = float(_eval_batch(net_params, data))
            lv = float(loss_val)
            print(f"PreStep {step + 1}: Loss={lv:.6f}, Error={err:.6f}")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {lv} {err}\n")

    return net_params


def evaluate(net_params: dict, rng_key, params: dict) -> float:
    num_quad = int(params["numQuad"])
    r = float(params["radius"])
    act_fn = get_activation(params.get("activation", "tanh"))

    @jax.jit
    def _eval_fn(p, data):
        out = forward_batch(p, data, act_fn)
        tgt = exact(r, data)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    data = generateData.sampleFromDisk(rng_key, r, num_quad)
    return float(_eval_fn(net_params, data))


def evaluate_boundary(net_params: dict, rng_key, params: dict) -> float:
    """Evaluate unpenalized boundary L2 squared-error integral on independent surface points."""
    num_bdry = min(int(params.get("numQuad", 40000)), 10000)
    r = float(params["radius"])
    act_fn = get_activation(params.get("activation", "tanh"))

    @jax.jit
    def _eval_bdry(p, x_bdry):
        out = forward_batch(p, x_bdry, act_fn)
        tgt = exact(r, x_bdry)
        mse = jnp.mean((out - tgt) ** 2)
        return mse * 2.0 * math.pi * r

    x_bdry = generateData.sampleFromSurface(rng_key, r, num_bdry)
    return float(_eval_bdry(net_params, x_bdry))
