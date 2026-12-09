"""Round 21+ SOTA v4 Deep Biharmonic Suite.

Implements the four mechanism-driven upgrades motivated by layerwise backpropagation
and derivative-jet theory:
  1. Domain-aware SFLI non-zero bias initialization (+ PirateNet U/V anchoring)
  2. LPINNs Layer-1 inverse-quadratic spatial localization (deep layers kept global)
  3. Depth-stable PirateNets (zero-initialized alpha gates) & Scaled-ResNet (L^{-1/2})
  4. Column-normalized SVD-orthogonalized & truncated Variational Last-Layer Solver
     (both in-loop Safe-VarPro and held-out-probe post-hoc SVD-LLS sweep)

Combined with unified Woodbury/Primal Subspace SPRING-QMC v4 (chunked jacrev,
RQMC, problem-calibrated trust-region / step-0 probe guard, optional L-BFGS-B polish).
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
from jax_functional import jnp_effective_rank, pure_jax_lbfgs
from pde_core import _init_linear, exact, load_params, rough, save_params
from run import GpuMemoryMonitor, summarize_loss_file
from trainers import _get_at, _set_at
from spring_suite import (
    _build_spring_regimes,
    _make_safe_varpro,
    sample_rqmc_disk,
    sample_rqmc_surface,
)
from spring_v3_suite import _solve_nystrom_woodbury, get_act_ext
from pde2_suite import (
    sample_square_bdry_iid,
    sample_square_bdry_rqmc,
    sample_square_iid,
    sample_square_rqmc,
)
from clamped_pde3_suite import (
    cl_disk_exact,
    cl_disk_normals,
    cl_disk_rhs,
    cl_disk_rough,
    cl_sq_exact,
    cl_sq_normals,
    cl_sq_rhs,
    cl_sq_rough,
)
from annulus_multiscale_suite import (
    _ANN_AREA,
    _ANN_PERIM,
    ann_exact,
    ann_normals,
    ann_rhs,
    ann_rough,
    ms_exact,
    ms_rhs,
    ms_rough,
    sample_ann_bdry,
    sample_ann_iid,
    sample_ann_rqmc,
)
from pde3d_nystrom_suite import (
    ball3d_exact,
    ball3d_rhs,
    ball3d_rough,
    cube3d_exact,
    cube3d_rhs,
    cube3d_rough,
    sample_ball3d_iid,
    sample_ball3d_rqmc,
    sample_cube3d_bdry_iid,
    sample_cube3d_bdry_rqmc,
    sample_cube3d_iid,
    sample_cube3d_rqmc,
    sample_sphere3d_iid,
    sample_sphere3d_rqmc,
)


# ---------------------------------------------------------------------------
# Parameter Initialization: Plain-MLP, ResNet, Scaled-ResNet, PirateNet, SFLI/LPINNs
# ---------------------------------------------------------------------------

def init_v4_params(key, arch: str, params: dict, init_mode: str = "sfli", lpinns_gamma: float = 2.5) -> dict:
    """Initialize network PyTree in float64."""
    width = int(params["width"])
    d = int(params["d"])
    dd = int(params["dd"])
    n_hidden = int(params.get("nHidden", 6))
    n_blocks = int(params.get("nBlocks", max(1, n_hidden // 2)))

    lin_in = _init_linear(key, d, width)
    if init_mode == "lpinns":
        lin_in = {
            **lin_in,
            "c": jnp.zeros((d, width), dtype=jnp.float64),
            "log_gamma": jnp.full((width,), math.log(float(lpinns_gamma)), dtype=jnp.float64),
        }

    if arch == "plain_mlp":
        keys = jax.random.split(key, 2 + n_hidden)
        lin_in = _init_linear(keys[0], d, width)
        if init_mode == "lpinns":
            lin_in = {
                **lin_in,
                "c": jnp.zeros((d, width), dtype=jnp.float64),
                "log_gamma": jnp.full((width,), math.log(float(lpinns_gamma)), dtype=jnp.float64),
            }
        return {
            "linearIn": lin_in,
            "hidden": [_init_linear(keys[1 + j], width, width) for j in range(n_hidden)],
            "linearOut": _init_linear(keys[-1], width, dd),
        }

    if arch in ("resnet", "scaled_resnet"):
        keys = jax.random.split(key, 2 + 2 * n_blocks)
        lin_in = _init_linear(keys[0], d, width)
        if init_mode == "lpinns":
            lin_in = {
                **lin_in,
                "c": jnp.zeros((d, width), dtype=jnp.float64),
                "log_gamma": jnp.full((width,), math.log(float(lpinns_gamma)), dtype=jnp.float64),
            }
        blocks = [
            {
                "l1": _init_linear(keys[1 + 2 * j], width, width),
                "l2": _init_linear(keys[2 + 2 * j], width, width),
            }
            for j in range(n_blocks)
        ]
        return {
            "linearIn": lin_in,
            "blocks": blocks,
            "linearOut": _init_linear(keys[-1], width, dd),
        }

    if arch == "piratenet":
        keys = jax.random.split(key, 4 + 2 * n_blocks)
        lin_in = _init_linear(keys[0], d, width)
        if init_mode == "lpinns":
            lin_in = {
                **lin_in,
                "c": jnp.zeros((d, width), dtype=jnp.float64),
                "log_gamma": jnp.full((width,), math.log(float(lpinns_gamma)), dtype=jnp.float64),
            }
        encU = _init_linear(keys[1], d, width)
        encV = _init_linear(keys[2], d, width)
        blocks = [
            {
                "l1": _init_linear(keys[3 + 2 * j], width, width),
                "l2": _init_linear(keys[4 + 2 * j], width, width),
                "alpha": jnp.zeros((1,), dtype=jnp.float64),
            }
            for j in range(n_blocks)
        ]
        return {
            "linearIn": lin_in,
            "encU": encU,
            "encV": encV,
            "blocks": blocks,
            "linearOut": _init_linear(keys[-1], width, dd),
        }

    if arch == "coupling_net":
        half = width // 2
        other = width - half
        assert half >= 1 and other >= 1, "coupling_net requires width >= 2"
        keys = jax.random.split(key, 2 + 2 * n_blocks)
        lin_in = _init_linear(keys[0], d, width)
        if init_mode == "lpinns":
            lin_in = {
                **lin_in,
                "c": jnp.zeros((d, width), dtype=jnp.float64),
                "log_gamma": jnp.full((width,), math.log(float(lpinns_gamma)), dtype=jnp.float64),
            }
        blocks = [
            {
                "l1": {**_init_linear(keys[1 + 2 * j], half, other), "alpha": jnp.full((1,), 0.15, dtype=jnp.float64)},
                "l2": {**_init_linear(keys[2 + 2 * j], other, half), "alpha": jnp.full((1,), 0.15, dtype=jnp.float64)},
            }
            for j in range(n_blocks)
        ]
        return {
            "linearIn": lin_in,
            "blocks": blocks,
            "linearOut": _init_linear(keys[-1], width, dd),
        }

    raise ValueError(f"Unsupported v4 arch: {arch}")


def apply_first_layer_init(
    net_params: dict,
    key,
    samp_int_rq,
    arch: str,
    width: int,
    init_mode: str = "sfli",
    w_scale: float = 1.0,
    lpinns_gamma: float = 2.5,
) -> dict:
    """Apply domain-aware SFLI anchor placement and optional LPINNs localization."""
    out = dict(net_params)
    lin = dict(out["linearIn"])
    w = float(w_scale) * lin["w"]
    lin["w"] = w

    if init_mode == "xavier":
        out["linearIn"] = lin
        return out

    k1, k2, k3 = jax.random.split(key, 3)
    anchors = samp_int_rq(k1, width)  # (width, d) inside true domain!
    b = -jnp.sum(anchors * w.T, axis=1)

    if init_mode == "fan":
        q = max(1, int(width) // 4)
        n_f = 2 * q
        bands = jnp.asarray([0.5, 1.0, 2.0], dtype=jnp.float64)
        col_scales = jnp.tile(bands, (q + 2) // 3)[:q]
        pair_scales = jnp.concatenate([col_scales, col_scales])
        w = jnp.hstack([w[:, :n_f] * pair_scales[None, :], w[:, n_f:]])
        lin["w"] = w
        k_ph, k_anc = jax.random.split(k1, 2)
        ph = jax.random.uniform(k_ph, (n_f,), minval=-math.pi, maxval=math.pi, dtype=jnp.float64)
        b_sfli = -jnp.sum(anchors[n_f:] * w[:, n_f:].T, axis=1)
        b = jnp.concatenate([ph, b_sfli])
    elif init_mode == "lpinns":
        lin["c"] = anchors.T  # (d, width)
        lin["log_gamma"] = jnp.full((width,), math.log(float(lpinns_gamma)), dtype=jnp.float64)

    lin["b"] = b
    out["linearIn"] = lin

    if arch == "piratenet":
        for enc_key, ek in (("encU", k2), ("encV", k3)):
            enc = dict(out[enc_key])
            ew = float(w_scale) * enc["w"]
            anc_e = samp_int_rq(ek, width)
            eb = -jnp.sum(anc_e * ew.T, axis=1)
            out[enc_key] = {"w": ew, "b": eb}

    return out


def compute_effective_rank(mat: jnp.ndarray, tol: float = 1e-3) -> float:
    """Compute effective numerical rank (sigma > tol * sigma_0 count) in pure JAX."""
    return jnp_effective_rank(mat, tol=tol)


def _sample_ann_rqmc_antithetic(key, n: int) -> jnp.ndarray:
    """4-way antithetic R2 RQMC on annulus [0.35, 1.0] (unbiased, ~6x lower variance)."""
    n_int = int(n)
    m = max(1, (n_int + 3) // 4)
    sh = jax.random.uniform(key, (2,), dtype=jnp.float64)
    idx = jnp.arange(1, m + 1, dtype=jnp.float64)
    u = jnp.mod(idx * 0.7548776662466927 + sh[0], 1.0)
    v = jnp.mod(idx * 0.5698402909980532 + sh[1], 1.0)
    us = jnp.concatenate([u, 1.0 - u, u, 1.0 - u])
    vs = jnp.concatenate([v, v, jnp.mod(v + 0.5, 1.0), jnp.mod(v + 0.5, 1.0)])
    rad = jnp.sqrt(0.35 * 0.35 + (1.0 - 0.35 * 0.35) * us)
    th = (2.0 * math.pi) * vs
    pts = jnp.stack([rad * jnp.cos(th), rad * jnp.sin(th)], axis=1)
    return pts[:n_int]


# ---------------------------------------------------------------------------
# Unified Problem + Architecture Operations
# ---------------------------------------------------------------------------

def make_v4_ops(
    problem: str,
    arch: str,
    act_fn,
    beta1: float = 10000.0,
    beta2: float = 0.0,
    init_mode: str = "sfli",
    antithetic_rqmc: bool = False,
    dual_snaps=None,
) -> dict:
    """Build unified forward/differential/variational/sampler ops for Round 21+ benchmarks."""
    is_lpinns = (init_mode == "lpinns")
    is_fan = (init_mode == "fan")

    def _first_layer(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        lin = net_params["linearIn"]
        z = x_pt @ lin["w"] + lin["b"]
        if is_fan:
            q = max(1, int(z.shape[0]) // 4)
            return jnp.concatenate([jnp.cos(z[:q]), jnp.sin(z[q : 2 * q]), act_fn(z[2 * q :])])
        a = act_fn(z)
        if is_lpinns:
            gamma = jnp.exp(jnp.clip(lin["log_gamma"], -3.0, 2.5))
            dist2 = jnp.sum(jnp.square(x_pt[:, None] - lin["c"]), axis=0)
            gate = jax.lax.rsqrt(1.0 + jnp.square(gamma) * dist2)
            return a * gate
        return a

    if arch == "plain_mlp":
        def base_hidden(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
            x = jnp.asarray(x_pt, dtype=jnp.float64)
            y = _first_layer(net_params, x)
            for layer in net_params["hidden"]:
                y = act_fn(y @ layer["w"] + layer["b"])
            return y

        def layer_specs(net_params: dict):
            return (
                [("linearIn", ("linearIn",))]
                + [(f"h{j}", ("hidden", j)) for j in range(len(net_params["hidden"]))]
                + [("linearOut", ("linearOut",))]
            )

    elif arch in ("resnet", "scaled_resnet"):
        def base_hidden(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
            x = jnp.asarray(x_pt, dtype=jnp.float64)
            y = _first_layer(net_params, x)
            scale = 1.0 / math.sqrt(float(max(1, len(net_params["blocks"])))) if arch == "scaled_resnet" else 1.0
            for blk in net_params["blocks"]:
                h = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"])
                h = act_fn(h @ blk["l2"]["w"] + blk["l2"]["b"])
                y = y + scale * h
            return y

        def layer_specs(net_params: dict):
            specs = [("linearIn", ("linearIn",))]
            for j in range(len(net_params["blocks"])):
                specs.append((f"b{j}_l1", ("blocks", j, "l1")))
                specs.append((f"b{j}_l2", ("blocks", j, "l2")))
            specs.append(("linearOut", ("linearOut",)))
            return specs

    elif arch == "piratenet":
        def base_hidden(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
            x = jnp.asarray(x_pt, dtype=jnp.float64)
            y = _first_layer(net_params, x)
            u_enc = act_fn(x @ net_params["encU"]["w"] + net_params["encU"]["b"])
            v_enc = act_fn(x @ net_params["encV"]["w"] + net_params["encV"]["b"])
            for blk in net_params["blocks"]:
                f = act_fn(y @ blk["l1"]["w"] + blk["l1"]["b"])
                z = f * u_enc + (1.0 - f) * v_enc
                g = act_fn(z @ blk["l2"]["w"] + blk["l2"]["b"])
                a = blk["alpha"][0]
                y = a * g + (1.0 - a) * y
            return y

        def layer_specs(net_params: dict):
            # Keep each residual block atomic so alpha gates & block weights precondition jointly
            return (
                [("linearIn", ("linearIn",)), ("encU", ("encU",)), ("encV", ("encV",))]
                + [(f"b{j}", ("blocks", j)) for j in range(len(net_params["blocks"]))]
                + [("linearOut", ("linearOut",))]
            )

    elif arch == "coupling_net":
        def _sn_weight(mat: jnp.ndarray, tau: float = 1.0) -> jnp.ndarray:
            """4-step power iteration (stop_gradient on vectors) enforcing ||W||_2 <= tau."""
            m_sg = jax.lax.stop_gradient(mat)
            u = jnp.ones((mat.shape[0],), dtype=jnp.float64)
            u = u / jnp.maximum(jnp.linalg.norm(u), 1e-12)
            for _ in range(4):
                v = m_sg.T @ u
                v = v / jnp.maximum(jnp.linalg.norm(v), 1e-12)
                u = m_sg @ v
                u = u / jnp.maximum(jnp.linalg.norm(u), 1e-12)
            u_sg = jax.lax.stop_gradient(u)
            v_sg = jax.lax.stop_gradient(v)
            sigma = jnp.dot(u_sg, mat @ v_sg)
            return mat / jnp.maximum(1.0, sigma / float(tau))

        def base_hidden(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
            x = jnp.asarray(x_pt, dtype=jnp.float64)
            y = _first_layer(net_params, x)
            half = int(y.shape[0]) // 2
            h1, h2 = y[:half], y[half:]
            for blk in net_params["blocks"]:
                l1, l2 = blk["l1"], blk["l2"]
                w1 = _sn_weight(l1["w"], tau=1.0)
                h2 = h2 + l1["alpha"][0] * act_fn(h1 @ w1 + l1["b"])
                w2 = _sn_weight(l2["w"], tau=1.0)
                h1 = h1 + l2["alpha"][0] * act_fn(h2 @ w2 + l2["b"])
            return jnp.concatenate([h1, h2], axis=0)

        def layer_specs(net_params: dict):
            specs = [("linearIn", ("linearIn",))]
            for j in range(len(net_params["blocks"])):
                specs.append((f"b{j}_l1", ("blocks", j, "l1")))
                specs.append((f"b{j}_l2", ("blocks", j, "l2")))
            specs.append(("linearOut", ("linearOut",)))
            return specs
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    # Problem geometry, exact solution, RHS, distance ansatz, samplers
    if problem == "disk_navier":
        area, perim = math.pi, 2.0 * math.pi
        form = "navier"
        dist_fn = None
        exact_fn = lambda pts: exact(1.0, pts)
        rhs_fn = lambda pts: jnp.ones((pts.shape[0],), dtype=jnp.float64)
        rough_fn = lambda pts: rough(1.0, pts)
        bdry_target_fn = lambda pts: exact(1.0, pts).reshape(-1)
        normal_fn = cl_disk_normals
        samp_int_iid = lambda k, n: generateData.sampleFromDisk(k, 1.0, n)
        samp_bd_iid = lambda k, n: generateData.sampleFromSurface(k, 1.0, n)
        samp_int_rq = lambda k, n: sample_rqmc_disk(k, 1.0, n)
        samp_bd_rq = lambda k, n: sample_rqmc_surface(k, 1.0, n)
    elif problem == "square_multiscale":
        area, perim = 1.0, 4.0
        form = "navier"
        dist_fn = None
        exact_fn, rhs_fn, rough_fn = ms_exact, ms_rhs, ms_rough
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
        normal_fn = cl_sq_normals
        samp_int_iid, samp_bd_iid = sample_square_iid, sample_square_bdry_iid
        samp_int_rq, samp_bd_rq = sample_square_rqmc, sample_square_bdry_rqmc
    elif problem in ("annulus_stiff", "annulus_clamped"):
        area, perim = _ANN_AREA, _ANN_PERIM
        form = "clamped"
        dist_fn = None
        exact_fn, rhs_fn, rough_fn, normal_fn = ann_exact, ann_rhs, ann_rough, ann_normals
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
        samp_int_iid = sample_ann_iid
        samp_bd_iid = lambda k, n: sample_ann_bdry(k, n, rqmc=False)
        samp_int_rq = _sample_ann_rqmc_antithetic if antithetic_rqmc else sample_ann_rqmc
        samp_bd_rq = lambda k, n: sample_ann_bdry(k, n, rqmc=True)
    elif problem == "clamped_disk_hard":
        area, perim = math.pi, 2.0 * math.pi
        form = "hard_clamped"
        dist_fn = lambda pt: (1.0 - jnp.sum(jnp.square(pt))) ** 2
        exact_fn, rhs_fn, rough_fn, normal_fn = cl_disk_exact, cl_disk_rhs, cl_disk_rough, cl_disk_normals
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
        samp_int_iid = lambda k, n: generateData.sampleFromDisk(k, 1.0, n)
        samp_bd_iid = lambda k, n: generateData.sampleFromSurface(k, 1.0, n)
        samp_int_rq = lambda k, n: sample_rqmc_disk(k, 1.0, n)
        samp_bd_rq = lambda k, n: sample_rqmc_surface(k, 1.0, n)
    elif problem == "clamped_square_hard":
        area, perim = 1.0, 4.0
        form = "hard_clamped"
        dist_fn = lambda pt: (16.0 * pt[0] * (1.0 - pt[0]) * pt[1] * (1.0 - pt[1])) ** 2
        exact_fn, rhs_fn, rough_fn, normal_fn = cl_sq_exact, cl_sq_rhs, cl_sq_rough, cl_sq_normals
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
        samp_int_iid, samp_bd_iid = sample_square_iid, sample_square_bdry_iid
        samp_int_rq, samp_bd_rq = sample_square_rqmc, sample_square_bdry_rqmc
    elif problem == "ball_3d":
        area, perim = (4.0 * math.pi) / 3.0, 4.0 * math.pi
        form = "navier"
        dist_fn = None
        exact_fn, rhs_fn, rough_fn = ball3d_exact, ball3d_rhs, ball3d_rough
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
        normal_fn = lambda xb: xb / jnp.maximum(jnp.linalg.norm(xb, axis=1, keepdims=True), 1e-12)
        samp_int_iid, samp_bd_iid = sample_ball3d_iid, sample_sphere3d_iid
        samp_int_rq, samp_bd_rq = sample_ball3d_rqmc, sample_sphere3d_rqmc
    elif problem == "cube_3d":
        area, perim = 1.0, 6.0
        form = "navier"
        dist_fn = None
        exact_fn, rhs_fn, rough_fn = cube3d_exact, cube3d_rhs, cube3d_rough
        bdry_target_fn = lambda pts: jnp.zeros((pts.shape[0],), dtype=jnp.float64)
        normal_fn = lambda xb: jnp.where(
            jnp.abs(xb - 1.0) < 1e-9, 1.0, jnp.where(jnp.abs(xb) < 1e-9, -1.0, 0.0)
        )
        samp_int_iid, samp_bd_iid = sample_cube3d_iid, sample_cube3d_bdry_iid
        samp_int_rq, samp_bd_rq = sample_cube3d_rqmc, sample_cube3d_bdry_rqmc
    else:
        raise ValueError(f"Unsupported problem: {problem}")

    def forward_scalar(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        y = base_hidden(net_params, x_pt)
        raw = (y @ net_params["linearOut"]["w"] + net_params["linearOut"]["b"])[0]
        return dist_fn(x_pt) * raw if dist_fn is not None else raw

    def forward_batch(net_params: dict, data: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, data)[:, None]

    def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray):
        u_fn = lambda pt: forward_scalar(net_params, pt)
        return u_fn(x_pt), jnp.trace(jax.hessian(u_fn)(x_pt))

    def point_normal_deriv(net_params: dict, x_pt: jnp.ndarray, n_pt: jnp.ndarray) -> jnp.ndarray:
        return jnp.dot(jax.grad(lambda pt: forward_scalar(net_params, pt))(x_pt), n_pt)

    raw_bdry_target_fn = bdry_target_fn
    dual_list = tuple(dual_snaps) if dual_snaps else ()

    def eff_bdry_target_fn(pts: jnp.ndarray) -> jnp.ndarray:
        g_raw = raw_bdry_target_fn(pts)
        if not dual_list or float(beta1) <= 0.0:
            return g_raw
        lam_u = jnp.zeros_like(g_raw)
        for w_u_j, _, snap_p in dual_list:
            if float(w_u_j) != 0.0:
                u_j = jax.lax.stop_gradient(jax.vmap(forward_scalar, in_axes=(None, 0))(snap_p, pts))
                lam_u = lam_u + float(w_u_j) * (u_j - g_raw)
        return g_raw - lam_u / max(float(beta1), 1e-12)

    def eff_bdry_dn_target_fn(pts: jnp.ndarray, n_b: jnp.ndarray) -> jnp.ndarray:
        lam_dn = jnp.zeros((pts.shape[0],), dtype=jnp.float64)
        if not dual_list or float(beta2) <= 0.0:
            return lam_dn
        for _, w_dn_j, snap_p in dual_list:
            if float(w_dn_j) != 0.0:
                dn_j = jax.lax.stop_gradient(jax.vmap(point_normal_deriv, in_axes=(None, 0, 0))(snap_p, pts, n_b))
                lam_dn = lam_dn + float(w_dn_j) * dn_j
        return -lam_dn / max(float(beta2), 1e-12)

    def energy_bc_loss(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray = None) -> jnp.ndarray:
        u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
        loss_int = jnp.mean(0.5 * lap * lap - rhs_fn(x_int) * u_int) * area
        if form == "hard_clamped":
            return loss_int
        u_b = jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, x_bdry)
        g_b = eff_bdry_target_fn(x_bdry)
        loss_u = jnp.mean(jnp.square(u_b - g_b)) * float(beta1) * perim
        if form == "navier":
            return loss_int + loss_u
        n_b = normal_fn(x_bdry)
        dn_b = jax.vmap(point_normal_deriv, in_axes=(None, 0, 0))(net_params, x_bdry, n_b)
        g_dn_b = eff_bdry_dn_target_fn(x_bdry, n_b)
        loss_dn = jnp.mean(jnp.square(dn_b - g_dn_b)) * float(beta2) * perim
        return loss_int + loss_u + loss_dn

    return {
        "problem": problem,
        "arch": arch,
        "dim": 3 if problem in ("ball_3d", "cube_3d") else 2,
        "form": form,
        "area": area,
        "perim": perim,
        "beta1": float(beta1),
        "beta2": float(beta2),
        "dist_fn": dist_fn,
        "exact_fn": exact_fn,
        "rhs_fn": rhs_fn,
        "rough_fn": rough_fn,
        "bdry_target_fn": raw_bdry_target_fn,
        "raw_bdry_target_fn": raw_bdry_target_fn,
        "eff_bdry_target_fn": eff_bdry_target_fn,
        "eff_bdry_dn_target_fn": eff_bdry_dn_target_fn,
        "dual_snaps": dual_list,
        "normal_fn": normal_fn,
        "samp_int_iid": samp_int_iid,
        "samp_bd_iid": samp_bd_iid,
        "samp_int_rq": samp_int_rq,
        "samp_bd_rq": samp_bd_rq,
        "base_hidden": base_hidden,
        "hidden_features": base_hidden,
        "layer_specs": layer_specs,
        "forward_scalar": forward_scalar,
        "forward_batch": forward_batch,
        "point_u_and_laplacian": point_u_and_laplacian,
        "point_normal_deriv": point_normal_deriv,
        "energy_bc_loss": energy_bc_loss,
    }


def make_boosted_ops(base_ops: dict, base_params: dict, delta_arch: str, act_fn, delta_init_mode: str = "sfli") -> dict:
    """Create exact additive residual-boosting ops u(x) = u_0(x) + delta_u(x) with frozen u_0."""
    delta_ops = make_v4_ops(
        base_ops["problem"], delta_arch, act_fn,
        beta1=base_ops["beta1"], beta2=base_ops["beta2"],
        init_mode=delta_init_mode,
        antithetic_rqmc=(base_ops["samp_int_rq"] is _sample_ann_rqmc_antithetic),
        dual_snaps=base_ops.get("dual_snaps"),
    )
    base_pt_ul = base_ops["point_u_and_laplacian"]
    base_fs = base_ops["forward_scalar"]
    base_pt_dn = base_ops["point_normal_deriv"]
    delta_base_hidden = delta_ops["base_hidden"]
    delta_fs = delta_ops["forward_scalar"]
    delta_pt_ul = delta_ops["point_u_and_laplacian"]
    delta_pt_dn = delta_ops["point_normal_deriv"]
    form = base_ops["form"]
    area, perim = base_ops["area"], base_ops["perim"]
    beta1, beta2 = base_ops["beta1"], base_ops["beta2"]
    rhs_fn, normal_fn = base_ops["rhs_fn"], base_ops["normal_fn"]
    eff_bdry_target_fn = base_ops["eff_bdry_target_fn"]
    eff_bdry_dn_target_fn = base_ops["eff_bdry_dn_target_fn"]

    def forward_scalar(net_params: dict, x_pt: jnp.ndarray) -> jnp.ndarray:
        return jax.lax.stop_gradient(base_fs(base_params, x_pt)) + delta_fs(net_params, x_pt)

    def forward_batch(net_params: dict, data: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, data)[:, None]

    def point_u_and_laplacian(net_params: dict, x_pt: jnp.ndarray):
        u0, lap0 = base_pt_ul(base_params, x_pt)
        du, dlap = delta_pt_ul(net_params, x_pt)
        return jax.lax.stop_gradient(u0) + du, jax.lax.stop_gradient(lap0) + dlap

    def point_normal_deriv(net_params: dict, x_pt: jnp.ndarray, n_pt: jnp.ndarray) -> jnp.ndarray:
        dn0 = jax.lax.stop_gradient(base_pt_dn(base_params, x_pt, n_pt))
        return dn0 + delta_pt_dn(net_params, x_pt, n_pt)

    def energy_bc_loss(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray = None) -> jnp.ndarray:
        u_int, lap = jax.vmap(point_u_and_laplacian, in_axes=(None, 0))(net_params, x_int)
        loss_int = jnp.mean(0.5 * lap * lap - rhs_fn(x_int) * u_int) * area
        if form == "hard_clamped":
            return loss_int
        u_b = jax.vmap(forward_scalar, in_axes=(None, 0))(net_params, x_bdry)
        g_b = eff_bdry_target_fn(x_bdry)
        loss_u = jnp.mean(jnp.square(u_b - g_b)) * float(beta1) * perim
        if form == "navier":
            return loss_int + loss_u
        n_b = normal_fn(x_bdry)
        dn_b = jax.vmap(point_normal_deriv, in_axes=(None, 0, 0))(net_params, x_bdry, n_b)
        g_dn_b = eff_bdry_dn_target_fn(x_bdry, n_b)
        loss_dn = jnp.mean(jnp.square(dn_b - g_dn_b)) * float(beta2) * perim
        return loss_int + loss_u + loss_dn

    return {
        **delta_ops,
        "base_ops": base_ops,
        "base_params": base_params,
        "base_hidden": delta_base_hidden,
        "hidden_features": delta_base_hidden,
        "forward_scalar": forward_scalar,
        "forward_batch": forward_batch,
        "point_u_and_laplacian": point_u_and_laplacian,
        "point_normal_deriv": point_normal_deriv,
        "energy_bc_loss": energy_bc_loss,
        "is_boosted": True,
    }


def build_v4_regimes(ops: dict, specs, width: int, full_network: bool = False):
    """Build block-coordinate subspace regimes supporting Plain-MLP, ResNet, Scaled-ResNet, and PirateNet."""
    L = len(specs)
    if full_network:
        return [("FULL_ALL", tuple(range(L)))]
    if ops["arch"] != "piratenet":
        # PirateNet handled specially below; reuse proven spring regimes for Plain-MLP / ResNet / Scaled-ResNet / CouplingNet
        proxy_ops = {**ops, "arch": "resnet" if ops["arch"] in ("scaled_resnet", "coupling_net") else ops["arch"]}
        return _build_spring_regimes(proxy_ops, specs, width, full_network=False)

    # PirateNet specs: 0=linearIn, 1=encU, 2=encV, 3..3+n_blocks-1 = b0..b_{nb-1}, L-1=linearOut
    n_blocks = max(0, L - 4)
    cand = [(0, 1, 2, 3)] if n_blocks >= 1 else [(0, 1, 2)]
    if width >= 32:
        for b in range(1, n_blocks):
            cand.append((3 + b,))
    else:
        b = 1
        while b + 1 < n_blocks:
            cand.append((3 + b, 3 + b + 1))
            b += 2
        if n_blocks >= 2 and (3 + n_blocks - 1,) not in cand and (3 + n_blocks - 2, 3 + n_blocks - 1) not in cand:
            cand.append((3 + n_blocks - 1,))
    if n_blocks >= 2:
        cand.append((0, 1, 2, 3 + n_blocks - 1))

    seen, regimes = set(), []
    for tup in cand:
        if tup not in seen:
            seen.add(tup)
            regimes.append((f"S{len(regimes)}_{'_'.join(specs[k][0] for k in tup)}", tup))
    return regimes


# ---------------------------------------------------------------------------
# Column-Normalized SVD-Orthogonalized & Truncated Variational Last-Layer Solver
# ---------------------------------------------------------------------------

def _extract_linear_design_mats(ops: dict, net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray, chunk_size: int = 512):
    """Build interior value/Laplacian matrices and boundary matrices via chunked autodiff."""
    hf = ops["base_hidden"]
    dist_fn = ops["dist_fn"]
    form = ops["form"]
    rhs_fn = ops["rhs_fn"]
    eff_bdry_tgt_fn = ops["eff_bdry_target_fn"]
    eff_bdry_dn_tgt_fn = ops["eff_bdry_dn_target_fn"]
    nrm_fn = ops["normal_fn"]
    area, perim = ops["area"], ops["perim"]
    beta1, beta2 = ops["beta1"], ops["beta2"]
    is_boosted = bool(ops.get("is_boosted", False))

    def _pt_int(pt):
        g = jnp.concatenate([hf(net_params, pt), jnp.ones((1,), dtype=jnp.float64)])
        if dist_fn is not None:
            f_vec = dist_fn(pt) * g
            def _b_fn(q):
                return dist_fn(q) * jnp.concatenate([hf(net_params, q), jnp.ones((1,), dtype=jnp.float64)])
            lap_vec = jnp.trace(jax.hessian(_b_fn)(pt), axis1=1, axis2=2)
        else:
            f_vec = g
            lap_vec = jnp.trace(jax.hessian(lambda q: hf(net_params, q))(pt), axis1=1, axis2=2)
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

    c_i = area / float(ni)
    f_int = rhs_fn(x_int)
    rhs = c_i * (F_mat.T @ f_int)
    if is_boosted:
        base_ops, base_p = ops["base_ops"], ops["base_params"]
        _, lap0_i = jax.vmap(base_ops["point_u_and_laplacian"], in_axes=(None, 0))(base_p, x_int)
        rhs = rhs - c_i * (A_mat.T @ lap0_i)
    M_blocks = [math.sqrt(c_i) * A_mat]

    if form != "hard_clamped":
        nb = int(x_bdry.shape[0])
        c_b1 = beta1 * perim / float(nb)
        phi_b = jax.vmap(lambda q: hf(net_params, q))(x_bdry)
        B_mat = jnp.hstack([phi_b, jnp.ones((nb, 1), dtype=jnp.float64)])
        g_b = eff_bdry_tgt_fn(x_bdry)
        if is_boosted:
            base_ops, base_p = ops["base_ops"], ops["base_params"]
            u0_b = jax.vmap(base_ops["forward_scalar"], in_axes=(None, 0))(base_p, x_bdry)
            g_b = g_b - u0_b
        rhs = rhs + 2.0 * c_b1 * (B_mat.T @ g_b)
        M_blocks.append(math.sqrt(2.0 * c_b1) * B_mat)

        if form == "clamped":
            c_b2 = beta2 * perim / float(nb)
            n_b = nrm_fn(x_bdry)
            dn_b = jax.vmap(lambda q, npt: jax.jacobian(lambda z: hf(net_params, z))(q) @ npt)(x_bdry, n_b)
            D_mat = jnp.hstack([dn_b, jnp.zeros((nb, 1), dtype=jnp.float64)])
            g_dn_b = eff_bdry_dn_tgt_fn(x_bdry, n_b)
            if is_boosted:
                base_ops, base_p = ops["base_ops"], ops["base_params"]
                dn0_b = jax.vmap(base_ops["point_normal_deriv"], in_axes=(None, 0, 0))(base_p, x_bdry, n_b)
                g_dn_b = g_dn_b - dn0_b
            rhs = rhs + 2.0 * c_b2 * (D_mat.T @ g_dn_b)
            M_blocks.append(math.sqrt(2.0 * c_b2) * D_mat)

    M_mat = jnp.concatenate(M_blocks, axis=0)
    return M_mat, rhs


def _solve_from_svd(Vt: jnp.ndarray, sig: jnp.ndarray, col_s: jnp.ndarray, rhs: jnp.ndarray, tau: float):
    """Reconstruct last-layer coefficients from thin SVD of column-normalized design matrix M_hat."""
    s0 = jnp.maximum(sig[0], 1e-30)
    keep = sig > (tau * s0)
    inv_s2 = jnp.where(keep, 1.0 / jnp.square(jnp.maximum(sig, 1e-30)), 0.0)
    rhs_hat = rhs / col_s
    c_hat = Vt.T @ (inv_s2 * (Vt @ rhs_hat))
    coef = c_hat / col_s
    rank_kept = jnp.sum(keep.astype(jnp.int32))
    return coef, rank_kept


def _make_svd_varpro_solver(ops: dict, tau: float = 1e-10, chunk_size: int = 512):
    """Exact SVD-orthogonalized and truncated last-layer variational solver compatible with _make_safe_varpro."""

    @jax.jit
    def _solve(net_params: dict, x_int: jnp.ndarray, x_bdry: jnp.ndarray = None):
        M_mat, rhs = _extract_linear_design_mats(ops, net_params, x_int, x_bdry, chunk_size=chunk_size)
        col_s = jnp.maximum(jnp.linalg.norm(M_mat, axis=0), 1e-15)
        M_hat = M_mat / col_s[None, :]
        _, sig, Vt = jnp.linalg.svd(M_hat, full_matrices=False)
        coef, _ = _solve_from_svd(Vt, sig, col_s, rhs, float(tau))
        wd = int(coef.shape[0]) - 1
        cand_p = {**net_params, "linearOut": {"w": coef[:wd, None], "b": coef[wd : wd + 1]}}
        # Return M_hat singular values summary (or square matrix placeholder if needed cleanly)
        return cand_p, sig

    return _solve


def solve_svd_lls_sweep(
    ops: dict,
    net_params: dict,
    solve_xi: jnp.ndarray,
    solve_xb: jnp.ndarray,
    probe_xi: jnp.ndarray,
    probe_xb: jnp.ndarray,
    taus=(1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14),
):
    """Post-hoc SVD-LLS across truncation thresholds selected strictly by held-out RQMC energy probe."""
    ebc = ops["energy_bc_loss"]
    probe_xi_j = jnp.asarray(probe_xi, dtype=jnp.float64)
    probe_xb_j = jnp.asarray(probe_xb, dtype=jnp.float64) if probe_xb is not None else None
    solve_xi_j = jnp.asarray(solve_xi, dtype=jnp.float64)
    solve_xb_j = jnp.asarray(solve_xb, dtype=jnp.float64) if solve_xb is not None else None

    @jax.jit
    def _decomp(p, xi, xb):
        M_mat, rhs = _extract_linear_design_mats(ops, p, xi, xb, chunk_size=512)
        s_raw = jnp.linalg.svd(M_mat, compute_uv=False)
        col_s = jnp.maximum(jnp.linalg.norm(M_mat, axis=0), 1e-15)
        M_hat = M_mat / col_s[None, :]
        _, sig, Vt = jnp.linalg.svd(M_hat, full_matrices=False)
        return s_raw, sig, Vt, col_s, rhs

    @jax.jit
    def _eval_energy(p):
        return ebc(p, probe_xi_j, probe_xb_j)

    s_raw, sig, Vt, col_s, rhs = _decomp(net_params, solve_xi_j, solve_xb_j)
    n_sig = int(sig.shape[0])
    cond_hat = float(sig[0] / jnp.maximum(sig[-1], 1e-30)) if n_sig > 0 else float("inf")
    n_raw = int(s_raw.shape[0])
    cond_raw = float(s_raw[0] / jnp.maximum(s_raw[-1], 1e-30)) if n_raw > 0 else float("inf")

    base_energy = float(_eval_energy(net_params))
    hysteresis = max(1e-4 * abs(base_energy), 1e-4)
    best_energy = base_energy
    best_params = net_params
    best_tau = None
    best_rank = n_sig
    wd = int(col_s.shape[0]) - 1

    for tau in taus:
        coef, rkept = _solve_from_svd(Vt, sig, col_s, rhs, float(tau))
        if not bool(jnp.all(jnp.isfinite(coef))):
            continue
        cand_p = {**net_params, "linearOut": {"w": coef[:wd, None], "b": coef[wd : wd + 1]}}
        ce = float(_eval_energy(cand_p))
        if math.isfinite(ce) and ce < (base_energy - hysteresis) and ce < best_energy:
            best_energy = ce
            best_params = cand_p
            best_tau = float(tau)
            best_rank = int(rkept)

    return best_params, {
        "best_tau": best_tau,
        "rank_kept": best_rank,
        "full_rank": n_sig,
        "cond_M_raw": cond_raw,
        "cond_M_colnorm": cond_hat,
        "base_probe_energy": base_energy,
        "svd_probe_energy": best_energy,
        "hysteresis_thresh": hysteresis,
        "improved": best_tau is not None,
    }


def solve_strong_biharmonic_svd_sweep(
    ops: dict,
    net_params: dict,
    solve_xi: jnp.ndarray,
    probe_xi: jnp.ndarray,
    taus=(1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12),
    weight_mode: str = "uniform",
):
    """Strong-form 4th-order biharmonic last-layer SVD polish for smooth hard-BC basins."""
    hf, dist_fn, rhs_fn = ops["base_hidden"], ops["dist_fn"], ops["rhs_fn"]
    area = ops["area"]
    solve_xi_j = jnp.asarray(solve_xi, dtype=jnp.float64)
    probe_xi_j = jnp.asarray(probe_xi, dtype=jnp.float64)

    def _bih_basis(p, pt):
        def _b(q):
            g = jnp.concatenate([hf(p, q), jnp.ones((1,), dtype=jnp.float64)])
            return dist_fn(q) * g if dist_fn is not None else g

        def _lap(q):
            return jnp.trace(jax.hessian(_b)(q), axis1=1, axis2=2)

        return jnp.trace(jax.hessian(_lap)(pt), axis1=1, axis2=2)

    @jax.jit
    def _prep(p):
        ni, nip = int(solve_xi_j.shape[0]), int(probe_xi_j.shape[0])
        A4 = jax.lax.map(
            lambda xc: jax.vmap(lambda pt: _bih_basis(p, pt))(xc),
            solve_xi_j.reshape((ni // 128, 128, -1)),
        ).reshape((ni, -1))
        f4 = rhs_fn(solve_xi_j)
        A4_p = jax.lax.map(
            lambda xc: jax.vmap(lambda pt: _bih_basis(p, pt))(xc),
            probe_xi_j.reshape((nip // 128, 128, -1)),
        ).reshape((nip, -1))
        f4_p = rhs_fn(probe_xi_j)
        if weight_mode == "dist" and dist_fn is not None:
            w_s = jnp.sqrt(jnp.maximum(jax.vmap(dist_fn)(solve_xi_j), 1e-6))
            w_p = jnp.sqrt(jnp.maximum(jax.vmap(dist_fn)(probe_xi_j), 1e-6))
            w_s = w_s / jnp.maximum(jnp.sqrt(jnp.mean(jnp.square(w_s))), 1e-12)
            w_p = w_p / jnp.maximum(jnp.sqrt(jnp.mean(jnp.square(w_p))), 1e-12)
        else:
            w_s = jnp.ones((ni,), dtype=jnp.float64)
            w_p = jnp.ones((nip,), dtype=jnp.float64)
        ci = area / float(ni)
        M = math.sqrt(ci) * (w_s[:, None] * A4)
        y_t = math.sqrt(ci) * (w_s * f4)
        cs = jnp.maximum(jnp.linalg.norm(M, axis=0), 1e-15)
        _, sig, Vt = jnp.linalg.svd(M / cs[None, :], full_matrices=False)
        rhs_norm = M.T @ y_t
        return A4_p, f4_p, w_p, sig, Vt, cs, rhs_norm

    A4_p, f4_p, w_p, sig, Vt, cs, rhs_norm = _prep(net_params)
    n_sig = int(sig.shape[0])
    base_c = jnp.concatenate([net_params["linearOut"]["w"][:, 0], net_params["linearOut"]["b"]])
    base_res = float(jnp.mean(jnp.square(w_p * (A4_p @ base_c - f4_p))))
    best_res = base_res
    best_params = net_params
    best_tau = None
    best_rank = n_sig
    wd = int(cs.shape[0]) - 1

    # Require H4 smoothness (MSE < 1e-2) and clear 2x residual reduction to prevent H2 distortion
    for tau in taus:
        coef, rkept = _solve_from_svd(Vt, sig, cs, rhs_norm, float(tau))
        if not bool(jnp.all(jnp.isfinite(coef))):
            continue
        res_p = float(jnp.mean(jnp.square(w_p * (A4_p @ coef - f4_p))))
        if math.isfinite(res_p) and res_p < 0.5 * base_res and res_p < 1e-2 and res_p < best_res:
            best_res = res_p
            best_params = {**net_params, "linearOut": {"w": coef[:wd, None], "b": coef[wd : wd + 1]}}
            best_tau = float(tau)
            best_rank = int(rkept)

    return best_params, {
        "best_tau": best_tau,
        "rank_kept": best_rank,
        "full_rank": n_sig,
        "base_pde_mse": base_res,
        "strong_pde_mse": best_res,
        "improved": best_tau is not None,
    }


# ---------------------------------------------------------------------------
# Pretraining & Evaluation Helpers
# ---------------------------------------------------------------------------

def unified_v4_pretrain(ops: dict, net_params: dict, rng_key, params: dict, log_path: str) -> dict:
    """Cosine-scheduled Adam pretraining against smooth rough shape inside the true domain."""
    steps = int(params.get("preStep", 0))
    open(log_path, "w", encoding="utf-8").close()
    if steps <= 0:
        return net_params

    fb, rough_fn, samp = ops["forward_batch"], ops["rough_fn"], ops["samp_int_rq"]
    area, bsz, pre_lr = ops["area"], int(params["bodyBatch"]), float(params.get("preLr", 0.01))
    sched = optax.cosine_decay_schedule(init_value=pre_lr, decay_steps=max(1, steps), alpha=0.05)
    opt = optax.adam(learning_rate=sched)
    ost = opt.init(net_params)

    @jax.jit
    def _pstep(p, s, xi):
        lv, g = jax.value_and_grad(lambda c: jnp.mean(jnp.square(fb(c, xi) - rough_fn(xi))) * area)(p)
        up, ns = opt.update(g, s, p)
        return optax.apply_updates(p, up), ns, lv

    @jax.jit
    def _samp(k):
        k1, kn = jax.random.split(k)
        return samp(k1, bsz), kn

    xi, key = _samp(rng_key)
    for st in range(steps):
        net_params, ost, lv = _pstep(net_params, ost, xi)
        if (st + 1) % 10 == 0:
            xi, key = _samp(key)
        if (st + 1) % 500 == 0:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{st + 1} {float(lv):.6f}\n")

    # Ensure PirateNet residual gates start active after pretraining
    if ops["arch"] == "piratenet":
        new_blocks = []
        for blk in net_params["blocks"]:
            a = blk["alpha"]
            a_safe = jnp.where(jnp.abs(a) < 1e-3, jnp.asarray([0.02], dtype=jnp.float64), a)
            new_blocks.append({**blk, "alpha": a_safe})
        net_params = {**net_params, "blocks": new_blocks}

    return net_params


def make_v4_eval_fns(ops: dict):
    fb, ex = ops["forward_batch"], ops["exact_fn"]
    btgt = ops["bdry_target_fn"]
    form, perim = ops["form"], ops["perim"]
    pt_dn, nrm_fn = ops["point_normal_deriv"], ops["normal_fn"]

    @jax.jit
    def _eval_err(p, pts):
        out, tgt = fb(p, pts), ex(pts)
        diff = out - tgt
        return jnp.sqrt(jnp.mean(diff * diff)) / jnp.sqrt(jnp.mean(tgt * tgt))

    @jax.jit
    def _eval_bc(p, xb):
        bu = jnp.mean(jnp.square(fb(p, xb)[:, 0] - btgt(xb))) * perim
        if form == "clamped" or form == "hard_clamped":
            dn = jax.vmap(pt_dn, in_axes=(None, 0, 0))(p, xb, nrm_fn(xb))
            return bu, jnp.mean(jnp.square(dn)) * (perim if form == "clamped" else 1.0)
        return bu, jnp.asarray(0.0, dtype=jnp.float64)

    return _eval_err, _eval_bc


# ---------------------------------------------------------------------------
# Unified SPRING-QMC v4 Engine (Woodbury/Primal + Chunked jacrev + SVD-VarPro)
# ---------------------------------------------------------------------------

def train_spring_v4(
    ops: dict,
    net_params: dict,
    rng_key,
    params: dict,
    outdir: str,
    probe_always: bool = False,
    damp_min: float = 1e-5,
    max_step_norm: float = 5.0,
    varpro_tau: float = 1e-10,
    nystrom_rank: int = 0,
    engd_ni_override: int = 0,
    engd_nb_override: int = 0,
    chunk_size_override: int = 0,
    lbfgs_polish: int = 0,
    lbfgs_ni: int = 8192,
    lbfgs_nb: int = 2048,
    lbfgs_stages: int = 1,
    lbfgs_maxcor: int = 50,
    lbfgs_resample_every: int = 0,
    return_last_also: bool = False,
) -> dict:
    """Subspace Woodbury/Primal SPRING-QMC v4 with SVD-VarPro and optional L-BFGS-B polish."""
    kind = "spring_qmc_v4"
    problem, arch = ops["problem"], ops["arch"]
    form, area, perim = ops["form"], ops["area"], ops["perim"]
    beta1, beta2 = ops["beta1"], ops["beta2"]
    width = int(params["width"])
    n_blocks = int(params.get("nBlocks", 3))
    specs = ops["layer_specs"](net_params)
    L = len(specs)
    paths = [pth for _, pth in specs]
    unit_names = [nm for nm, _ in specs]
    regimes = build_v4_regimes(ops, specs, width, full_network=False)
    M = len(regimes)

    pt_ul, fs, ebc = ops["point_u_and_laplacian"], ops["forward_scalar"], ops["energy_bc_loss"]
    pt_dn, nrm_fn = ops["point_normal_deriv"], ops["normal_fn"]
    base_alphas = jnp.array([1.0, 0.5, 0.25, 0.1, 0.03, 0.01], dtype=jnp.float64)
    if chunk_size_override > 0:
        chunk_sz = int(chunk_size_override)
    elif width >= 48 or ops.get("dim", 2) == 3:
        chunk_sz = 64
    elif n_blocks >= 6 and width >= 32:
        chunk_sz = 128
    else:
        chunk_sz = 256

    def _mk_kernel(active_indices):
        ap = tuple(paths[i] for i in active_indices)

        @jax.jit
        def _k(p, mf, x_i, x_b, g_xi, g_xb, damp, aceil, mu_t, probe_active, sketch_key):
            av = tuple(_get_at(p, pt) for pt in ap)
            pv = tuple(_get_at(mf, pt) for pt in ap)
            th0, unravel = ravel_pytree(av)
            pp, _ = ravel_pytree(pv)
            p_sub, ni = int(th0.shape[0]), int(x_i.shape[0])
            nb = int(x_b.shape[0]) if x_b is not None else 0
            n_tot = ni if form == "hard_clamped" else (ni + (2 * nb if form == "clamped" else nb))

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

            if ni > chunk_sz and (ni % chunk_sz) == 0:
                x_chunks = x_i.reshape((ni // chunk_sz, chunk_sz, -1))
                J_lap = jax.lax.map(
                    lambda xc: jax.jacrev(lambda t: jax.vmap(pt_ul, in_axes=(None, 0))(_put(t), xc)[1])(th0),
                    x_chunks,
                ).reshape((ni, p_sub))
            else:
                J_lap = jax.jacrev(lambda t: jax.vmap(pt_ul, in_axes=(None, 0))(_put(t), x_i)[1])(th0)

            O_blocks = [math.sqrt(area / float(ni)) * J_lap]
            if form != "hard_clamped":
                Ju = jax.jacrev(lambda t: jax.vmap(fs, in_axes=(None, 0))(_put(t), x_b))(th0)
                O_blocks.append(math.sqrt(2.0 * beta1 * perim / float(nb)) * Ju)
                if form == "clamped":
                    nb_vec = nrm_fn(x_b)
                    Jd = jax.jacrev(lambda t: jax.vmap(pt_dn, in_axes=(None, 0, 0))(_put(t), x_b, nb_vec))(th0)
                    O_blocks.append(math.sqrt(2.0 * beta2 * perim / float(nb)) * Jd)

            O = jnp.concatenate(O_blocks, axis=0)
            reg = damp * jnp.maximum(jnp.sum(jnp.square(O)) / float(p_sub), 1e-6) + 1e-8
            rhs = -g + reg * mu_t * pp

            if nystrom_rank > 0 and min(p_sub, n_tot) > nystrom_rank:
                raw_phi = _solve_nystrom_woodbury(O, rhs, reg, sketch_key, nystrom_rank)
            elif p_sub <= n_tot:
                raw_phi = jnp.linalg.solve((O.T @ O) + reg * jnp.eye(p_sub, dtype=jnp.float64), rhs)
            else:
                K = (O @ O.T) + reg * jnp.eye(n_tot, dtype=jnp.float64)
                raw_phi = (rhs - (O.T @ jnp.linalg.solve(K, O @ rhs))) / reg

            raw_phi = jnp.where(jnp.isfinite(raw_phi), raw_phi, 0.0)
            phi_nrm = jnp.sqrt(jnp.sum(jnp.square(raw_phi)) + 1e-24)
            sdir = raw_phi * jnp.minimum(1.0, float(max_step_norm) / jnp.maximum(phi_nrm, 1e-12))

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
    vp_solver = _make_svd_varpro_solver(ops, tau=varpro_tau, chunk_size=512)

    @jax.jit
    def _det_loss(p, xi, xb):
        return ebc(p, xi, xb)

    # Choose batch sizes per problem so K80 dual/chunked solves fit smoothly in VRAM
    if engd_ni_override > 0:
        en_i = engd_ni_override
        en_b = max(128, engd_nb_override)
    elif form == "hard_clamped":
        en_i, en_b = (1024 if (arch == "piratenet" and width >= 32) else 2048), 256
    elif form == "clamped":
        en_i, en_b = 1024, 512
    else:
        en_i, en_b = (1024, 256) if width >= 32 else (1024, 512)

    @jax.jit
    def _esamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, en_i), (None if form == "hard_clamped" else ops["samp_bd_rq"](k2, en_b)), kn

    @jax.jit
    def _vsamp(k):
        k1, k2, kn = jax.random.split(k, 3)
        return ops["samp_int_rq"](k1, 4096), (None if form == "hard_clamped" else ops["samp_bd_rq"](k2, 1024)), kn

    @jax.jit
    def _ema(ep, cp):
        return jax.tree_util.tree_map(lambda e, x: 0.90 * e + 0.10 * x, ep, cp)

    eval_err, eval_bc = make_v4_eval_fns(ops)
    log_path = os.path.join(outdir, f"lossData_{kind}.txt")
    best_path = os.path.join(outdir, f"best_model_{kind}.pkl")
    last_path = os.path.join(outdir, f"last_model_{kind}.pkl")
    ema_path = os.path.join(outdir, f"ema_model_{kind}.pkl")
    v4_best_path = os.path.join(outdir, f"v4_best_model_{kind}.pkl")
    open(log_path, "w", encoding="utf-8").close()

    vk1, vk2, pk, gk, tk, vpk, sk_k = jax.random.split(rng_key, 7)
    vd = ops["samp_int_iid"](vk1, min(int(params["numQuad"]), 8192))
    vb = ops["samp_bd_iid"](vk2, min(int(params["bdryBatch"]) * 2, 4096))
    pk1, pk2 = jax.random.split(pk, 2)
    probe_n_i = 4096 if form == "hard_clamped" else 2048
    probe_n_b = 1024 if form == "clamped" else 512
    probe_xi = ops["samp_int_rq"](pk1, probe_n_i)
    probe_xb = None if form == "hard_clamped" else ops["samp_bd_rq"](pk2, probe_n_b)
    gk1, gk2 = jax.random.split(gk, 2)
    guard_xi = ops["samp_int_rq"](gk1, probe_n_i)
    guard_xb = None if form == "hard_clamped" else ops["samp_bd_rq"](gk2, probe_n_b)

    svp_e = _make_safe_varpro(vp_solver, _det_loss, _vsamp, probe_xi, probe_xb, require_basin=False, blend_alpha=1.0)
    svp_t = _make_safe_varpro(vp_solver, _det_loss, _vsamp, guard_xi, guard_xb, require_basin=False, blend_alpha=0.5)

    vp_att, vp_acc = 1, 0
    net_params, vpk, dl_prev, ok = svp_e(net_params, vpk)
    vp_acc += int(ok)

    d1, d2, key = _esamp(tk)
    mf = jax.tree_util.tree_map(jnp.zeros_like, net_params)
    best_err, damp = float("inf"), max(1e-3, float(damp_min))
    ema_params, ema_gain = None, [0.0] * M
    r_cnt, last_win = [0] * M, [0] * L
    cur_reg, win_idx = 0, 0
    total_steps, write_step = int(params["trainStep"]), int(params["writeStep"])
    tail_start = 0 if probe_always else int(0.60 * total_steps)
    taper_start, ema_start = int(0.85 * total_steps), int(0.80 * total_steps)
    accept_count = 0

    for step in range(total_steps):
        prog = float(step) / float(max(1, total_steps - 1))
        aceil = 0.03 + 0.5 * 0.97 * (1.0 + math.cos(math.pi * prog))
        is_tail = step >= tail_start
        mu_cur = (
            0.80 * (1.0 - 0.5 * (step - taper_start) / float(max(1, total_steps - 1 - taper_start)))
            if step >= taper_start else 0.80
        )
        sk_k, sk_step = jax.random.split(sk_k)
        net_params, mf, la, aa = kernels[cur_reg](
            net_params, mf, d1, d2, guard_xi, guard_xb,
            jnp.asarray(damp, dtype=jnp.float64),
            jnp.asarray(aceil, dtype=jnp.float64),
            jnp.asarray(mu_cur, dtype=jnp.float64),
            jnp.asarray(is_tail, dtype=jnp.bool_),
            sk_step,
        )
        al = float(aa)
        accept_count += int(al > 0.0)
        if al >= 0.45 * aceil:
            damp = max(float(damp_min), damp * 0.85)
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
            dl_now = float(_det_loss(net_params, probe_xi, probe_xb))
            gain = max(-0.5, min(1.0, (dl_prev - dl_now) / max(1e-4, abs(dl_prev) + 0.2)))
            ema_gain[cur_reg] = 0.65 * ema_gain[cur_reg] + 0.35 * gain
            dl_prev = dl_now
            if win_idx < M:
                cur_reg = win_idx
            else:
                scores = [
                    0.5 * ema_gain[mi]
                    + 0.05 * (sum(math.sqrt(max(0, win_idx - last_win[u])) for u in mu_) / float(max(1, len(mu_))))
                    + 0.08 * math.sqrt(math.log(win_idx + 2.0) / (r_cnt[mi] + 1.0))
                    for mi, (_, mu_) in enumerate(regimes)
                ]
                cur_reg = max(range(M), key=lambda idx: scores[idx])

        if step >= ema_start:
            ema_params = net_params if ema_params is None else _ema(ema_params, net_params)

        if (step + 1) % write_step == 0:
            err = float(eval_err(net_params, vd))
            bu, bdn = (float(v) for v in eval_bc(net_params, vb))
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"{step + 1} {float(la)} {err} {bu}\n")
            if math.isfinite(err) and err < best_err:
                best_err = err
                save_params(net_params, best_path)
                save_params(net_params, v4_best_path)

        if (step + 1) % 3 == 0:
            d1, d2, key = _esamp(key)

        if total_steps >= 10 and (step + 1) % max(1, total_steps // 10) == 0:
            print(
                f"[{kind}] {int(round(100.0 * (step + 1) / total_steps))}% "
                f"regime={regimes[cur_reg][0]} damp={damp:.2e} alpha={al:.3f} "
                f"bestVal={best_err:.4e} VP={vp_acc}/{vp_att}"
            )

    net_params, vpk, _, _ = svp_t(net_params, vpk)
    if ema_params is not None:
        ema_params, vpk, _, _ = svp_t(ema_params, vpk)
        save_params(ema_params, ema_path)

    # Optional fixed-RQMC or multi-grid resampled pure-JAX L-BFGS tail polish (chunked lax.scan to avoid OOM & overfitting)
    if lbfgs_polish > 0:
        r_ev = int(lbfgs_resample_every)
        stages = max(1, int(lbfgs_stages))
        if r_ev > 0:
            stages = max(stages, (int(lbfgs_polish) + r_ev - 1) // r_ev)
        stage_iters = max(1, int(lbfgs_polish) // stages)
        ni_l = int(lbfgs_ni)
        nb_l = int(lbfgs_nb)
        lbfgs_chunk = 2048 if (width >= 48 or ops.get("dim", 2) == 3) else 4096
        n_chunks = (
            max(1, ni_l // lbfgs_chunk)
            if (ni_l > lbfgs_chunk and (ni_l % lbfgs_chunk) == 0 and (form == "hard_clamped" or (nb_l % (ni_l // lbfgs_chunk)) == 0))
            else 1
        )
        st_l = {"done_iters": 0, "best_err": best_err}

        for st_idx in range(stages):
            sk = jax.random.fold_in(rng_key, 1000 + st_idx)
            lp_k1, lp_k2 = jax.random.split(sk, 2)
            fix_xi = ops["samp_int_rq"](lp_k1, ni_l)
            fix_xb = None if form == "hard_clamped" else ops["samp_bd_rq"](lp_k2, nb_l)
            start_p = load_params(best_path) if os.path.exists(best_path) else net_params
            e_start = float(eval_err(start_p, vd))
            theta0, unravel = ravel_pytree(start_p)

            if n_chunks == 1:
                @jax.jit
                def _vg(th):
                    return jax.value_and_grad(lambda c: ebc(unravel(c), fix_xi, fix_xb))(th)
            else:
                xi_chunks = fix_xi.reshape((n_chunks, ni_l // n_chunks, -1))
                xb_chunks = None if fix_xb is None else fix_xb.reshape((n_chunks, nb_l // n_chunks, -1))

                @jax.jit
                def _vg(th):
                    def _scan_body(carry, chunk):
                        lsum, gsum = carry
                        xi_c, xb_c = (chunk, None) if xb_chunks is None else chunk
                        lc, gc = jax.value_and_grad(lambda c: ebc(unravel(c), xi_c, xb_c))(th)
                        return (lsum + lc, gsum + gc), None

                    scan_in = xi_chunks if xb_chunks is None else (xi_chunks, xb_chunks)
                    init_c = (jnp.asarray(0.0, dtype=jnp.float64), jnp.zeros_like(th))
                    (ltot, gtot), _ = jax.lax.scan(_scan_body, init_c, scan_in)
                    inv_c = 1.0 / float(n_chunks)
                    return ltot * inv_c, gtot * inv_c

            def _cb(xk_vec, f_val, nit):
                p_cur = unravel(xk_vec)
                e_cur = float(eval_err(p_cur, vd))
                bu_cur, _ = (float(v) for v in eval_bc(p_cur, vb))
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"{total_steps + st_l['done_iters'] + int(nit)} {float(f_val)} {e_cur} {bu_cur}\n")
                if math.isfinite(e_cur) and e_cur < st_l["best_err"]:
                    st_l["best_err"] = e_cur
                    save_params(p_cur, best_path)

            res = pure_jax_lbfgs(
                _vg, theta0,
                maxiter=stage_iters, maxcor=int(lbfgs_maxcor),
                ftol=1e-14, gtol=1e-11, callback=_cb, callback_every=25,
            )
            st_l["done_iters"] += int(res["nit"])
            polished_p = unravel(res["x"])
            e_pol = float(eval_err(polished_p, vd))
            if math.isfinite(e_pol) and e_pol < st_l["best_err"]:
                st_l["best_err"] = e_pol
                save_params(polished_p, best_path)
            if r_ev > 0 and (not math.isfinite(e_pol) or e_pol > e_start * 1.05):
                net_params = start_p
            else:
                net_params = polished_p
            print(
                f"[{kind}+lbfgs] stage={st_idx + 1}/{stages} nit={res['nit']} status={res['status']} "
                f"valErr={e_pol:.4e} bestVal={st_l['best_err']:.4e}"
            )

    save_params(net_params, last_path)
    best_ret = load_params(best_path) if os.path.exists(best_path) else net_params
    return (best_ret, net_params) if return_last_also else best_ret


# ---------------------------------------------------------------------------
# Built-in Mathematical & Numerical Verification (--verify-only)
# ---------------------------------------------------------------------------

def run_v4_verification():
    """Verify SFLI rank boost, PirateNet alpha=0 identity property, LPINNs smooth 4th-order AD, and SVD-VarPro."""
    res = {}
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)

    # 1. Verify SFLI Annulus anchors & effective rank boost vs Xavier zero-bias
    ops_ann = make_v4_ops("annulus_clamped", "plain_mlp", jnp.tanh, beta1=500000.0, beta2=50000.0, init_mode="sfli")
    p_base = init_v4_params(k1, "plain_mlp", {"width": 16, "d": 2, "dd": 1, "nHidden": 6}, init_mode="sfli")
    anc_key = jax.random.split(k2, 3)[0]
    anc = ops_ann["samp_int_rq"](anc_key, 16)
    r_anc = jnp.linalg.norm(anc, axis=1)
    assert bool(jnp.all(r_anc >= 0.35 - 1e-12) and jnp.all(r_anc <= 1.0 + 1e-12)), "Annulus SFLI anchor out of domain!"

    p_sfli = apply_first_layer_init(p_base, k2, ops_ann["samp_int_rq"], "plain_mlp", 16, init_mode="sfli", w_scale=1.5)
    z_anc = anc @ p_sfli["linearIn"]["w"] + p_sfli["linearIn"]["b"]
    diag_zero_err = float(jnp.max(jnp.abs(jnp.diag(z_anc))))
    assert diag_zero_err < 1e-14, f"SFLI anchor zero-crossing error {diag_zero_err}"

    pts_test = ops_ann["samp_int_rq"](k3, 256)
    phi_xav = jnp.tanh(pts_test @ p_base["linearIn"]["w"] + p_base["linearIn"]["b"])
    phi_sfli = jnp.tanh(pts_test @ p_sfli["linearIn"]["w"] + p_sfli["linearIn"]["b"])
    rank_xav = compute_effective_rank(phi_xav, tol=1e-2)
    rank_sfli = compute_effective_rank(phi_sfli, tol=1e-2)
    res["sfli_annulus_diag_err"] = diag_zero_err
    res["sfli_annulus_l1_rank_xav"] = rank_xav
    res["sfli_annulus_l1_rank_sfli"] = rank_sfli
    assert rank_sfli >= rank_xav, f"SFLI rank {rank_sfli} < Xavier rank {rank_xav}"

    # 2. Verify PirateNet alpha=0 reduces identically to 1-layer map and has finite jacrev/Hessian
    ops_pir = make_v4_ops("disk_navier", "piratenet", jnp.tanh, beta1=10000.0, beta2=0.0, init_mode="sfli")
    p_pir = init_v4_params(k1, "piratenet", {"width": 16, "d": 2, "dd": 1, "nBlocks": 6}, init_mode="sfli")
    p_pir = apply_first_layer_init(p_pir, k2, ops_pir["samp_int_rq"], "piratenet", 16, init_mode="sfli")
    pt_s = jnp.asarray([0.3, -0.4], dtype=jnp.float64)
    y_pir0 = ops_pir["base_hidden"](p_pir, pt_s)
    y_l1 = jnp.tanh(pt_s @ p_pir["linearIn"]["w"] + p_pir["linearIn"]["b"])
    pir_id_err = float(jnp.max(jnp.abs(y_pir0 - y_l1)))
    assert pir_id_err < 1e-14, f"PirateNet alpha=0 identity mismatch {pir_id_err}"
    u_p, lap_p = ops_pir["point_u_and_laplacian"](p_pir, pt_s)
    assert bool(jnp.isfinite(u_p) and jnp.isfinite(lap_p))
    res["piratenet_alpha0_id_err"] = pir_id_err

    # 3. Verify LPINNs Layer-1 localization, 3D ops, and SVD-VarPro (including boosted variational energy)
    for prob, arch, imode, dim in [
        ("square_multiscale", "plain_mlp", "lpinns", 2),
        ("square_multiscale", "plain_mlp", "fan", 2),
        ("annulus_stiff", "plain_mlp", "sfli", 2),
        ("clamped_square_hard", "plain_mlp", "sfli", 2),
        ("disk_navier", "scaled_resnet", "sfli", 2),
        ("ball_3d", "plain_mlp", "sfli", 3),
    ]:
        ops = make_v4_ops(prob, arch, jnp.tanh, beta1=50000.0, beta2=5000.0, init_mode=imode)
        prms = init_v4_params(k1, arch, {"width": 16, "d": dim, "dd": 1, "nHidden": 6, "nBlocks": 3}, init_mode=imode)
        prms = apply_first_layer_init(prms, k2, ops["samp_int_rq"], arch, 16, init_mode=imode)
        xi = ops["samp_int_rq"](k2, 512)
        xb = None if ops["form"] == "hard_clamped" else ops["samp_bd_rq"](k3, 256)
        pxi = ops["samp_int_rq"](k3, 512)
        pxb = None if ops["form"] == "hard_clamped" else ops["samp_bd_rq"](k1, 256)
        e0 = float(ops["energy_bc_loss"](prms, pxi, pxb))
        vp_p, sig = _make_svd_varpro_solver(ops, tau=1e-10)(prms, xi, xb)
        e1 = float(ops["energy_bc_loss"](vp_p, pxi, pxb))
        assert math.isfinite(e0) and math.isfinite(e1) and e1 <= e0 + 1e-8, f"SVD-VarPro failed on {prob}: e0={e0}, e1={e1}"
        lv, g_t = jax.value_and_grad(lambda p: ops["energy_bc_loss"](p, xi, xb))(prms)
        assert bool(jnp.isfinite(lv) and all(jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(g_t)))
        res[f"svd_vp_{prob}_{imode}_drop"] = e0 - e1
        res[f"svd_vp_{prob}_{imode}_condhat"] = float(sig[0] / max(float(sig[-1]), 1e-30))

    # 4. Verify Variational Boosting exact zero-residual init & SVD-VarPro energy decrease
    ops_b0 = make_v4_ops("annulus_stiff", "plain_mlp", jnp.tanh, beta1=50000.0, beta2=5000.0, init_mode="sfli")
    p_b0 = init_v4_params(k1, "plain_mlp", {"width": 16, "d": 2, "dd": 1, "nHidden": 6}, init_mode="sfli")
    p_b0 = apply_first_layer_init(p_b0, k2, ops_b0["samp_int_rq"], "plain_mlp", 16, init_mode="sfli")
    b_ops = make_boosted_ops(ops_b0, p_b0, "plain_mlp", jnp.tanh, delta_init_mode="sfli")
    d_p = init_v4_params(k2, "plain_mlp", {"width": 12, "d": 2, "dd": 1, "nHidden": 4}, init_mode="sfli")
    d_p = apply_first_layer_init(d_p, k3, ops_b0["samp_int_rq"], "plain_mlp", 12, init_mode="sfli")
    d_p = {**d_p, "linearOut": {"w": jnp.zeros_like(d_p["linearOut"]["w"]), "b": jnp.zeros_like(d_p["linearOut"]["b"])}}
    xi_b = ops_b0["samp_int_rq"](k2, 512)
    xb_b = ops_b0["samp_bd_rq"](k3, 256)
    e_base = float(ops_b0["energy_bc_loss"](p_b0, xi_b, xb_b))
    e_zero = float(b_ops["energy_bc_loss"](d_p, xi_b, xb_b))
    assert abs(e_base - e_zero) < 1e-12, f"Boosted zero-init mismatch {e_base} vs {e_zero}"
    d_vp, _ = _make_svd_varpro_solver(b_ops, tau=1e-10)(d_p, xi_b, xb_b)
    e_bvp = float(b_ops["energy_bc_loss"](d_vp, xi_b, xb_b))
    assert e_bvp <= e_zero + 1e-8, f"Boosted SVD-VarPro increased energy: {e_zero} -> {e_bvp}"
    res["boost_zero_init_diff"] = abs(e_base - e_zero)
    res["boost_svd_vp_drop"] = e_zero - e_bvp

    # 5. Verify pure_jax_lbfgs decreases variational biharmonic energy cleanly without SciPy/NumPy
    theta_b, unravel_b = ravel_pytree(d_p)
    lbfgs_vg = jax.jit(lambda c: jax.value_and_grad(lambda cv: b_ops["energy_bc_loss"](unravel_b(cv), xi_b, xb_b))(c))
    lbfgs_res = pure_jax_lbfgs(lbfgs_vg, theta_b, maxiter=15, maxcor=10)
    e_lbfgs = float(b_ops["energy_bc_loss"](unravel_b(lbfgs_res["x"]), xi_b, xb_b))
    assert math.isfinite(e_lbfgs) and e_lbfgs <= e_zero + 1e-8, f"pure_jax_lbfgs failed: {e_zero} -> {e_lbfgs}"
    res["pure_jax_lbfgs_drop"] = e_zero - e_lbfgs
    res["pure_jax_lbfgs_nit"] = int(lbfgs_res["nit"])

    # 6. Verify Functional Variational ALM (F-ALM): exact consistency between energy_bc_loss and SVD-VarPro
    for prob_alm, b1_a, b2_a in [("disk_navier", 10000.0, 0.0), ("annulus_stiff", 50000.0, 5000.0)]:
        ops_0 = make_v4_ops(prob_alm, "plain_mlp", jnp.tanh, beta1=b1_a, beta2=b2_a, init_mode="sfli")
        p_0 = init_v4_params(k1, "plain_mlp", {"width": 16, "d": 2, "dd": 1, "nHidden": 4}, init_mode="sfli")
        p_0 = apply_first_layer_init(p_0, k2, ops_0["samp_int_rq"], "plain_mlp", 16, init_mode="sfli")
        snap_p, _ = _make_svd_varpro_solver(ops_0, tau=1e-12)(p_0, xi_b, xb_b)
        ops_alm = make_v4_ops(
            prob_alm, "plain_mlp", jnp.tanh,
            beta1=b1_a, beta2=b2_a, init_mode="sfli",
            dual_snaps=((b1_a, b2_a, snap_p),),
        )
        e_alm_before = float(ops_alm["energy_bc_loss"](snap_p, xi_b, xb_b))
        alm_p, _ = _make_svd_varpro_solver(ops_alm, tau=1e-12)(snap_p, xi_b, xb_b)
        e_alm_after = float(ops_alm["energy_bc_loss"](alm_p, xi_b, xb_b))
        assert e_alm_after <= e_alm_before + 1e-8, f"F-ALM SVD-VarPro increased energy on {prob_alm}: {e_alm_before} -> {e_alm_after}"
        grad_lin = jax.grad(lambda lo: ops_alm["energy_bc_loss"]({**alm_p, "linearOut": lo}, xi_b, xb_b))(alm_p["linearOut"])
        lin_grad_norm = float(jnp.sqrt(sum(jnp.sum(jnp.square(v)) for v in jax.tree_util.tree_leaves(grad_lin))))
        assert lin_grad_norm < 1e-7, f"F-ALM linearOut gradient {lin_grad_norm} != 0 on {prob_alm}"
        res[f"f_alm_{prob_alm}_drop"] = e_alm_before - e_alm_after
        res[f"f_alm_{prob_alm}_lin_grad"] = lin_grad_norm

    # 7. Verify DeepCouplingNet (ICML 2026): exact AD Laplacian vs FD & finite deep H=8 gradients
    ops_cp = make_v4_ops("square_multiscale", "coupling_net", jnp.tanh, beta1=50000.0, beta2=0.0, init_mode="lpinns")
    p_cp = init_v4_params(k1, "coupling_net", {"width": 16, "d": 2, "dd": 1, "nHidden": 8, "nBlocks": 4}, init_mode="lpinns")
    p_cp = apply_first_layer_init(p_cp, k2, ops_cp["samp_int_rq"], "coupling_net", 16, init_mode="lpinns")
    pt_c = jnp.asarray([0.37, 0.61], dtype=jnp.float64)
    _, lap_cp_ad = ops_cp["point_u_and_laplacian"](p_cp, pt_c)
    eps_c = 1e-4
    dx_c = jnp.asarray([eps_c, 0.0], dtype=jnp.float64)
    dy_c = jnp.asarray([0.0, eps_c], dtype=jnp.float64)
    f_cp = ops_cp["forward_scalar"]
    lap_cp_fd = (f_cp(p_cp, pt_c + dx_c) + f_cp(p_cp, pt_c - dx_c) + f_cp(p_cp, pt_c + dy_c) + f_cp(p_cp, pt_c - dy_c) - 4.0 * f_cp(p_cp, pt_c)) / (eps_c ** 2)
    cp_lap_err = float(jnp.abs(lap_cp_ad - lap_cp_fd))
    assert cp_lap_err < 1e-6, f"CouplingNet Laplacian FD mismatch: {cp_lap_err}"
    cp_l, cp_g = jax.value_and_grad(lambda p: ops_cp["energy_bc_loss"](p, xi_b, xb_b))(p_cp)
    assert bool(jnp.isfinite(cp_l) and all(jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(cp_g)))
    res["coupling_net_h8_lap_fd_err"] = cp_lap_err

    print("V4_VERIFY_OK", json.dumps(res, indent=2))
    return res


# ---------------------------------------------------------------------------
# CLI Experiment Runner
# ---------------------------------------------------------------------------

def run_one(args):
    if args.verify_only:
        run_v4_verification()
        return

    os.makedirs(args.output_dir, exist_ok=True)
    seed = int(args.seed)
    n_hidden = int(args.n_hidden) if args.n_hidden is not None else 2 * int(args.n_blocks)
    dim = 3 if args.problem in ("ball_3d", "cube_3d") else 2
    rng_key = jax.random.PRNGKey(seed)
    ik, sk_sfli, pk, tk, ek1, ek2, bk = jax.random.split(rng_key, 7)

    params = {
        "problem": args.problem,
        "arch": args.arch,
        "radius": 1.0,
        "d": dim,
        "dd": 1,
        "bodyBatch": int(args.body_batch),
        "bdryBatch": int(args.bdry_batch),
        "lr": float(args.lr),
        "preLr": float(args.pre_lr),
        "width": int(args.width),
        "nBlocks": int(args.n_blocks),
        "nHidden": n_hidden,
        "activation": args.activation,
        "numQuad": int(args.num_quad),
        "beta1": float(args.beta1),
        "beta2": float(args.beta2),
        "penalty": float(args.beta1) if "hard" not in args.problem else 0.0,
        "writeStep": int(args.write_step),
        "preStep": int(args.prestep),
        "trainStep": int(args.train_step),
    }

    act_fn = get_act_ext(args.activation)
    ops = make_v4_ops(
        args.problem, args.arch, act_fn,
        beta1=float(args.beta1), beta2=float(args.beta2),
        init_mode=args.init_mode,
        antithetic_rqmc=bool(args.antithetic_rqmc),
    )

    if args.init_ckpt and os.path.exists(args.init_ckpt):
        net_params = load_params(args.init_ckpt)
        pre_sec = 0.0
        rank_probe_pts = ops["samp_int_rq"](jax.random.PRNGKey(seed + 13), 512)
        l1_init = jax.vmap(lambda x: act_fn(x @ net_params["linearIn"]["w"] + net_params["linearIn"]["b"]))(rank_probe_pts)
        init_l1_rank = compute_effective_rank(l1_init, tol=1e-2)
        vmon = GpuMemoryMonitor(interval=0.5).start()
    else:
        net_params = init_v4_params(ik, args.arch, params, init_mode=args.init_mode, lpinns_gamma=float(args.lpinns_gamma))
        net_params = apply_first_layer_init(
            net_params, sk_sfli, ops["samp_int_rq"], args.arch, int(args.width),
            init_mode=args.init_mode, w_scale=float(args.w_scale), lpinns_gamma=float(args.lpinns_gamma),
        )
        rank_probe_pts = ops["samp_int_rq"](jax.random.PRNGKey(seed + 13), 512)
        l1_init = jax.vmap(lambda x: act_fn(x @ net_params["linearIn"]["w"] + net_params["linearIn"]["b"]))(rank_probe_pts)
        init_l1_rank = compute_effective_rank(l1_init, tol=1e-2)

        vmon = GpuMemoryMonitor(interval=0.5).start()
        t0 = time.time()
        net_params = unified_v4_pretrain(
            ops, net_params, pk, params,
            os.path.join(args.output_dir, "pretrain_lossData_spring_qmc_v4.txt"),
        )
        pre_sec = time.time() - t0
        save_params(net_params, os.path.join(args.output_dir, "pretrained_spring_qmc_v4.pkl"))

    # Default problem-specific stability settings unless explicitly overridden
    probe_always = bool(args.probe_always) or (args.problem in ("annulus_stiff", "annulus_clamped", "clamped_disk_hard", "clamped_square_hard"))
    damp_min = float(args.damp_min) if args.damp_min is not None else (1e-3 if "hard" in args.problem else 1e-5)
    max_step_norm = float(args.max_step_norm) if args.max_step_norm is not None else (1.0 if "hard" in args.problem else 5.0)

    # Parse optional Functional Variational ALM (F-ALM) or penalty homotopy schedule
    b2_ratio = float(args.beta2) / max(float(args.beta1), 1e-12) if float(args.beta1) > 0 else 0.0
    is_alm = int(args.alm_stages) > 0
    if is_alm:
        n_alm = int(args.alm_stages)
        if args.alm_betas:
            h_betas = [float(x) for x in args.alm_betas.split(",") if x.strip()]
        else:
            h_betas = [float(args.beta1)] * n_alm
        if args.alm_steps:
            h_steps = [int(x) for x in args.alm_steps.split(",") if x.strip()]
        else:
            h_steps = [int(args.train_step)] * len(h_betas)
        assert len(h_betas) == len(h_steps) == n_alm
    elif args.homotopy_betas:
        h_betas = [float(x) for x in args.homotopy_betas.split(",") if x.strip()]
        if args.homotopy_steps:
            h_steps = [int(x) for x in args.homotopy_steps.split(",") if x.strip()]
        else:
            h_steps = [int(args.train_step)] * len(h_betas)
        assert len(h_betas) == len(h_steps) and len(h_betas) >= 1
    else:
        h_betas = [float(args.beta1)]
        h_steps = [int(args.train_step)]

    tvmon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    cur_params = net_params
    dual_snaps = []
    stage_snaps_eval = []
    n_stages = len(h_betas)
    ops_s = ops
    for st_i, (b1_s, st_steps) in enumerate(zip(h_betas, h_steps)):
        b2_s = b1_s * b2_ratio
        is_last_stage = (st_i == n_stages - 1)
        ops_s = make_v4_ops(
            args.problem, args.arch, act_fn,
            beta1=b1_s, beta2=b2_s,
            init_mode=args.init_mode,
            antithetic_rqmc=bool(args.antithetic_rqmc),
            dual_snaps=tuple(dual_snaps) if dual_snaps else None,
        )
        prefix = "alm" if is_alm else "homotopy"
        stage_dir = args.output_dir if is_last_stage else os.path.join(args.output_dir, f"{prefix}_stage{st_i}")
        os.makedirs(stage_dir, exist_ok=True)
        stage_params = {**params, "beta1": b1_s, "beta2": b2_s, "penalty": b1_s if "hard" not in args.problem else 0.0, "trainStep": int(st_steps)}
        tk_s = jax.random.fold_in(tk, 100 + st_i)
        if is_alm:
            stage_lbfgs = int(args.lbfgs_polish) if (is_last_stage and int(args.lbfgs_polish) > 0) else int(args.alm_lbfgs_per_stage)
        else:
            stage_lbfgs = int(args.lbfgs_polish) if is_last_stage else 0
        best_s, last_s = train_spring_v4(
            ops_s, cur_params, tk_s, stage_params, stage_dir,
            probe_always=probe_always,
            damp_min=damp_min,
            max_step_norm=max_step_norm,
            varpro_tau=float(args.varpro_tau),
            nystrom_rank=int(args.nystrom_rank),
            engd_ni_override=int(args.engd_ni),
            engd_nb_override=int(args.engd_nb),
            chunk_size_override=int(args.chunk_size),
            lbfgs_polish=stage_lbfgs,
            lbfgs_ni=int(args.lbfgs_ni),
            lbfgs_nb=int(args.lbfgs_nb),
            lbfgs_stages=int(args.lbfgs_stages),
            lbfgs_maxcor=int(args.lbfgs_maxcor),
            lbfgs_resample_every=int(args.lbfgs_resample_every),
            return_last_also=True,
        )
        if is_alm:
            stage_snaps_eval.append((st_i, b1_s, b2_s, best_s, last_s))
            dual_snaps.append((float(args.alm_eta) * b1_s, float(args.alm_eta) * b2_s, last_s))
            cur_params = last_s
        else:
            cur_params = best_s
        if not is_last_stage:
            print(f"[{prefix}] finished stage {st_i+1}/{n_stages}: beta1={b1_s:.1e}, beta2={b2_s:.1e}, steps={st_steps}")

    ops = ops_s
    best_params = best_s
    last_params_stage1 = last_s
    stage1_sec = time.time() - t1

    # Optional Stage-2 Variational Boosting: u(x) = u0(x) + delta_u(x)
    boost_sec = 0.0
    boost_best_params = None
    boost_last_params = None
    boost_ops = None
    if int(args.boost_steps) > 0:
        t_b0 = time.time()
        b_arch = args.boost_arch or "plain_mlp"
        b_imode = args.boost_init_mode or args.init_mode
        b_width = int(args.boost_width)
        b_nh = int(args.boost_nhidden)
        b_nb = max(1, b_nh // 2)
        boost_ops = make_boosted_ops(ops, best_params, b_arch, act_fn, delta_init_mode=b_imode)
        b_cfg = {**params, "arch": b_arch, "width": b_width, "nBlocks": b_nb, "nHidden": b_nh, "trainStep": int(args.boost_steps)}
        bk1, bk2, bk3 = jax.random.split(bk, 3)
        delta_p = init_v4_params(bk1, b_arch, b_cfg, init_mode=b_imode, lpinns_gamma=float(args.lpinns_gamma))
        delta_p = apply_first_layer_init(delta_p, bk2, ops["samp_int_rq"], b_arch, b_width, init_mode=b_imode, w_scale=float(args.w_scale), lpinns_gamma=float(args.lpinns_gamma))
        # Exact zero-residual starting point u0 + 0 = u0
        delta_p = {**delta_p, "linearOut": {"w": jnp.zeros_like(delta_p["linearOut"]["w"]), "b": jnp.zeros_like(delta_p["linearOut"]["b"])}}
        boost_dir = os.path.join(args.output_dir, "boost_stage")
        os.makedirs(boost_dir, exist_ok=True)
        boost_best_params, boost_last_params = train_spring_v4(
            boost_ops, delta_p, bk3, b_cfg, boost_dir,
            probe_always=probe_always,
            damp_min=damp_min,
            max_step_norm=max_step_norm,
            varpro_tau=float(args.varpro_tau),
            nystrom_rank=int(args.nystrom_rank),
            engd_ni_override=int(args.engd_ni),
            engd_nb_override=int(args.engd_nb),
            chunk_size_override=int(args.chunk_size),
            lbfgs_polish=int(args.boost_lbfgs),
            lbfgs_ni=int(args.boost_lbfgs_ni),
            lbfgs_nb=int(args.lbfgs_nb),
            lbfgs_stages=int(args.lbfgs_stages),
            lbfgs_maxcor=int(args.lbfgs_maxcor),
            lbfgs_resample_every=int(args.lbfgs_resample_every),
            return_last_also=True,
        )
        boost_sec = time.time() - t_b0

    train_sec = stage1_sec + boost_sec
    train_vram = float(tvmon.stop())

    eval_err, eval_bc = make_v4_eval_fns(ops)
    nq = int(params["numQuad"])
    test_pts = ops["samp_int_iid"](ek1, nq)
    test_bd = ops["samp_bd_iid"](ek2, min(nq, 10000))

    err_stage1 = float(eval_err(best_params, test_pts))
    bu_s1, bdn_s1 = (float(v) for v in eval_bc(best_params, test_bd))
    err_last_s1 = float(eval_err(last_params_stage1, test_pts))

    if boost_ops is not None and boost_best_params is not None:
        b_eval_err, b_eval_bc = make_v4_eval_fns(boost_ops)
        err = float(b_eval_err(boost_best_params, test_pts))
        bu, bdn = (float(v) for v in b_eval_bc(boost_best_params, test_bd))
        err_last = float(b_eval_err(boost_last_params, test_pts))
        bu_last, bdn_last = (float(v) for v in b_eval_bc(boost_last_params, test_bd))
        eval_target_ops, eval_target_best, eval_target_last = boost_ops, boost_best_params, boost_last_params
    else:
        err, bu, bdn = err_stage1, bu_s1, bdn_s1
        err_last = err_last_s1
        bu_last, bdn_last = (float(v) for v in eval_bc(last_params_stage1, test_bd))
        eval_target_ops, eval_target_best, eval_target_last = ops, best_params, last_params_stage1
        b_eval_err = eval_err

    v4_bp = os.path.join(args.output_dir, "v4_best_model_spring_qmc_v4.pkl")
    err_v4_prepolish = float(eval_err(load_params(v4_bp), test_pts)) if os.path.exists(v4_bp) else err_stage1

    ep = os.path.join(args.output_dir, "ema_model_spring_qmc_v4.pkl")
    ema_params = load_params(ep) if os.path.exists(ep) else None
    ema_err = float(eval_err(ema_params, test_pts)) if ema_params is not None else None

    # Held-out-probe post-hoc SVD-LLS sweep (strictly zero test-set leakage)
    sk1, sk2, pk1, pk2 = jax.random.split(jax.random.PRNGKey(seed + 99991), 4)
    solve_ni = 16384 if (args.problem == "disk_navier" and n_hidden <= 6) else 8192
    solve_nb = 4096 if ops["form"] != "hard_clamped" else 0
    solve_xi = ops["samp_int_rq"](sk1, solve_ni)
    solve_xb = None if solve_nb == 0 else ops["samp_bd_rq"](sk2, solve_nb)
    probe_xi = ops["samp_int_rq"](pk1, 4096)
    probe_xb = None if solve_nb == 0 else ops["samp_bd_rq"](pk2, 2048)

    svd_best_p, svd_best_info = solve_svd_lls_sweep(eval_target_ops, eval_target_best, solve_xi, solve_xb, probe_xi, probe_xb)
    svd_last_p, svd_last_info = solve_svd_lls_sweep(eval_target_ops, eval_target_last, solve_xi, solve_xb, probe_xi, probe_xb)
    svd_err_best = float(b_eval_err(svd_best_p, test_pts))
    svd_err_last = float(b_eval_err(svd_last_p, test_pts))
    if svd_best_info["improved"]:
        save_params(svd_best_p, os.path.join(args.output_dir, "svd_lls_best_model_spring_qmc_v4.pkl"))

    strong_err_best, strong_info_best = None, None
    if ops["form"] == "hard_clamped":
        ss_k1, ss_k2 = jax.random.split(jax.random.PRNGKey(seed + 88881), 2)
        ss_xi = ops["samp_int_rq"](ss_k1, 2048)
        ss_pxi = ops["samp_int_rq"](ss_k2, 1024)
        strong_p, strong_info_best = solve_strong_biharmonic_svd_sweep(ops, best_params, ss_xi, ss_pxi, weight_mode=args.strong_weight)
        strong_err_best = float(eval_err(strong_p, test_pts))
        if strong_info_best["improved"]:
            save_params(strong_p, os.path.join(args.output_dir, "strong_svd_best_model_spring_qmc_v4.pkl"))

    peak_vram = float(vmon.stop())
    peak_ram = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    loss_txt = os.path.join(args.output_dir, "lossData_spring_qmc_v4.txt")
    bve, fl = summarize_loss_file(loss_txt)

    alm_stage_history = None
    if stage_snaps_eval:
        alm_stage_history = []
        for st_i, b1_s, b2_s, b_p_s, l_p_s in stage_snaps_eval:
            e_sb = float(eval_err(b_p_s, test_pts))
            e_sl = float(eval_err(l_p_s, test_pts))
            bu_sl, bdn_sl = (float(v) for v in eval_bc(l_p_s, test_bd))
            alm_stage_history.append({
                "stage": int(st_i),
                "beta1": float(b1_s),
                "beta2": float(b2_s),
                "test_error_best": e_sb,
                "test_error_last": e_sl,
                "test_bdry_loss_last": bu_sl,
                "test_bdry_dn_loss_last": bdn_sl,
            })

    pirate_alphas = (
        [float(blk["alpha"][0]) for blk in best_params["blocks"]]
        if args.arch == "piratenet" else None
    )

    tag = args.tag or f"{args.problem}_{args.arch}_{args.init_mode}_s{seed}"
    tot_steps = sum(h_steps) + int(args.boost_steps)
    metrics = {
        "round": args.round_name,
        "pde": args.problem,
        "arch": args.arch,
        "init_mode": args.init_mode,
        "w_scale": float(args.w_scale),
        "tag": tag,
        "kind": "spring_qmc_v4",
        "seed": seed,
        "width": int(args.width),
        "n_blocks": int(args.n_blocks),
        "n_hidden": n_hidden,
        "penalty": float(ops["beta1"]) if "hard" not in args.problem else 0.0,
        "beta1": float(ops["beta1"]),
        "beta2": float(ops["beta2"]),
        "hard_bc": ("hard" in args.problem),
        "probe_always": probe_always,
        "damp_min": damp_min,
        "max_step_norm": max_step_norm,
        "nystrom_rank": int(args.nystrom_rank),
        "antithetic_rqmc": bool(args.antithetic_rqmc),
        "homotopy_betas": h_betas if (not is_alm and args.homotopy_betas) else None,
        "homotopy_steps": h_steps if (not is_alm and args.homotopy_betas) else None,
        "alm_stages": int(args.alm_stages),
        "alm_eta": float(args.alm_eta) if is_alm else None,
        "alm_betas": h_betas if is_alm else None,
        "alm_steps": h_steps if is_alm else None,
        "alm_stage_history": alm_stage_history,
        "boost_steps": int(args.boost_steps),
        "boost_width": int(args.boost_width) if int(args.boost_steps) > 0 else 0,
        "boost_stage1_error": err_stage1 if int(args.boost_steps) > 0 else None,
        "lbfgs_polish": int(args.lbfgs_polish),
        "lbfgs_ni": int(args.lbfgs_ni),
        "lbfgs_nb": int(args.lbfgs_nb),
        "lbfgs_stages": int(args.lbfgs_stages),
        "lbfgs_resample_every": int(args.lbfgs_resample_every),
        "init_l1_eff_rank": init_l1_rank,
        "pirate_alphas": pirate_alphas,
        "train_steps": int(tot_steps),
        "pretrain_sec": float(pre_sec),
        "train_sec": float(train_sec),
        "ms_per_step": 1000.0 * float(train_sec) / max(1, int(tot_steps)),
        "test_error": err,
        "test_error_v4_prepolish": err_v4_prepolish,
        "ln_test_error": math.log(max(err, 1e-15)),
        "best_val_error": float(bve) if bve is not None else None,
        "test_bdry_loss": bu,
        "test_bdry_dn_loss": bdn,
        "test_error_last": err_last,
        "test_bdry_loss_last": bu_last,
        "test_bdry_dn_loss_last": bdn_last,
        "ema_test_error": ema_err,
        "final_loss": float(fl) if fl is not None else None,
        "svd_lls_test_error_best": svd_err_best,
        "svd_lls_test_error_last": svd_err_last,
        "svd_lls_info_best": svd_best_info,
        "svd_lls_info_last": svd_last_info,
        "strong_svd_test_error_best": strong_err_best,
        "strong_svd_info_best": strong_info_best,
        "peak_vram_mib": peak_vram,
        "train_peak_vram_mib": train_vram,
        "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(args.output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)

    ss_str = f" | StrongSVD={strong_err_best:.6e}" if strong_err_best is not None else ""
    bs_str = f" | Stage1={err_stage1:.6e}" if int(args.boost_steps) > 0 else ""
    print(
        f"[{tag}] TestErr={err:.6e} | Last={err_last:.6e}{bs_str} | SVD_LLS={svd_err_best:.6e}{ss_str} "
        f"(tau={svd_best_info['best_tau']}, rank={svd_best_info['rank_kept']}/{svd_best_info['full_rank']}) | "
        f"Time={train_sec:.2f}s | VRAM={peak_vram:.1f}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify-only", action="store_true")
    p.add_argument(
        "--problem",
        choices=["disk_navier", "square_multiscale", "annulus_stiff", "annulus_clamped", "clamped_disk_hard", "clamped_square_hard", "ball_3d", "cube_3d"],
        default="disk_navier",
    )
    p.add_argument("--arch", choices=["plain_mlp", "resnet", "scaled_resnet", "piratenet", "coupling_net"], default="plain_mlp")
    p.add_argument("--init-mode", choices=["xavier", "sfli", "lpinns", "fan"], default="sfli")
    p.add_argument("--w-scale", type=float, default=1.0)
    p.add_argument("--lpinns-gamma", type=float, default=2.5)
    p.add_argument("--tag", default=None)
    p.add_argument("--output-dir", default=".")
    p.add_argument("--round-name", default="round21_sota_v4")
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--activation", default="tanh")
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--pre-lr", type=float, default=0.01)
    p.add_argument("--beta1", type=float, default=10000.0)
    p.add_argument("--beta2", type=float, default=0.0)
    p.add_argument("--homotopy-betas", default=None)
    p.add_argument("--homotopy-steps", default=None)
    p.add_argument("--alm-stages", type=int, default=0)
    p.add_argument("--alm-betas", default=None)
    p.add_argument("--alm-steps", default=None)
    p.add_argument("--alm-eta", type=float, default=1.0)
    p.add_argument("--alm-lbfgs-per-stage", type=int, default=500)
    p.add_argument("--prestep", type=int, default=2000)
    p.add_argument("--train-step", type=int, default=2000)
    p.add_argument("--write-step", type=int, default=50)
    p.add_argument("--body-batch", type=int, default=1024)
    p.add_argument("--bdry-batch", type=int, default=1024)
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--n-hidden", type=int, default=None)
    p.add_argument("--num-quad", type=int, default=40000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--probe-always", type=int, default=0)
    p.add_argument("--damp-min", type=float, default=None)
    p.add_argument("--max-step-norm", type=float, default=None)
    p.add_argument("--varpro-tau", type=float, default=1e-10)
    p.add_argument("--nystrom-rank", type=int, default=0)
    p.add_argument("--engd-ni", type=int, default=0)
    p.add_argument("--engd-nb", type=int, default=0)
    p.add_argument("--chunk-size", type=int, default=0)
    p.add_argument("--antithetic-rqmc", type=int, default=0)
    p.add_argument("--lbfgs-polish", type=int, default=0)
    p.add_argument("--lbfgs-ni", type=int, default=8192)
    p.add_argument("--lbfgs-nb", type=int, default=2048)
    p.add_argument("--lbfgs-stages", type=int, default=1)
    p.add_argument("--lbfgs-maxcor", type=int, default=50)
    p.add_argument("--lbfgs-resample-every", type=int, default=0)
    p.add_argument("--strong-weight", choices=["uniform", "dist"], default="uniform")
    p.add_argument("--boost-steps", type=int, default=0)
    p.add_argument("--boost-width", type=int, default=16)
    p.add_argument("--boost-nhidden", type=int, default=4)
    p.add_argument("--boost-arch", default=None)
    p.add_argument("--boost-init-mode", default=None)
    p.add_argument("--boost-lbfgs", type=int, default=0)
    p.add_argument("--boost-lbfgs-ni", type=int, default=16384)
    run_one(p.parse_args())


if __name__ == "__main__":
    main()
