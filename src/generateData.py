"""Uniform disk and circle boundary sampling in JAX (float64)."""

from functools import partial
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


@partial(jax.jit, static_argnums=(2, 3))
def sampleFromDisk(key, r: float, n: int, dtype=jnp.float64):
    """Sample n uniformly distributed points inside a 2D disk of radius r."""
    k1, k2 = jax.random.split(key)
    rad = r * jnp.sqrt(jax.random.uniform(k1, (n,), dtype=dtype))
    theta = jax.random.uniform(k2, (n,), minval=0.0, maxval=2.0 * jnp.pi, dtype=dtype)
    return jnp.stack([rad * jnp.cos(theta), rad * jnp.sin(theta)], axis=1)


@partial(jax.jit, static_argnums=(2, 3))
def sampleFromSurface(key, r: float, n: int, dtype=jnp.float64):
    """Sample n uniformly distributed points on the circle boundary of radius r."""
    samples = jax.random.normal(key, (n, 2), dtype=dtype)
    norm = jnp.linalg.norm(samples, axis=1, keepdims=True)
    return (samples / jnp.maximum(norm, 1e-12)) * r
