"""Shared experiment configuration for deepritz JAX training scripts.

Edit these values to run all training variants with the same controlled defaults.
"""

DEFAULTS = {
    # Model architecture
    "activation": "tanh",
    "width": 8,
    "nBlocks": 3,

    # Data / sampling
    "bodyBatch": 1024,
    "bdryBatch": 1024,
    "radius": 1.0,
    "numQuad": 40000,

    # Optimization
    "optimizer": "adam",
    "lr": 0.01,
    "preLr": 0.01,
    "decay": 1e-4,

    # Loss / training
    "penalty": 2000,
    # Unified step count for all strategies to ensure fair comparison
    "trainStep": 20000,
    "preStep": 2000,

    # Logging / scheduling
    "writeStep": 500,
    "sampleStep": 10,
    "step_size": 5000,
    "gamma": 0.5,

    # Reproducibility
    "seed": 42,
}
