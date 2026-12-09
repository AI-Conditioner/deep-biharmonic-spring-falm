"""Reproducibility & pure-JAX AST verification script for deep-biharmonic-spring-falm."""

import ast
import json
import os
import py_compile
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(REPO_ROOT, "src")
DATA_DIR = os.path.join(REPO_ROOT, "data")


def check_src_compile_and_ast():
    forbidden = {"numpy", "scipy", "torch"}
    py_files = sorted(f for f in os.listdir(SRC_DIR) if f.endswith(".py"))
    violations = []
    for fname in py_files:
        fpath = os.path.join(SRC_DIR, fname)
        with open(fpath, "r", encoding="utf-8") as fh:
            source = fh.read()
        tree = ast.parse(source, filename=fpath)
        compile(tree, fpath, "exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        violations.append((fname, top))
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    violations.append((fname, top))
    assert not violations, f"Forbidden non-JAX imports found in src/: {violations}"
    return len(py_files)


def check_data_files():
    expected = ["stats_report.json", "curves_for_fig7.json", "path2_summary.json"]
    present = {}
    for name in expected:
        p = os.path.join(DATA_DIR, name)
        assert os.path.isfile(p), f"Missing data file: {p}"
        with open(p, "r", encoding="utf-8") as fh:
            obj = json.load(fh)
        present[name] = len(obj) if isinstance(obj, (dict, list)) else 1
    return present


def check_jax_runtime():
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import optax
    except ImportError as exc:
        return {"installed": False, "error": str(exc)}

    x = jnp.linspace(0.0, 1.0, 8, dtype=jnp.float64)
    val = float(jnp.sum(x ** 2))
    assert x.dtype == jnp.float64
    return {
        "installed": True,
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "optax": getattr(optax, "__version__", "unknown"),
        "devices": [str(d) for d in jax.devices()],
        "float64_smoke_sum": round(val, 6),
    }


def main():
    n_src = check_src_compile_and_ast()
    data_info = check_data_files()
    jax_info = check_jax_runtime()
    print(f"[OK] Compiled and AST-audited {n_src} pure-JAX files in src/ (zero numpy/scipy/torch).")
    print(f"[OK] Verified offline summary JSONs in data/: {data_info}")
    if jax_info["installed"]:
        print(f"[OK] Runtime check passed: {jax_info}")
    else:
        print(f"[WARN] JAX runtime not installed in active interpreter ({jax_info['error']}). "
              "See environment.yml or requirements-modern-jax.txt.")


if __name__ == "__main__":
    main()
