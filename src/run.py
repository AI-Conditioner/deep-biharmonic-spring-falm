"""Unified CLI and multi-GPU / Slurm launcher for JAX 2D Biharmonic Deep Ritz experiments."""

import argparse
import contextlib
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import threading
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
jax.config.update("jax_enable_x64", True)

from config import DEFAULTS as CFG
from pde_core import evaluate, evaluate_boundary, init_ritz_params, preTrain
from trainers import TRAINERS

ALL_KINDS = list(TRAINERS.keys())


def detect_gpu_ids() -> list:
    """Detect visible GPU IDs without initializing a parent XLA/CUDA context."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        devs = [d.strip() for d in vis.split(",") if d.strip() and d.strip() != "-1"]
        if devs:
            return devs
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], stderr=subprocess.DEVNULL, text=True)
        lines = [line for line in out.splitlines() if line.strip()]
        if lines:
            return [str(i) for i in range(len(lines))]
    except Exception:
        pass
    return ["0"]


def detect_gpu_count() -> int:
    """Detect visible GPU count without initializing a parent XLA/CUDA context."""
    return len(detect_gpu_ids())


def build_params(args: argparse.Namespace) -> dict:
    n_blocks = int(args.n_blocks if args.n_blocks is not None else CFG.get("nBlocks", 3))
    return {
        "radius": float(args.radius if args.radius is not None else CFG.get("radius", 1.0)),
        "d": 2,
        "dd": 1,
        "bodyBatch": int(args.body_batch if args.body_batch is not None else CFG.get("bodyBatch", 1024)),
        "bdryBatch": int(args.bdry_batch if args.bdry_batch is not None else CFG.get("bdryBatch", 1024)),
        "optimizer": str(args.optimizer or CFG.get("optimizer", "adam")),
        "lr": float(args.lr if args.lr is not None else CFG.get("lr", 0.01)),
        "preLr": float(args.pre_lr if args.pre_lr is not None else CFG.get("preLr", 0.01)),
        "width": int(args.width if args.width is not None else CFG.get("width", 8)),
        "nBlocks": n_blocks,
        "depth": 2 * n_blocks,
        "activation": str(args.activation or CFG.get("activation", "tanh")),
        "numQuad": int(args.num_quad if args.num_quad is not None else CFG.get("numQuad", 40000)),
        "penalty": float(args.penalty if args.penalty is not None else CFG.get("penalty", 500)),
        "writeStep": int(args.write_step if args.write_step is not None else CFG.get("writeStep", 100)),
        "sampleStep": int(args.sample_step if args.sample_step is not None else CFG.get("sampleStep", 10)),
        "step_size": int(args.step_size if args.step_size is not None else CFG.get("step_size", 5000)),
        "gamma": float(args.gamma if args.gamma is not None else CFG.get("gamma", 0.5)),
        "lr_schedule": str(args.lr_schedule or CFG.get("lr_schedule", "step")),
        "min_lr": float(args.min_lr if args.min_lr is not None else CFG.get("min_lr", 1e-5)),
        "decay": float(args.decay if args.decay is not None else CFG.get("decay", 1e-4)),
        "preStep": int(args.prestep if args.prestep is not None else CFG.get("preStep", 1000)),
        "trainStep": int(args.train_step if args.train_step is not None else CFG.get("trainStep", 20000)),
        "grad_clip": float(args.grad_clip if args.grad_clip is not None else CFG.get("grad_clip", 0.0)),
    }


def build_override_cli_flags(args: argparse.Namespace) -> list:
    """Forward every user-supplied override consistently to child processes or sbatch."""
    flag_map = [
        ("activation", "--activation"),
        ("optimizer", "--optimizer"),
        ("prestep", "--prestep"),
        ("train_step", "--train-step"),
        ("lr", "--lr"),
        ("pre_lr", "--pre-lr"),
        ("width", "--width"),
        ("n_blocks", "--n-blocks"),
        ("penalty", "--penalty"),
        ("body_batch", "--body-batch"),
        ("bdry_batch", "--bdry-batch"),
        ("radius", "--radius"),
        ("step_size", "--step-size"),
        ("gamma", "--gamma"),
        ("lr_schedule", "--lr-schedule"),
        ("min_lr", "--min-lr"),
        ("decay", "--decay"),
        ("num_quad", "--num-quad"),
        ("sample_step", "--sample-step"),
        ("write_step", "--write-step"),
        ("grad_clip", "--grad-clip"),
        ("seed", "--seed"),
    ]
    out = []
    for attr, flag in flag_map:
        val = getattr(args, attr, None)
        if val is not None:
            out.extend([flag, str(val)])
    return out


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            if stream is not None:
                stream.write(data)

    def flush(self):
        for stream in self.streams:
            if stream is not None:
                stream.flush()

    def isatty(self):
        return False


def tee_subprocess_output(proc, log_path: str):
    def _reader():
        with open(log_path, "w", encoding="utf-8") as log_handle:
            for line in proc.stdout or []:
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_handle.write(line)
                    log_handle.flush()

    thread = threading.Thread(target=_reader, daemon=True)
    thread.start()
    return thread


def parse_loss_log(log_path: str):
    steps, losses = [], []
    pattern = re.compile(r"Step\s+(\d+):\s*Loss=([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")
    if not os.path.exists(log_path):
        return steps, losses
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                steps.append(int(m.group(1)))
                losses.append(float(m.group(2)))
    return steps, losses


def parse_loss_data_txt(txt_path: str):
    steps, losses, errors, bdry_losses = [], [], [], []
    if not os.path.exists(txt_path):
        return steps, losses, errors, bdry_losses
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    steps.append(int(float(parts[0])))
                    losses.append(float(parts[1]))
                    errors.append(float(parts[2]))
                    if len(parts) >= 4:
                        bdry_losses.append(float(parts[3]))
                except ValueError:
                    continue
    return steps, losses, errors, bdry_losses


class GpuMemoryMonitor:
    """Poll nvidia-smi in the background to record peak GPU VRAM (MiB) for this PID."""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.pid = str(os.getpid())
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread = None

    def _sample_once(self):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0] == self.pid:
                    try:
                        self.peak_mib = max(self.peak_mib, float(parts[1]))
                    except ValueError:
                        pass
        except Exception:
            pass

    def _run(self):
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval)

    def start(self):
        self._sample_once()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> float:
        self._sample_once()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        return self.peak_mib


def summarize_loss_file(txt_path: str) -> tuple:
    """Return (best_val_error, final_loss) parsed from lossData_<kind>.txt."""
    if not os.path.exists(txt_path):
        return None, None
    best_err = None
    final_loss = None
    with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    loss_val = float(parts[1])
                    err_val = float(parts[2])
                    final_loss = loss_val
                    best_err = err_val if best_err is None else min(best_err, err_val)
                except ValueError:
                    continue
    return best_err, final_loss


def write_metrics_summary(kinds: list, outdir: str):
    """Aggregate metrics_<kind>.json into summary_metrics.md and print table."""
    rows = []
    for k in kinds:
        mpath = os.path.join(outdir, f"metrics_{k}.json")
        if os.path.exists(mpath):
            with open(mpath, "r", encoding="utf-8") as f:
                rows.append(json.load(f))
    if not rows:
        return

    header = (
        "| Strategy | Test Rel L2 Error | ln(Test Err) | Best Val Error | ln(Best Val) | "
        "Test BdryLoss (unpenalized) | Final Loss | Train Time (s) | Pretrain (s) | Peak VRAM (MiB) | Peak RAM (MiB) |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines = [header, sep]
    for r in rows:
        bval = f"{r['best_val_error']:.6e}" if r.get("best_val_error") is not None else "N/A"
        lbval = f"{r['ln_best_val_error']:.4f}" if r.get("ln_best_val_error") is not None else "N/A"
        tbdry = f"{r['test_bdry_loss']:.6e}" if r.get("test_bdry_loss") is not None else "N/A"
        floss = f"{r['final_loss']:.6f}" if r.get("final_loss") is not None else "N/A"
        lines.append(
            f"| {r['kind']} | {r['test_error']:.6e} | {r['ln_test_error']:.4f} | "
            f"{bval} | {lbval} | {tbdry} | {floss} | "
            f"{r['train_sec']:.2f} | {r['pretrain_sec']:.2f} | {r['peak_vram_mib']:.1f} | {r['peak_ram_mib']:.1f} |"
        )
    md = "\n".join(lines) + "\n"
    out_md = os.path.join(outdir, "summary_metrics.md")
    with open(out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    print("\n=== Summary Metrics ===")
    print(md, end="")
    print(f"Saved summary table to {out_md}")


def run_one(kind: str, args: argparse.Namespace, outdir: str):
    raw_seed = args.seed if args.seed is not None else CFG.get("seed", 42)
    seed = (int(time.time() * 1e6) & 0x7FFFFFFF) if int(raw_seed) < 0 else int(raw_seed)
    rng_key = jax.random.PRNGKey(seed)
    init_key, pre_key, train_key, eval_key = jax.random.split(rng_key, 4)
    eval_int_key, eval_bdry_key = jax.random.split(eval_key, 2)

    params = build_params(args)
    net_params = init_ritz_params(init_key, params)
    print(f"[{kind}] Backend devices: {jax.devices()} | Seed: {seed}")

    pre_loss_txt = os.path.join(outdir, f"pretrain_lossData_{kind}.txt")
    loss_txt = os.path.join(outdir, f"lossData_{kind}.txt")

    vram_mon = GpuMemoryMonitor(interval=0.5).start()
    t0 = time.time()
    net_params = preTrain(net_params, pre_key, params, pre_loss_txt)
    pretrain_sec = time.time() - t0
    print(f"[{kind}] Pretrain took {pretrain_sec:.2f}s")

    train_vram_mon = GpuMemoryMonitor(interval=0.5).start()
    t1 = time.time()
    net_params = TRAINERS[kind](net_params, train_key, params, outdir)
    train_sec = time.time() - t1
    train_peak_vram = train_vram_mon.stop()
    print(f"[{kind}] Train took {train_sec:.2f}s")

    err = evaluate(net_params, eval_int_key, params)
    print(f"[{kind}] Test error: {err}")
    bdry_loss = evaluate_boundary(net_params, eval_bdry_key, params)
    print(f"[{kind}] Test boundary (unpenalized): BdryLoss={bdry_loss:.6e}")
    peak_vram = vram_mon.stop()

    peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    best_val_err, final_loss = summarize_loss_file(loss_txt)
    ln_err = math.log(max(err, 1e-15))
    ln_best_val = math.log(max(best_val_err, 1e-15)) if best_val_err is not None else None
    ln_bdry_loss = math.log(max(bdry_loss, 1e-15))
    train_steps = int(params["trainStep"])
    ms_per_step = (1000.0 * train_sec / train_steps) if train_steps > 0 else 0.0

    metrics = {
        "kind": kind,
        "seed": seed,
        "train_steps": train_steps,
        "pretrain_sec": pretrain_sec,
        "train_sec": train_sec,
        "ms_per_step": ms_per_step,
        "test_error": err,
        "ln_test_error": ln_err,
        "best_val_error": best_val_err,
        "ln_best_val_error": ln_best_val,
        "test_bdry_loss": bdry_loss,
        "ln_test_bdry_loss": ln_bdry_loss,
        "final_loss": final_loss,
        "peak_vram_mib": peak_vram,
        "train_peak_vram_mib": train_peak_vram,
        "peak_ram_mib": peak_ram,
    }
    with open(os.path.join(outdir, f"metrics_{kind}.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, indent=2)

    final_loss_str = f"{final_loss:.6f}" if final_loss is not None else "N/A"
    print(
        f"[{kind}] Summary: TestErr={err:.6e} (ln={ln_err:.4f}) | "
        f"BdryLoss={bdry_loss:.6e} | FinalLoss={final_loss_str} | TrainTime={train_sec:.2f}s | "
        f"PeakVRAM={peak_vram:.1f} MiB | PeakRAM={peak_ram:.1f} MiB"
    )

def parse_args():
    p = argparse.ArgumentParser(description="Run JAX DeepRitz biharmonic strategies cleanly")
    p.add_argument("--script", choices=ALL_KINDS + ["all"], default="ad")
    p.add_argument("--activation", choices=["tanh", "relu", "srelu"])
    p.add_argument("--optimizer", choices=["adam", "sgd"])
    p.add_argument("--prestep", type=int)
    p.add_argument("--train-step", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--pre-lr", type=float)
    p.add_argument("--width", type=int)
    p.add_argument("--n-blocks", type=int)
    p.add_argument("--penalty", type=float)
    p.add_argument("--body-batch", type=int)
    p.add_argument("--bdry-batch", type=int)
    p.add_argument("--radius", type=float)
    p.add_argument("--step-size", type=int)
    p.add_argument("--gamma", type=float)
    p.add_argument("--lr-schedule", choices=["step", "cosine"])
    p.add_argument("--min-lr", type=float)
    p.add_argument("--decay", type=float)
    p.add_argument("--num-quad", type=int)
    p.add_argument("--sample-step", type=int)
    p.add_argument("--write-step", type=int)
    p.add_argument("--grad-clip", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--launch-mode", choices=["direct", "local", "slurm"], default="direct")
    p.add_argument("--scripts-list", nargs="+", choices=ALL_KINDS)
    p.add_argument("--gpus", type=int, help="GPUs per node to cycle across (local/slurm)")
    p.add_argument("--nodes", type=int, default=1, help="Number of Slurm nodes to distribute across")
    p.add_argument("--nodelist", type=str, help="Optional Slurm nodelist, e.g. GPU-[1-3]")
    p.add_argument("--output-dir", type=str, help="Output directory for logs, checkpoints, and plots")
    p.add_argument("--submit", action="store_true", help="Submit generated Slurm script with sbatch")
    p.add_argument("--slurm-name", type=str, default="run_deepritz.sbatch")
    p.add_argument("--slurm-partition", type=str, default="gpu")
    p.add_argument("--cpus-per-task", type=int, default=4)
    p.add_argument("--conda-path", type=str, default=os.environ.get("CONDA_PREFIX", os.path.expanduser("~/miniconda3")))
    p.add_argument("--conda-env", type=str, default="drm")
    return p.parse_args()


def main():
    args = parse_args()
    kinds = args.scripts_list if args.scripts_list else (ALL_KINDS if args.script == "all" else [args.script])
    outdir = os.path.abspath(args.output_dir or os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(outdir, exist_ok=True)

    if args.launch_mode == "direct":
        for k in kinds:
            logpath = os.path.join(outdir, f"output_{k}.log")
            with open(logpath, "w", encoding="utf-8") as log_handle:
                with contextlib.redirect_stdout(Tee(sys.stdout, log_handle)), contextlib.redirect_stderr(Tee(sys.stderr, log_handle)):
                    print(f"=== Running {k} (JAX) ===")
                    run_one(k, args, outdir)
        if len(kinds) > 1:
            write_metrics_summary(kinds, outdir)

    elif args.launch_mode == "local":
        gpu_ids = detect_gpu_ids()
        if args.gpus is not None and args.gpus > 0:
            selected_gpus = gpu_ids[:args.gpus]
        else:
            selected_gpus = gpu_ids[:min(len(gpu_ids), len(kinds))]
        if not selected_gpus:
            selected_gpus = ["0"]
        extra_flags = build_override_cli_flags(args)
        procs = []
        try:
            for i, k in enumerate(kinds):
                gpu = selected_gpus[i % len(selected_gpus)]
                logpath = os.path.join(outdir, f"output_{k}_gpu{gpu}.log")
                cmd = [
                    sys.executable, "-u", os.path.abspath(__file__),
                    "--script", k,
                    "--launch-mode", "direct",
                    "--output-dir", outdir,
                ] + extra_flags
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
                env["PYTHONUNBUFFERED"] = "1"
                p = subprocess.Popen(
                    cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, encoding="utf-8",
                )
                thread = tee_subprocess_output(p, logpath)
                procs.append((p, k, logpath, thread))
                print(f"Started {k} on GPU {gpu}, log: {logpath}", flush=True)

            for p, k, logpath, thread in procs:
                rc = p.wait()
                thread.join(timeout=5)
                print(f"Finished {k} (rc={rc}), log at {logpath}", flush=True)

            write_metrics_summary(kinds, outdir)
        except KeyboardInterrupt:
            print("\nInterrupted by user; stopping child processes...", flush=True)
            for p, _, _, _ in procs:
                try:
                    if p and p.poll() is None:
                        p.terminate()
                        p.wait(timeout=5)
                except Exception:
                    pass
            raise SystemExit(130)

    elif args.launch_mode == "slurm":
        nodes = max(1, int(args.nodes))
        gpus_per_node = max(1, min(4, args.gpus if args.gpus is not None else len(kinds)))
        slurm_path = os.path.join(outdir, args.slurm_name)
        extra_flags_str = " ".join(build_override_cli_flags(args))
        run_py = os.path.abspath(__file__)
        kind_log_pairs = []

        with open(slurm_path, "w", encoding="utf-8", newline="\n") as s:
            s.write("#!/bin/bash\n")
            s.write("#SBATCH --job-name=DeepRitz_JAX\n")
            s.write(f"#SBATCH --partition={args.slurm_partition}\n")
            s.write(f"#SBATCH --nodes={nodes}\n")
            if args.nodelist:
                s.write(f"#SBATCH --nodelist={args.nodelist}\n")
            s.write(f"#SBATCH --ntasks-per-node={gpus_per_node}\n")
            s.write(f"#SBATCH --gres=gpu:k80:{gpus_per_node}\n")
            s.write(f"#SBATCH --cpus-per-task={args.cpus_per_task}\n")
            s.write(f"#SBATCH --output={os.path.join(outdir, 'slurm_%j.log')}\n\n")
            s.write("ulimit -u 4096 2>/dev/null || true\n")
            s.write("export OPENBLAS_NUM_THREADS=1\n")
            s.write("export OMP_NUM_THREADS=1\n")
            s.write("export MKL_NUM_THREADS=1\n")
            s.write("export XLA_PYTHON_CLIENT_PREALLOCATE=false\n\n")
            if args.conda_path and args.conda_env:
                s.write(f"source {args.conda_path}/etc/profile.d/conda.sh\n")
                s.write(f"conda activate {args.conda_env}\n\n")

            if nodes == 1:
                s.write('if [ -n "$CUDA_VISIBLE_DEVICES" ]; then\n')
                s.write('  IFS="," read -r -a ALLOC_GPUS <<< "$CUDA_VISIBLE_DEVICES"\n')
                s.write("else\n")
                s.write("  ALLOC_GPUS=(0 1 2 3)\n")
                s.write("fi\n\n")

            for i, k in enumerate(kinds):
                node_idx = (i // gpus_per_node) % nodes
                gpu_idx = i % gpus_per_node
                log_file = os.path.join(outdir, f"output_{k}_n{node_idx}_gpu{gpu_idx}.log")
                kind_log_pairs.append((k, log_file))
                py_cmd = f'python -u "{run_py}" --script {k} --launch-mode direct --output-dir "{outdir}" {extra_flags_str}'.strip()
                if nodes > 1:
                    inner = (
                        'if [ -n "$CUDA_VISIBLE_DEVICES" ]; then IFS="," read -r -a ALLOC_GPUS <<< "$CUDA_VISIBLE_DEVICES"; '
                        'else ALLOC_GPUS=(0 1 2 3); fi; '
                        f'GPU_ID="${{ALLOC_GPUS[$(({gpu_idx} % ${{#ALLOC_GPUS[@]}}))]}}"; '
                        f'CUDA_VISIBLE_DEVICES="$GPU_ID" {py_cmd}'
                    )
                    s.write(f"srun --nodes=1 --ntasks=1 --cpus-per-task={args.cpus_per_task} --relative={node_idx} bash -c '{inner}' > \"{log_file}\" 2>&1 &\n")
                    s.write(f'echo "Started {k} on node#{node_idx} slot {gpu_idx}"\n')
                else:
                    s.write(f'GPU_ID="${{ALLOC_GPUS[$(({gpu_idx} % ${{#ALLOC_GPUS[@]}}))]}}"\n')
                    s.write(f'CUDA_VISIBLE_DEVICES="$GPU_ID" {py_cmd} > "{log_file}" 2>&1 &\n')
                    s.write(f'echo "Started {k} on node#{node_idx} slot {gpu_idx} (GPU $GPU_ID)"\n')
            s.write("wait\n")
            if len(kinds) >= 1:
                s.write("\npython - << 'PLOTEOF'\n")
                s.write("import sys\n")
                s.write(f"sys.path.insert(0, {repr(os.path.dirname(run_py))})\n")
                s.write("from run import write_metrics_summary\n")
                s.write(f"write_metrics_summary({repr(kinds)}, {repr(outdir)})\n")
                s.write("PLOTEOF\n")

        print(f"Wrote SLURM script to {slurm_path}")
        if args.submit:
            sbatch = shutil.which("sbatch")
            if sbatch:
                subprocess.run([sbatch, slurm_path], check=True)
                print("Submitted with sbatch")
            else:
                print("sbatch not found; script written but not submitted")


if __name__ == "__main__":
    main()
