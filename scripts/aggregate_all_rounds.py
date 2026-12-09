"""Aggregate experimental campaign JSON metrics in pure functional JAX.

Reads metrics_*.json across experimental subdirectories while preserving
strict separation across architectures, widths, penalties, and algorithmic variants,
computes paired/unpaired significance tests in pure JAX/math (zero NumPy/SciPy),
extracts training curves, and outputs JSON + human-readable summaries.
"""

import glob
import json
import math
import os
import re
from collections import defaultdict

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP_DIR = os.environ.get("DEEPRITZ_EXP_DIR", os.path.join(_REPO_ROOT, "outputs"))
OUT_DIR = os.environ.get("DEEPRITZ_DATA_DIR", os.path.join(_REPO_ROOT, "data"))
os.makedirs(OUT_DIR, exist_ok=True)


def _jax_betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete Beta function I_x(a, b) via Lentz continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    def _betacf(aa: float, bb: float, xx: float) -> float:
        qab = aa + bb
        qap = aa + 1.0
        qam = aa - 1.0
        c = 1.0
        d = 1.0 - qab * xx / qap
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d
        h = d
        for m in range(1, 200):
            m2 = 2 * m
            aa_num = m * (bb - m) * xx / ((qam + m2) * (aa + m2))
            d = 1.0 + aa_num * d
            c = 1.0 + aa_num / c
            d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
            c = c if abs(c) >= 1e-30 else 1e-30
            h *= d * c
            aa_num = -(aa + m) * (qab + m) * xx / ((aa + m2) * (qap + m2))
            d = 1.0 + aa_num * d
            c = 1.0 + aa_num / c
            d = 1.0 / (d if abs(d) >= 1e-30 else 1e-30)
            c = c if abs(c) >= 1e-30 else 1e-30
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-15:
                break
        return h

    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_pvalue_two_sided(t_stat: float, df: float) -> float:
    if not (math.isfinite(t_stat) and math.isfinite(df) and df > 0.0):
        return float("nan")
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, _jax_betainc(0.5 * df, 0.5, x)))


def _exact_wilcoxon_p(pa: jnp.ndarray, pb: jnp.ndarray):
    """Exact two-sided Wilcoxon signed-rank p-value for small paired samples."""
    diff = pa - pb
    nz = jnp.abs(diff) > 0.0
    vals = jnp.abs(diff[nz])
    n = int(vals.shape[0])
    if n == 0 or n > 14:
        return None
    # Compute average ranks for ties
    abs_list = sorted((float(vals[i]), int(i)) for i in range(n))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs_list[j][0] == abs_list[i][0]:
            j += 1
        avg_r = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[abs_list[k][1]] = avg_r
        i = j
    d_raw = [float(diff[nz][k]) for k in range(n)]
    w_pos = sum(ranks[k] for k in range(n) if d_raw[k] > 0.0)
    w_neg = sum(ranks[k] for k in range(n) if d_raw[k] < 0.0)
    w_obs = min(w_pos, w_neg)
    extreme = 0
    total = 1 << n
    for mask in range(total):
        s_pos = sum(ranks[k] for k in range(n) if (mask >> k) & 1)
        s_neg = 0.5 * n * (n + 1) - s_pos
        if min(s_pos, s_neg) <= w_obs + 1e-12:
            extreme += 1
    return float(extreme / total)


def safe_float(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        return f if math.isfinite(f) else None
    return None


def infer_record_meta(round_name: str, subdir: str, m: dict) -> dict:
    """Normalize schema fields cleanly across rounds 1 through 28b without blending configs."""
    kind = str(m.get("kind") or "unknown")
    BE_KINDS = {
        "fan_alm",
        "gabor_splat",
        "pings_adapt",
        "pou_subdomain",
        "irno_vboost",
        "ifef_alm",
        "autochain_alm",
    }
    pde = m.get("pde")
    if not pde:
        pde = "disk_navier"
    arch = m.get("arch")
    if not arch:
        arch = "resnet" if round_name in {"round1", "round2", "round3", "round4", "round5_p500"} else "plain_mlp"

    width = m.get("width")
    n_blocks = m.get("n_blocks")
    n_hidden = m.get("n_hidden")
    if n_hidden is None and n_blocks is not None:
        n_hidden = 2 * int(n_blocks)
    if width is None and ("w16" in subdir):
        width = 16
    elif width is None and ("w32" in subdir):
        width = 32
    elif width is None and ("d0_" in subdir or "p2k_" in subdir or round_name in {"round1", "round5_p500"}):
        width = 8

    pen = m.get("beta1") if m.get("beta1") is not None else m.get("penalty")
    if pen is None:
        if "p2k" in subdir:
            pen = 2000.0
        elif "p10k" in subdir:
            pen = 10000.0
        elif "p50k" in subdir:
            pen = 50000.0
        elif round_name == "round5_p500":
            pen = 500.0
        else:
            pen = 2000.0
    beta2 = safe_float(m.get("beta2"))
    act = str(m.get("activation") or "tanh").lower()
    seed = int(m.get("seed")) if m.get("seed") is not None else 42
    hard_bc = bool(m.get("hard_bc", False))

    # Disambiguate algorithmic sub-variants inside kind=spring_qmc_v3 / nystrom_spring / ad
    variant = kind
    sub_l = subdir.lower()
    if kind == "spring_qmc_v3":
        if "fullv3" in sub_l:
            variant = "spring_qmc_v3_full"
        elif "nomom" in sub_l:
            variant = "spring_qmc_v3_nomom"
        elif "novp" in sub_l:
            variant = "spring_qmc_v3_novp"
        elif "_rr_" in sub_l or sub_l.endswith("_rr"):
            variant = "spring_qmc_v3_rr"
        elif "_iid_" in sub_l or sub_l.endswith("_iid"):
            variant = "spring_qmc_v3_iid"
        elif re.search(r"_mu(0\d+)", sub_l):
            mu_code = re.search(r"_mu(0\d+)", sub_l).group(1)
            variant = f"spring_qmc_v3_mu{mu_code}"
        elif re.search(r"_ex(\d+)", sub_l):
            ex_n = re.search(r"_ex(\d+)", sub_l).group(1)
            variant = f"spring_qmc_v3_ex{ex_n}"
        elif "exact2048" in sub_l:
            variant = "spring_qmc_v3_ex2048"
        elif re.search(r"_nys(\d+_\d+|\d+)", sub_l):
            nys_tag = re.search(r"_nys(\d+_\d+|\d+)", sub_l).group(1)
            variant = f"spring_qmc_v3_nys{nys_tag}"
        elif pde == "annulus_stiff":
            variant = "spring_qmc_v3_probe_always"
    elif kind == "spring_qmc_v4":
        init_mode = str(m.get("init_mode") or "sfli").lower()
        ws = safe_float(m.get("w_scale"))
        ws_tag = f"_ws{ws:g}" if (ws is not None and abs(ws - 1.0) > 1e-6) else ""
        hb = m.get("homotopy_betas") or []
        homo_tag = f"_homo{'_'.join(str(int(round(float(x) / 1000.0))) + 'k' for x in hb)}" if hb else ""
        alm_n = int(m.get("alm_stages") or 0)
        ab = m.get("alm_betas") or []
        alm_tag = f"_alm{alm_n}_{'_'.join(str(int(round(float(x) / 1000.0))) + 'k' for x in ab)}" if alm_n > 0 else ""
        ny = int(m.get("nystrom_rank") or 0)
        ny_tag = f"_nys{ny}" if ny > 0 else ""
        anti_tag = "_anti" if m.get("antithetic_rqmc") else ""
        pa_tag = "_pa" if (pde == "square_multiscale" and m.get("probe_always")) else ""
        st_val = int(m.get("train_steps") or 2000)
        st_tag = f"_st{st_val}" if (
            (pde == "annulus_stiff" and st_val != 2000 and alm_n == 0)
            or (pde in ("ball_3d", "cube_3d") and st_val != 1800)
        ) else ""
        bs_val = int(m.get("boost_steps") or 0)
        bs_tag = f"_boost{bs_val}" if bs_val > 0 else ""
        lbf = int(m.get("lbfgs_polish") or 0)
        lbf_st = int(m.get("lbfgs_stages") or 1)
        lbf_tag = (f"_lbf{lbf}x{lbf_st}" if lbf_st > 1 else f"_lbf{lbf}") if lbf > 0 else ""
        rs_val = int(m.get("lbfgs_resample_every") or 0)
        rs_tag = f"_rs{rs_val}" if rs_val > 0 else ""
        variant = f"spring_qmc_v4_{init_mode}{ws_tag}{homo_tag}{alm_tag}{ny_tag}{anti_tag}{pa_tag}{st_tag}{bs_tag}{lbf_tag}{rs_tag}"
    elif kind in BE_KINDS:
        init_mode = str(m.get("init_mode") or "balanced").lower()
        qm = str(m.get("quad_mode") or "none").lower()
        ni = int(m.get("solve_ni") or 8192)
        wk_f = safe_float(m.get("weak_weight"))
        sk_f = safe_float(m.get("sw_weight"))
        wk_s = "none" if wk_f is None else f"{wk_f:g}"
        sk_s = "none" if sk_f is None else f"{sk_f:g}"
        sni = int(m.get("strong_ni") or 0)
        bs = int(m.get("boost_stages") or 1)
        extra = m.get("extra") or {}
        ns_tag = f"_ns{int(extra['pou_n_sub'])}" if (kind == "pou_subdomain" and extra.get("pou_n_sub") is not None) else ""
        rp_tag = ""
        if kind == "pings_adapt" and init_mode != "uniform":
            rp_val = safe_float(m.get("res_power"))
            if rp_val is None:
                m_rp = re.search(r"rp_ping_[a-z0-9]+_(\d+(?:\.\d+)?)(?:_s\d+)?$", sub_l)
                rp_val = float(m_rp.group(1)) if m_rp else 1.5
            rp_tag = f"_rp{rp_val:g}"
        cyc_tag = ""
        if kind in {"ifef_alm", "autochain_alm"} and "ifef_history" in extra:
            cyc_tag = f"_c{max(0, len(extra['ifef_history']) - 1)}"
        if n_hidden is None:
            n_hidden = 0
        variant = f"{kind}_{init_mode}_{qm}_ni{ni}_wk{wk_s}_sk{sk_s}_sni{sni}_b{bs}{ns_tag}{rp_tag}{cyc_tag}"
    elif kind == "frozen_alm":
        init_mode = str(m.get("init_mode") or "sfli").lower()
        variant = f"frozen_alm_{init_mode}"
    elif kind == "nystrom_spring":
        m_ny = re.search(r"_nys(\d+)", sub_l)
        rank_str = m_ny.group(1) if m_ny else str(m.get("nystrom_rank") or "256")
        variant = f"nystrom_spring_r{rank_str}"
    elif kind == "ad" and round_name in {"round1", "round2", "round3", "round4", "round5_p500", "round6_mlp"}:
        if "gc0" in sub_l or "ad_d0" in kind:
            variant = "ad_gc0"
        elif "gc10" in sub_l:
            variant = "ad_gc10"
        elif "gc1" in sub_l:
            variant = "ad_gc1"

    decay = safe_float(m.get("decay"))
    if round_name == "round1" and kind == "ad" and "d0_gc0" in sub_l:
        variant = "ad_d0_gc0"

    b2_str = f"_b2_{int(round(beta2))}" if (beta2 is not None and beta2 > 0) else ""
    canon_id = f"{pde}::{arch}::{variant}::w{width}_h{n_hidden}::act={act}::pen={int(round(pen))}{b2_str}"

    return {
        "round": round_name,
        "subdir": subdir,
        "canon_id": canon_id,
        "pde": pde,
        "arch": arch,
        "kind": kind,
        "variant": variant,
        "width": int(width) if width is not None else None,
        "n_hidden": int(n_hidden) if n_hidden is not None else None,
        "n_blocks": int(n_blocks) if n_blocks is not None else None,
        "penalty": float(pen),
        "beta2": beta2,
        "hard_bc": hard_bc,
        "activation": act,
        "seed": seed,
        "decay": decay,
        "train_steps": m.get("train_steps"),
        "pretrain_sec": safe_float(m.get("pretrain_sec")),
        "train_sec": safe_float(m.get("train_sec")),
        "ms_per_step": safe_float(m.get("ms_per_step")),
        "test_error": safe_float(m.get("test_error")),
        "best_val_error": safe_float(m.get("best_val_error")),
        "test_error_last": safe_float(m.get("test_error_last")),
        "ema_test_error": safe_float(m.get("ema_test_error")),
        "test_bdry_loss": safe_float(m.get("test_bdry_loss")),
        "test_bdry_dn_loss": safe_float(m.get("test_bdry_dn_loss")),
        "final_loss": safe_float(m.get("final_loss")),
        "lls_test_error_best": safe_float(
            m.get("lls_test_error_best")
            if m.get("lls_test_error_best") is not None
            else m.get("svd_lls_test_error_best")
        ),
        "lls_test_error_last": safe_float(
            m.get("lls_test_error_last")
            if m.get("lls_test_error_last") is not None
            else m.get("svd_lls_test_error_last")
        ),
        "lls_cond_best": safe_float(
            m.get("lls_cond_best")
            if m.get("lls_cond_best") is not None
            else (m.get("svd_lls_info_best") or {}).get("cond_M_colnorm")
        ),
        "init_mode": m.get("init_mode"),
        "w_scale": safe_float(m.get("w_scale")),
        "homotopy_betas": m.get("homotopy_betas"),
        "lbfgs_polish": m.get("lbfgs_polish"),
        "test_error_v4_prepolish": safe_float(m.get("test_error_v4_prepolish")),
        "strong_svd_test_error_best": safe_float(m.get("strong_svd_test_error_best")),
        "peak_vram_mib": safe_float(m.get("peak_vram_mib")),
        "train_peak_vram_mib": safe_float(m.get("train_peak_vram_mib")),
    }


def summarize_vals(vals):
    clean = [float(v) for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return None
    arr = jnp.asarray(clean, dtype=jnp.float64)
    q25, q75 = jnp.percentile(arr, jnp.asarray([25.0, 75.0], dtype=jnp.float64))
    return {
        "n": int(arr.size),
        "mean": float(jnp.mean(arr)),
        "std": float(jnp.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(jnp.median(arr)),
        "iqr": float(q75 - q25),
        "min": float(jnp.min(arr)),
        "max": float(jnp.max(arr)),
    }


def paired_or_welch_test(recs_a: list, recs_b: list, label_a: str, label_b: str, field: str = "test_error"):
    map_a = {r["seed"]: r[field] for r in recs_a if r.get(field) is not None}
    map_b = {r["seed"]: r[field] for r in recs_b if r.get(field) is not None}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    va = jnp.asarray([r[field] for r in recs_a if r.get(field) is not None], dtype=jnp.float64)
    vb = jnp.asarray([r[field] for r in recs_b if r.get(field) is not None], dtype=jnp.float64)
    out = {
        "comparison": f"{label_a} vs {label_b}",
        "field": field,
        "n_a": int(va.size),
        "n_b": int(vb.size),
        "mean_a": float(jnp.mean(va)) if va.size > 0 else None,
        "std_a": float(jnp.std(va, ddof=1)) if va.size > 1 else 0.0,
        "mean_b": float(jnp.mean(vb)) if vb.size > 0 else None,
        "std_b": float(jnp.std(vb, ddof=1)) if vb.size > 1 else 0.0,
    }
    if out["mean_a"] and out["mean_b"] and out["mean_a"] > 0:
        out["ratio_b_over_a"] = float(out["mean_b"] / out["mean_a"])
    if va.size >= 2 and vb.size >= 2:
        var_a = float(jnp.var(va, ddof=1)) / float(va.size)
        var_b = float(jnp.var(vb, ddof=1)) / float(vb.size)
        se2 = var_a + var_b
        if se2 > 0.0:
            t_stat = (float(jnp.mean(va)) - float(jnp.mean(vb))) / math.sqrt(se2)
            df = (se2 * se2) / ((var_a * var_a) / (va.size - 1) + (var_b * var_b) / (vb.size - 1))
            p_welch = _t_pvalue_two_sided(t_stat, df)
            out["welch_t"] = float(t_stat) if math.isfinite(t_stat) else None
            out["welch_p"] = float(p_welch) if math.isfinite(p_welch) else None
    if len(common) >= 3:
        pa = jnp.asarray([map_a[s] for s in common], dtype=jnp.float64)
        pb = jnp.asarray([map_b[s] for s in common], dtype=jnp.float64)
        diff = pa - pb
        sd_diff = float(jnp.std(diff, ddof=1))
        if sd_diff > 0.0:
            t_rel = float(jnp.mean(diff)) / (sd_diff / math.sqrt(len(common)))
            p_rel = _t_pvalue_two_sided(t_rel, float(len(common) - 1))
        else:
            t_rel, p_rel = 0.0, 1.0
        out["n_paired"] = len(common)
        out["paired_seeds"] = common
        out["paired_t"] = float(t_rel) if math.isfinite(t_rel) else None
        out["paired_p"] = float(p_rel) if math.isfinite(p_rel) else None
        out["wilcoxon_p"] = _exact_wilcoxon_p(pa, pb)
    return out


def extract_curve(run_dir: str, kind_hint: str, total_steps: int, train_sec: float, max_pts: int = 120):
    candidates = glob.glob(os.path.join(run_dir, f"lossData_{kind_hint}.txt"))
    if not candidates:
        candidates = glob.glob(os.path.join(run_dir, "lossData_*.txt"))
    if not candidates:
        return None
    pts = []
    with open(candidates[0], "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            sp = ln.strip().split()
            if len(sp) >= 3:
                try:
                    st = int(sp[0])
                    lv = float(sp[1])
                    er = float(sp[2])
                    if math.isfinite(er):
                        t_est = (float(st) / max(1, total_steps)) * float(train_sec)
                        pts.append([st, t_est, lv if math.isfinite(lv) else None, er])
                except ValueError:
                    pass
    if len(pts) > max_pts:
        idx = [int(round(float(x))) for x in jnp.linspace(0, len(pts) - 1, max_pts)]
        pts = [pts[i] for i in idx]
    return pts


def main():
    round_dirs = sorted(
        [d for d in glob.glob(os.path.join(EXP_DIR, "round*")) if os.path.isdir(d)],
        key=lambda p: (int(re.search(r"round(\d+)", os.path.basename(p)).group(1)), os.path.basename(p)),
    )

    records = []
    align_diag = None
    round_counts = {}
    mtime_epochs = []

    for rdir in round_dirs:
        rname = os.path.basename(rdir)
        mfs = sorted(glob.glob(os.path.join(rdir, "*", "metrics_*.json")))
        round_counts[rname] = len(mfs)
        for mf in mfs:
            mtime_epochs.append(os.path.getmtime(mf))
            sub = os.path.basename(os.path.dirname(mf))
            try:
                m = json.load(open(mf, "r", encoding="utf-8"))
            except Exception as e:
                print(f"WARN: failed reading {mf}: {e}")
                continue
            if m.get("kind") == "diag_alignment":
                align_diag = m
                continue
            rec = infer_record_meta(rname, sub, m)
            rec["path"] = mf
            records.append(rec)

    # Historical JSON summaries from round1 / round6 (if helpful as metadata)
    extras = {}
    for rel in ["round1/all_round1_lls.json", "round6_mlp/config_ablation_5k.json", "round1/diag/diag_ad_d0.json"]:
        fp = os.path.join(EXP_DIR, rel)
        if os.path.exists(fp):
            extras[rel] = json.load(open(fp, "r", encoding="utf-8"))

    # Group cleanly by canon_id (keeping exact dedup preference if same tag/seed repeated -> keep latest round or list all)
    by_canon = defaultdict(list)
    for rec in records:
        by_canon[rec["canon_id"]].append(rec)

    # Deduplicate same seed inside same canon_id ONLY by keeping latest round (e.g. if rerun in later round)
    # Wait: keep distinct records visible while also storing deduplicated unique-seed stats!
    group_stats = {}
    for cid, recs in sorted(by_canon.items()):
        # Keep unique seeds (latest round wins if same (canon_id, seed) appeared twice)
        by_seed = {}
        for r in sorted(recs, key=lambda x: (int(re.search(r"round(\d+)", x["round"]).group(1)), x["round"])):
            by_seed[r["seed"]] = r
        u_recs = [by_seed[s] for s in sorted(by_seed)]
        s_best = summarize_vals([r["test_error"] for r in u_recs])
        s_last = summarize_vals([r["test_error_last"] for r in u_recs])
        s_ema = summarize_vals([r["ema_test_error"] for r in u_recs])
        s_time = summarize_vals([r["train_sec"] for r in u_recs])
        s_vram = summarize_vals([r["peak_vram_mib"] for r in u_recs])
        s_ms = summarize_vals([r["ms_per_step"] for r in u_recs])
        s_bu = summarize_vals([r["test_bdry_loss"] for r in u_recs])
        group_stats[cid] = {
            "canon_id": cid,
            "pde": u_recs[0]["pde"],
            "arch": u_recs[0]["arch"],
            "variant": u_recs[0]["variant"],
            "kind": u_recs[0]["kind"],
            "width": u_recs[0]["width"],
            "n_hidden": u_recs[0]["n_hidden"],
            "penalty": u_recs[0]["penalty"],
            "beta2": u_recs[0]["beta2"],
            "activation": u_recs[0]["activation"],
            "hard_bc": u_recs[0]["hard_bc"],
            "n_raw": len(recs),
            "n": len(u_recs),
            "seeds": sorted(by_seed.keys()),
            "best": s_best,
            "last": s_last,
            "ema": s_ema,
            "time_sec": s_time,
            "ms_per_step": s_ms,
            "vram_mib": s_vram,
            "bdry_loss": s_bu,
            "per_seed": {
                str(s): {
                    "round": by_seed[s]["round"],
                    "subdir": by_seed[s]["subdir"],
                    "best": by_seed[s]["test_error"],
                    "last": by_seed[s]["test_error_last"],
                    "ema": by_seed[s]["ema_test_error"],
                    "time_sec": by_seed[s]["train_sec"],
                    "ms_per_step": by_seed[s]["ms_per_step"],
                    "vram_mib": by_seed[s]["peak_vram_mib"],
                    "lls_best": by_seed[s]["lls_test_error_best"],
                    "lls_cond": by_seed[s]["lls_cond_best"],
                }
                for s in sorted(by_seed)
            },
        }

    # Build key hypothesis tests cleanly
    def get_u(cid):
        if cid not in group_stats:
            return []
        ps = group_stats[cid]["per_seed"]
        return [{"seed": int(s), "test_error": v["best"], "test_error_last": v["last"], "train_sec": v["time_sec"]} for s, v in ps.items()]

    comparisons = [
        ("disk_p10k_mlp_v3_vs_ritz_v3", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::resnet::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "Plain-MLP v3", "RitzNet v3"),
        ("disk_p10k_mlp_v3_vs_muon", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::muon::w16_h6::act=tanh::pen=10000", "Plain-MLP v3", "Muon"),
        ("disk_p10k_mlp_v3_vs_lbfgs", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::lbfgs::w16_h6::act=tanh::pen=10000", "Plain-MLP v3", "L-BFGS-B"),
        ("disk_p10k_mlp_v3_vs_soap", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::soap::w16_h6::act=tanh::pen=10000", "Plain-MLP v3", "SOAP"),
        ("disk_p10k_mlp_v3_vs_fullv3", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::spring_qmc_v3_full::w16_h6::act=tanh::pen=10000", "Plain-MLP v3", "Full-Network v3"),
        ("disk_p10k_v3_vs_nomom", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::spring_qmc_v3_nomom::w16_h6::act=tanh::pen=10000", "v3 (mu=0.80)", "No Momentum (mu=0)"),
        ("disk_p10k_v3_vs_novp", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::spring_qmc_v3_novp::w16_h6::act=tanh::pen=10000", "v3 (+VarPro)", "No VarPro"),
        ("disk_p10k_v3_vs_rr", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::spring_qmc_v3_rr::w16_h6::act=tanh::pen=10000", "v3 (UCB)", "Round-Robin"),
        ("disk_p10k_v3_vs_iid", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::spring_qmc_v3_iid::w16_h6::act=tanh::pen=10000", "v3 (RQMC)", "IID MC"),
        ("disk_d10_v3_vs_lbfgs", "disk_navier::plain_mlp::spring_qmc_v3::w32_h8::act=tanh::pen=10000", "disk_navier::plain_mlp::lbfgs::w32_h8::act=tanh::pen=10000", "d10 v3", "d10 L-BFGS-B"),
        ("disk_d10_v3_vs_muon", "disk_navier::plain_mlp::spring_qmc_v3::w32_h8::act=tanh::pen=10000", "disk_navier::plain_mlp::muon::w32_h8::act=tanh::pen=10000", "d10 v3", "d10 Muon"),
        ("disk_p50k_v3_last_vs_v1_last", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=50000", "disk_navier::plain_mlp::adp_spring_qmc::w16_h6::act=tanh::pen=50000", "v3 (p50k Last)", "v1 (p50k Last)"),
        ("sq_p10k_v3_vs_muon", "square_navier_multimode::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "square_navier_multimode::plain_mlp::muon::w16_h6::act=tanh::pen=10000", "Sq v3", "Sq Muon"),
        ("b3d_nys256_w24_vs_exact768", "ball_3d::plain_mlp::nystrom_spring_r256::w24_h6::act=tanh::pen=10000", "ball_3d::plain_mlp::spring_qmc_v3::w24_h6::act=tanh::pen=10000", "3D Ball Nys-256 (N=2048)", "3D Ball Exact (N=768)"),
        ("ms_p10k_v3_vs_muon", "square_multiscale::plain_mlp::spring_qmc_v3::w32_h6::act=tanh::pen=10000", "square_multiscale::plain_mlp::muon::w32_h6::act=tanh::pen=10000", "MS 10k v3", "MS 10k Muon"),
        ("ms_p50k_v3_vs_v10k", "square_multiscale::plain_mlp::spring_qmc_v3::w32_h6::act=tanh::pen=50000", "square_multiscale::plain_mlp::spring_qmc_v3::w32_h6::act=tanh::pen=10000", "MS 50k v3", "MS 10k v3"),
        ("c3d_v4_fan_homo_vs_r20", "cube_3d::plain_mlp::spring_qmc_v4_fan_ws2_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000", "cube_3d::plain_mlp::nystrom_spring_r256::w24_h6::act=tanh::pen=10000", "3D Cube v4 FAN+Homo (50k)", "3D Cube R20 Nys-256 (10k)"),
        ("c3d_v4_fan_vs_lpinns", "cube_3d::plain_mlp::spring_qmc_v4_fan_ws2_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000", "cube_3d::plain_mlp::spring_qmc_v4_lpinns_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000", "3D Cube v4 FAN", "3D Cube v4 LPINNs"),
        ("b3d_v4_sfli_homo50k_vs_r20", "ball_3d::plain_mlp::spring_qmc_v4_sfli_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000", "ball_3d::plain_mlp::nystrom_spring_r256::w24_h6::act=tanh::pen=10000", "3D Ball v4 SFLI+Homo (50k)", "3D Ball R20 Nys-256 (10k)"),
        ("ms_w48_lpinns_homo500k_lbf_vs_r21", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_homo50k_500k_nys256_lbf1500x2::w48_h6::act=tanh::pen=500000", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_ws1.5::w32_h6::act=tanh::pen=500000", "MS w48 Homotopy+LBFGS (500k)", "MS w32 Non-Homo (500k)"),
        ("ann_pirate_homo_w32_vs_r21_nohomo", "annulus_stiff::piratenet::spring_qmc_v4_lpinns_homo10k_100k_500k_anti_st2200_lbf4000x2::w32_h6::act=tanh::pen=500000_b2_50000", "annulus_stiff::piratenet::spring_qmc_v4_lpinns_ws1.5_anti_lbf4000x2::w32_h6::act=tanh::pen=500000_b2_50000", "Annulus Pirate+Homo", "Annulus Pirate Non-Homo"),
        ("ann_pirate_homo_vs_mlp_fan_homo", "annulus_stiff::piratenet::spring_qmc_v4_lpinns_homo10k_100k_500k_anti_st2200_lbf4000x2::w32_h6::act=tanh::pen=500000_b2_50000", "annulus_stiff::plain_mlp::spring_qmc_v4_fan_ws2_homo10k_100k_500k_nys256_anti_st2200_lbf2000x2::w32_h6::act=tanh::pen=500000_b2_50000", "Annulus Pirate+LPINNs+Homo", "Annulus MLP+FAN+Homo"),
        ("clsq_fan_lbfgs_vs_r19_v3", "clamped_square_hard::plain_mlp::spring_qmc_v4_fan_ws2.5_lbf1500x2::w16_h6::act=tanh::pen=0", "clamped_square_hard::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=0", "Clamped Sq v4 FAN+LBFGS", "Clamped Sq R19 v3"),
        ("cldk_fan_lbfgs_vs_r21_sfli", "clamped_disk_hard::plain_mlp::spring_qmc_v4_fan_ws2.5_lbf1500x2::w16_h6::act=tanh::pen=0", "clamped_disk_hard::plain_mlp::spring_qmc_v4_sfli_lbf300::w16_h6::act=tanh::pen=0", "Clamped Disk v4 FAN+LBFGS1.5k", "Clamped Disk R21 SFLI+LBFGS300"),
        ("disk_r23_alm_vs_r22_v3", "disk_navier::plain_mlp::spring_qmc_v4_sfli_alm3_10k_10k_10k_lbf800::w16_h6::act=tanh::pen=10000", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "Disk 10k F-ALM (w16)", "Disk 10k v3 (w16)"),
        ("disk_r23_frozen_vs_r22_v3", "disk_navier::plain_mlp::frozen_alm_fan::w256_h0::act=tanh::pen=10000", "disk_navier::plain_mlp::spring_qmc_v3::w16_h6::act=tanh::pen=10000", "Disk 10k Frozen-ALM (FAN w256)", "Disk 10k v3 (w16)"),
        ("b3d_r23_alm_vs_r22_sfli", "ball_3d::plain_mlp::spring_qmc_v4_sfli_alm3_10k_10k_10k_nys256_lbf600::w24_h6::act=tanh::pen=10000", "ball_3d::plain_mlp::spring_qmc_v4_sfli_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000", "3D Ball 10k F-ALM", "3D Ball 50k SFLI+Homo"),
        ("b3d_r23_alm_vs_r20_nys", "ball_3d::plain_mlp::spring_qmc_v4_sfli_alm3_10k_10k_10k_nys256_lbf600::w24_h6::act=tanh::pen=10000", "ball_3d::plain_mlp::nystrom_spring_r256::w24_h6::act=tanh::pen=10000", "3D Ball 10k F-ALM", "3D Ball 10k Nys-256"),
        ("c3d_r23_alm_vs_r22_fan", "cube_3d::plain_mlp::spring_qmc_v4_fan_ws2_alm3_10k_50k_50k_nys256_lbf600::w24_h6::act=tanh::pen=50000", "cube_3d::plain_mlp::spring_qmc_v4_fan_ws2_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000", "3D Cube F-ALM", "3D Cube v4 FAN+Homo"),
        ("c3d_r23_frozen_vs_r22_fan", "cube_3d::plain_mlp::frozen_alm_fan::w512_h0::act=tanh::pen=50000", "cube_3d::plain_mlp::spring_qmc_v4_fan_ws2_homo10k_50k_nys256::w24_h6::act=tanh::pen=50000", "3D Cube Frozen-ALM (FAN w512)", "3D Cube v4 FAN+Homo"),
        ("ann_r23_frozen256_vs_r22", "annulus_stiff::plain_mlp::frozen_alm_fan::w256_h0::act=tanh::pen=50000_b2_5000", "annulus_stiff::piratenet::spring_qmc_v4_lpinns_homo10k_100k_500k_anti_st2200_lbf4000x2::w32_h6::act=tanh::pen=500000_b2_50000", "Annulus Frozen-ALM (FAN w256)", "Annulus R22 Pirate+Homo"),
        ("ann_r23_frozen512_vs_r22", "annulus_stiff::plain_mlp::frozen_alm_fan::w512_h0::act=tanh::pen=50000_b2_5000", "annulus_stiff::piratenet::spring_qmc_v4_lpinns_homo10k_100k_500k_anti_st2200_lbf4000x2::w32_h6::act=tanh::pen=500000_b2_50000", "Annulus Frozen-ALM (FAN w512)", "Annulus R22 Pirate+Homo"),
        ("ms_r23_alm_vs_r22_v4", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm3_50k_50k_50k_lbf600x2::w48_h6::act=tanh::pen=50000", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_homo50k_500k_nys256_lbf1500x2::w48_h6::act=tanh::pen=500000", "MS 50k F-ALM (lbf600x2)", "MS R22 LPINNs+Homo+LBFGS"),
        ("ms_r23_alm_vs_frozen768", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm3_50k_50k_50k_lbf600x2::w48_h6::act=tanh::pen=50000", "square_multiscale::plain_mlp::frozen_alm_lpinns::w768_h0::act=tanh::pen=50000", "MS 50k F-ALM (lbf600x2)", "MS Frozen-ALM (w768)"),
        ("ms_r22_v4_vs_frozen768", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_homo50k_500k_nys256_lbf1500x2::w48_h6::act=tanh::pen=500000", "square_multiscale::plain_mlp::frozen_alm_lpinns::w768_h0::act=tanh::pen=50000", "MS R22 Deep LPINNs+Homo+LBFGS", "MS Frozen-ALM (w768)"),
        ("ms_r26_rqmc_sw_vs_mc_sw", "square_multiscale::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000", "square_multiscale::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000", "MS Gabor SW-ALM (RQMC w512)", "MS Gabor SW-ALM (MC-IID w512)"),
        ("ms_r26_rqmc_sw_vs_wkonly", "square_multiscale::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000", "square_multiscale::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk1_sk0_sni0_b1::w512_h0::act=tanh::pen=50000", "MS Gabor SW-ALM (RQMC w512)", "MS Gabor Weak-Only (RQMC w512)"),
        ("ms_r26_mc_sw_vs_wkonly", "square_multiscale::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000", "square_multiscale::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1_sk0_sni0_b1::w512_h0::act=tanh::pen=50000", "MS Gabor SW-ALM (MC-IID w512)", "MS Gabor Weak-Only (MC-IID w512)"),
        ("ms_r27_resamp200_vs_rs0", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm2_500k_500k_rs200::w48_h6::act=tanh::pen=500000", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm2_500k_500k::w48_h6::act=tanh::pen=500000", "MS F-ALM Resamp (rs=200)", "MS F-ALM Frozen (rs=0)"),
        ("ms_r27_cpl_h8_vs_mlp_h8", "square_multiscale::coupling_net::spring_qmc_v4_lpinns_alm2_50k_50k_rs150::w32_h8::act=tanh::pen=50000", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm2_50k_50k_rs150::w32_h8::act=tanh::pen=50000", "MS DeepCouplingNet (h8,w32)", "MS Plain-MLP (h8,w32)"),
        ("ms_r27_cpl_h6_vs_mlp_h6", "square_multiscale::coupling_net::spring_qmc_v4_lpinns_alm2_50k_50k_rs150::w32_h6::act=tanh::pen=50000", "square_multiscale::plain_mlp::spring_qmc_v4_lpinns_alm2_50k_50k_rs150::w32_h6::act=tanh::pen=50000", "MS DeepCouplingNet (h6,w32)", "MS Plain-MLP (h6,w32)"),
        ("ms_r28b_pou_ns16_vs_ns4", "square_multiscale::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns16::w384_h0::act=tanh::pen=50000", "square_multiscale::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns4::w384_h0::act=tanh::pen=50000", "MS PoU n_sub=16 (w384)", "MS PoU n_sub=4 (w384)"),
        ("ann_r28b_pou_ns4_vs_ns16", "annulus_stiff::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns4::w384_h0::act=tanh::pen=50000_b2_5000", "annulus_stiff::pou_subdomain::pou_subdomain_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_ns16::w384_h0::act=tanh::pen=50000_b2_5000", "Annulus PoU n_sub=4 (w384)", "Annulus PoU n_sub=16 (w384)"),
        ("ann_r28b_gab_tsqr1024_vs_r23_falm", "annulus_stiff::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wk1e-06_sk1_sni8192_b1::w1024_h0::act=tanh::pen=50000_b2_5000", "annulus_stiff::plain_mlp::frozen_alm_fan::w256_h0::act=tanh::pen=50000_b2_5000", "Annulus Gabor SW-ALM TSQR-65k (w1024)", "Annulus R23 Frozen-ALM (w256)"),
        ("ann_r28b_gab_ploc512_vs_bal512", "annulus_stiff::gabor_splat::gabor_splat_pure_local_tsqr65k_ni65536_wk1e-06_sk1_sni8192_b1::w512_h0::act=tanh::pen=50000_b2_5000", "annulus_stiff::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wk1e-06_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000_b2_5000", "Annulus Gabor Pure-Local TSQR-65k (w512)", "Annulus Gabor Balanced TSQR-65k (w512)"),
        ("ann_r26_gab_tsqr512_vs_wkonly", "annulus_stiff::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wk1e-06_sk1_sni4096_b1::w512_h0::act=tanh::pen=50000_b2_5000", "annulus_stiff::gabor_splat::gabor_splat_balanced_tsqr65k_ni65536_wknone_sknone_sni0_b1::w256_h0::act=tanh::pen=50000_b2_5000", "Annulus Gabor SW-ALM TSQR-65k (w512)", "Annulus Gabor Weak-Only TSQR-65k (w256)"),
        ("ann_r26_gab_rqmc_sw_vs_mc_sw", "annulus_stiff::gabor_splat::gabor_splat_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w256_h0::act=tanh::pen=50000_b2_5000", "annulus_stiff::gabor_splat::gabor_splat_balanced_mc_iid_ni8192_wk1e-06_sk1_sni4096_b1::w256_h0::act=tanh::pen=50000_b2_5000", "Annulus Gabor SW-ALM (RQMC w256)", "Annulus Gabor SW-ALM (MC-IID w256)"),
        ("c3d_r28b_fan_w1792_vs_r23_falm", "cube_3d::fan_alm::fan_alm_balanced_rqmc_ni8192_wk1e-06_sk1_sni20480_b1::w1792_h0::act=tanh::pen=50000", "cube_3d::plain_mlp::spring_qmc_v4_fan_ws2_alm3_10k_50k_50k_nys256_lbf600::w24_h6::act=tanh::pen=50000", "3D Cube FAN SW-ALM (w1792)", "3D Cube R23 F-ALM"),
        ("c3d_r27_fan_rqmc_vs_gl", "cube_3d::fan_alm::fan_alm_balanced_rqmc_ni8192_wk1e-06_sk1_sni8192_b1::w512_h0::act=tanh::pen=50000", "cube_3d::gabor_splat::gabor_splat_balanced_gl_ni8000_wknone_sknone_sni0_b1::w512_h0::act=tanh::pen=50000", "3D Cube FAN SW-ALM (RQMC w512)", "3D Cube Gabor Weak-Only (GL Oracle w512)"),
        ("ann_r27_pings_adapt_vs_unif", "annulus_stiff::pings_adapt::pings_adapt_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_rp1.5::w384_h0::act=tanh::pen=50000_b2_5000", "annulus_stiff::pings_adapt::pings_adapt_uniform_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w384_h0::act=tanh::pen=50000_b2_5000", "Annulus PINGS Adaptive (w384)", "Annulus PINGS Uniform (w384)"),
        ("ms_r27_pings_adapt_vs_unif", "square_multiscale::pings_adapt::pings_adapt_balanced_rqmc_ni8192_wk1e-06_sk1_sni4096_b1_rp1.5::w384_h0::act=tanh::pen=50000", "square_multiscale::pings_adapt::pings_adapt_uniform_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w384_h0::act=tanh::pen=50000", "MS PINGS Adaptive (w384)", "MS PINGS Uniform (w384)"),
        ("ms_r28_irno_b3_vs_b1", "square_multiscale::irno_vboost::irno_vboost_hybrid_gabor_pings_rqmc_ni8192_wk1e-06_sk1_sni4096_b3::w256_h0::act=tanh::pen=50000", "square_multiscale::irno_vboost::irno_vboost_hybrid_gabor_pings_rqmc_ni8192_wk1e-06_sk1_sni4096_b1::w256_h0::act=tanh::pen=50000", "MS IRNO+VBoost (M=3, w256)", "MS IRNO+VBoost (M=1, w256)"),
    ]
    tests = {}
    for tid, ca, cb, la, lb in comparisons:
        ra, rb = get_u(ca), get_u(cb)
        if ra and rb:
            tests[tid] = paired_or_welch_test(ra, rb, la, lb, "test_error")
            if tid == "disk_p50k_v3_last_vs_v1_last":
                tests[tid] = paired_or_welch_test(ra, rb, la, lb, "test_error_last")
            if tid == "sq_p10k_v3_vs_muon":
                tests["sq_p10k_v3_vs_muon_last"] = paired_or_welch_test(ra, rb, la, lb, "test_error_last")

    # Extract representative trajectories for Fig 7
    curve_specs = {
        "disk_p100k": [
            ("SPRING-QMC v3 (w=32)", "round20_3d_w24_supplement/mlp_p100k_w32_v3_s999", "spring_qmc_v3"),
            ("SPRING-QMC v3 (w=16)", "round13_stiff_arch/mlp_p100k_v3_s123", "spring_qmc_v3"),
            ("L-BFGS-B", "round13_stiff_arch/mlp_p100k_lbfgs_s42", "lbfgs"),
            ("Muon", "round13_stiff_arch/mlp_p100k_muon_s42", "muon"),
            ("Gated SNR+Lap", "round13_stiff_arch/mlp_p100k_snrlap_s42", "adp_snr_lap"),
            ("AD (Adam)", "round13_stiff_arch/mlp_p100k_ad_s42", "ad"),
        ],
        "square_p50k": [
            ("SPRING-QMC v3", "round16_pde2_hybrid/sq_mlp_p50k_v3_s2024", "spring_qmc_v3"),
            ("Muon", "round16_pde2_hybrid/sq_mlp_p50k_muon_s42", "muon"),
            ("L-BFGS-B", "round16_pde2_hybrid/sq_mlp_p50k_lbfgs_s42", "lbfgs"),
            ("AD (Adam)", "round16_pde2_hybrid/sq_mlp_p50k_ad_s42", "ad"),
        ],
        "clamped_disk": [
            ("SPRING-QMC v3 (50k/5k)", "round14_clamped_pde3/cld_mlp_50k_v3_s123", "spring_qmc_v3"),
            ("SPRING-QMC v3 (10k/1k)", "round14_clamped_pde3/cld_mlp_v3_s42", "spring_qmc_v3"),
            ("Muon (10k/1k)", "round14_clamped_pde3/cld_mlp_muon_s42", "muon"),
            ("L-BFGS-B (10k/1k)", "round14_clamped_pde3/cld_mlp_lbfgs_s42", "lbfgs"),
            ("AD (10k/1k)", "round14_clamped_pde3/cld_mlp_ad_s42", "ad"),
            ("ConFIG-3term", "round14_clamped_pde3/cld_mlp_config_s42", "config_3term"),
        ],
        "ball_3d": [
            ("Nyström-256 (N=2048)", "round20_3d_w24_supplement/b3d_mlp_w24_nys256_s7", "nystrom_spring"),
            ("Exact Subspace (N=768)", "round15_3d_nystrom/b3d_mlp_v3_s42", "spring_qmc_v3"),
            ("L-BFGS-B", "round15_3d_nystrom/b3d_mlp_lbfgs_s42", "lbfgs"),
            ("AD (Adam)", "round15_3d_nystrom/b3d_mlp_ad_s42", "ad"),
            ("Muon", "round15b_3d_nystrom/b3d_mlp_muon_s42", "muon"),
            ("ConFIG", "round15_3d_nystrom/b3d_mlp_config_s42", "config"),
        ],
    }
    curves = {}
    for panel, spec_list in curve_specs.items():
        curves[panel] = []
        for label, rel_dir, kh in spec_list:
            dpath = os.path.join(EXP_DIR, rel_dir)
            mfiles = glob.glob(os.path.join(dpath, "metrics_*.json"))
            if not mfiles:
                continue
            mj = json.load(open(mfiles[0], "r", encoding="utf-8"))
            pts = extract_curve(dpath, kh, int(mj.get("train_steps") or 2000), float(mj.get("train_sec") or 100.0))
            if pts:
                curves[panel].append({
                    "label": label,
                    "best_err": mj.get("test_error"),
                    "last_err": mj.get("test_error_last"),
                    "train_sec": mj.get("train_sec"),
                    "points": pts,  # [step, est_sec, loss, rel_err]
                })

    # Write outputs
    master = {
        "total_rounds": len(round_dirs),
        "round_counts": round_counts,
        "total_runs": len(records),
        "records": records,
        "alignment_diagnostics": align_diag,
        "extras": extras,
    }
    stats_report = {
        "total_rounds": len(round_dirs),
        "total_runs": len(records),
        "round_counts": round_counts,
        "groups": group_stats,
        "hypothesis_tests": tests,
        "alignment_diagnostics": align_diag,
    }

    with open(os.path.join(OUT_DIR, "master_all_rounds.json"), "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    with open(os.path.join(OUT_DIR, "stats_report.json"), "w", encoding="utf-8") as f:
        json.dump(stats_report, f, indent=2)
    with open(os.path.join(OUT_DIR, "curves_for_fig7.json"), "w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2)

    lines = []
    lines.append(f"TOTAL_ROUNDS={len(round_dirs)} TOTAL_RUN_METRICS={len(records)} (+ align_diag={'yes' if align_diag else 'no'})")
    lines.append("ROUND_COUNTS: " + json.dumps(round_counts, sort_keys=True))
    lines.append("\n=== CANONICAL GROUP STATISTICS ===")
    for cid, g in sorted(group_stats.items()):
        b = g["best"]
        l = g["last"]
        t = g["time_sec"]
        v = g["vram_mib"]
        b_s = f"{b['mean']:.4e}±{b['std']:.2e}" if b else "None"
        l_s = f"{l['mean']:.4e}±{l['std']:.2e}" if l else "None"
        t_s = f"{t['mean']:.1f}s" if t else "None"
        v_s = f"{v['mean']:.0f}MiB" if v else "None"
        lines.append(f"  {cid:82s} | n={g['n']:2d} | Best={b_s:20s} | Last={l_s:20s} | T={t_s:7s} | VRAM={v_s:8s} | seeds={g['seeds']}")

    lines.append("\n=== STATISTICAL HYPOTHESIS TESTS ===")
    for tid, res in sorted(tests.items()):
        lines.append(f"  {tid:30s}: {res}")

    summary_txt = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "stats_summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary_txt + "\n")
    print(f"AGGREGATION_DONE total_rounds={len(round_dirs)} total_records={len(records)} groups={len(group_stats)}")


if __name__ == "__main__":
    main()
