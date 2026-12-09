"""Aggregate all campaign JSONs cleanly and compute verified multi-seed statistics (pure JAX)."""
import json
import os

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

EXP = os.environ.get("DEEPRITZ_EXP_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"))


def load_list(paths):
    out = []
    for rel in paths:
        fp = os.path.join(EXP, rel)
        if os.path.exists(fp):
            with open(fp) as f:
                out.append(json.load(f))
    return out


def _jnp_mean_std(vals):
    arr = jnp.asarray(vals, dtype=jnp.float64)
    mean_v = float(jnp.mean(arr))
    std_v = float(jnp.std(arr, ddof=1)) if len(vals) > 1 else 0.0
    return mean_v, std_v


groups = {
    "p2k_cos": {
        "ad (gc=0)": ["round3/p2k_cos_adgc0/metrics_ad_gc0.json", "round4/p2k_cos_s123_adgc0/metrics_ad_gc0.json", "round4/p2k_cos_s2024_adgc0/metrics_ad_gc0.json"],
        "ad (gc=1)": ["round2/p2k_cos/metrics_ad.json", "round4/p2k_cos_s123_adgc1/metrics_ad_gc1.json", "round4/p2k_cos_s2024_adgc1/metrics_ad_gc1.json"],
        "adp_rand": ["round3/p2k_cos/metrics_adp_rand.json", "round4/p2k_cos_s123_rand/metrics_adp_rand.json", "round4/p2k_cos_s2024_rand/metrics_adp_rand.json"],
        "adp_blk2_snr": ["round2/p2k_cos/metrics_adp_blk2_snr.json", "round4/p2k_cos_s123_blk2/metrics_adp_blk2_snr.json", "round4/p2k_cos_s2024_blk2/metrics_adp_blk2_snr.json"],
        "adp_snr_lap": ["round2/p2k_cos/metrics_adp_snr_lap.json", "round4/p2k_cos_s123_snrlap/metrics_adp_snr_lap.json", "round4/p2k_cos_s2024_snrlap/metrics_adp_snr_lap.json"],
        "adp_snr_v2": ["round3/p2k_cos/metrics_adp_snr_v2.json", "round4/p2k_cos_s123_snrv2/metrics_adp_snr_v2.json", "round4/p2k_cos_s2024_snrv2/metrics_adp_snr_v2.json"],
    },
    "p10k_w16": {
        "ad (gc=0)": ["round3/p10k_w16_adgc0/metrics_ad_gc0.json", "round4/p10k_w16_s123_adgc0/metrics_ad_gc0.json", "round4/p10k_w16_s2024_adgc0/metrics_ad_gc0.json"],
        "ad (gc=1)": ["round2/p10k_w16_cos/metrics_ad.json", "round4/p10k_w16_s123_adgc1/metrics_ad_gc1.json", "round4/p10k_w16_s2024_adgc1/metrics_ad_gc1.json"],
        "layerwise": ["round3/p10k_w16/metrics_layerwise.json", "round4/p10k_w16_s123_lw/metrics_layerwise.json", "round4/p10k_w16_s2024_lw/metrics_layerwise.json"],
        "adp_rand": ["round4/p10k_w16_s42_rand/metrics_adp_rand.json", "round4/p10k_w16_s123_rand/metrics_adp_rand.json", "round4/p10k_w16_s2024_rand/metrics_adp_rand.json"],
        "adp_blk2_snr": ["round4/p10k_w16_s42_blk2/metrics_adp_blk2_snr.json", "round4/p10k_w16_s123_blk2/metrics_adp_blk2_snr.json", "round4/p10k_w16_s2024_blk2/metrics_adp_blk2_snr.json"],
        "adp_snr_lap": ["round2/p10k_w16_cos/metrics_adp_snr_lap.json", "round4/p10k_w16_s123_snrlap/metrics_adp_snr_lap.json", "round4/p10k_w16_s2024_snrlap/metrics_adp_snr_lap.json"],
    },
    "p10k_w32_b4": {
        "ad (gc=0)": ["round3/p10k_w32_b4_adgc0/metrics_ad_gc0.json", "round4/p10k_w32_b4_s123_adgc0/metrics_ad_gc0.json"],
        "ad (gc=10)": ["round3/p10k_w32_b4_adgc10/metrics_ad_gc10.json"],
        "adp_snr_v2": ["round3/p10k_w32_b4_v2/metrics_adp_snr_v2.json"],
        "adp_snr_lap": ["round4/p10k_w32_b4_snrlap/metrics_adp_snr_lap.json", "round4/p10k_w32_b4_s123_snrlap/metrics_adp_snr_lap.json"],
    },
}

summary = {}
for gname, gdict in groups.items():
    summary[gname] = {}
    print(f"\n================ {gname} ================")
    for mname, plist in gdict.items():
        items = load_list(plist)
        if not items:
            continue
        pures = [x["test_error"] for x in items]
        lasts = [x.get("test_error_last", x["test_error"]) for x in items]
        llss = [x["lls_test_error_best"] for x in items]
        bdrys = [x["test_bdry_loss"] for x in items]
        times = [x["train_sec"] for x in items]
        vrams = [x.get("train_peak_vram_mib", x["peak_vram_mib"]) for x in items]
        pvrams = [x["peak_vram_mib"] for x in items]
        pure_mean, pure_std = _jnp_mean_std(pures)
        last_mean, last_std = _jnp_mean_std(lasts)
        lls_mean, lls_std = _jnp_mean_std(llss)
        summary[gname][mname] = {
            "n": len(items),
            "seeds": [x["seed"] for x in items],
            "pure_vals": pures,
            "pure_mean": pure_mean,
            "pure_std": pure_std,
            "last_mean": last_mean,
            "last_std": last_std,
            "lls_vals": llss,
            "lls_mean": lls_mean,
            "lls_std": lls_std,
            "bdry_mean": float(jnp.mean(jnp.asarray(bdrys, dtype=jnp.float64))),
            "time_vals": times,
            "time_mean": float(jnp.mean(jnp.asarray(times, dtype=jnp.float64))),
            "train_vram_mean": float(jnp.mean(jnp.asarray(vrams, dtype=jnp.float64))),
            "peak_vram_mean": float(jnp.mean(jnp.asarray(pvrams, dtype=jnp.float64))),
        }
        s = summary[gname][mname]
        print(f"{mname:14s} (n={s['n']}) | Pure={s['pure_mean']:.3e}±{s['pure_std']:.2e} | "
              f"Last={s['last_mean']:.3e} | LLS={s['lls_mean']:.3e}±{s['lls_std']:.2e} | "
              f"Bdry={s['bdry_mean']:.2e} | Time={s['time_mean']:.1f}s | trVRAM={s['train_vram_mean']:.0f}")

with open(os.path.join(EXP, "all_campaign_summary.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(summary, f, indent=2)
print("\nSaved all_campaign_summary.json")
