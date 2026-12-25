"""P1-3: Exact floor-censoring prevalence audit across all 14 local datasets + ProteinGym multi-mutant DMS assays."""
import csv
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

PACK_ROOT = Path(os.environ.get("EPISTASIS_PACK_ROOT", str(Path(__file__).resolve().parents[2] / "code_and_lean4")))
OUT_ROOT = Path(os.environ.get("EPISTASIS_SPLITS_PREDS_DIR", str(Path(__file__).resolve().parents[2] / "splits_and_predictions")))
UPGRADE_DIR = Path(os.environ.get("EPISTASIS_AUDIT_OUT_DIR", str(Path(__file__).resolve().parents[1])))
DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
DATA_ORIG6 = Path(os.environ.get("EPISTASIS_DATA_ORIG6_DIR", str(DATA_DIR)))

for sub in ("scripts", "solvers"):
    sys.path.insert(0, str(PACK_ROOT / sub))

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


def audit_local_14():
    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_ORIG6)
    import benchmark_v743_unified_fair as orig6
    orig6.DATA_DIR = DATA_ORIG6
    from benchmark_v70_real_gb1_and_qary import load_real_gb1

    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
    import run_new_5datasets_fair_benchmark as new7
    new7.DATA_DIR = DATA_DIR
    from benchmark_v743_avgfp_active_set import load_avgfp_full

    rows = []

    def rec(name, split_prefix, seeds, L, q, y, act, y_min, act_rule):
        y = np.asarray(y, dtype=float)
        act = np.asarray(act, dtype=bool)
        floor_mask = y <= y_min + 1e-6
        tr_fs, te_fs = [], []
        n_tr_list, n_te_list = [], []
        for s in seeds:
            sp = json.load(open(OUT_ROOT / "splits" / f"{split_prefix}_seed{s}.json"))
            tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
            te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
            tr_fs.append(float(np.mean(y[tr_idx] <= y_min + 1e-6)))
            te_fs.append(float(np.mean(y[te_idx] <= y_min + 1e-6)))
            n_tr_list.append(len(tr_idx))
            n_te_list.append(len(te_idx))
        rows.append({
            "dataset": name,
            "N_total": int(len(y)),
            "L": int(L),
            "q": int(q),
            "y_min": round(float(y_min), 6),
            "y_max": round(float(np.max(y)), 6),
            "floor_frac_all": round(float(np.mean(floor_mask)), 6),
            "train_floor_frac_mean": round(float(np.mean(tr_fs)), 6),
            "test_floor_frac_mean": round(float(np.mean(te_fs)), 6),
            "inactive_frac_all": round(float(np.mean(~act)), 6),
            "n_train_mean": round(float(np.mean(n_tr_list)), 1),
            "n_test_mean": round(float(np.mean(n_te_list)), 1),
            "active_rule": act_rule,
        })

    # Orig 6
    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_ORIG6)
    _, _, y, act, ym = orig6.load_phoq_log1p()
    rec("PhoQ-A", "PhoQ-A", (100, 101, 102), 4, 20, y, act, ym, "y > 0.01 (log1p)")

    _, _, y, act, ym, _ = orig6.load_ribo_hdv()
    rec("Ribozyme-HDV-B", "Ribozyme-HDV-B", (200, 201, 202), 14, 2, y, act, ym, "y > y_min + 0.3")

    _, _, y, act, ym = orig6.load_trpb_log10()
    rec("TrpB-B", "TrpB-B", (200, 201, 202), 4, 20, y, act, ym, "raw_fitness > 0.1")

    old_cwd = os.getcwd()
    os.chdir(str(DATA_ORIG6.parent))
    _, _, y, act, _ = load_real_gb1()
    os.chdir(old_cwd)
    rec("GB1-B", "GB1-B", (200, 201, 202), 4, 20, y, act, -3.0, "y > -1.0 (log10)")

    _, _, y, act, ym, _ = orig6.load_mpsa()
    rec("MPSA", "MPSA", (100, 101, 102), 8, 4, y, act, ym, "uncensored PSI > median")

    _, _, y, act, ym = orig6.load_ribo_ligase()
    rec("Ligase", "Ligase", (100, 101, 102), 14, 2, y, act, ym, "uncensored activity > median")

    # New 7
    os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
    _, _, y, act, ym = new7.load_cr9114_h3()
    rec("CR9114-H3", "CR9114-H3", (100, 101, 102), 16, 2, y, act, ym, "-log10(Kd) > 6.01")

    _, _, y, act, ym = new7.load_cr6261_h9()
    rec("CR6261-H9", "CR6261-H9", (100, 101, 102), 11, 2, y, act, ym, "-log10(Kd) > 7.01")

    _, _, y, act, ym = new7.load_ancsr1_11p("ERE")
    rec("AncSR1-ERE", "AncSR1-ERE", (200, 201, 202), 4, 20, y, act, ym, "mean_fluo > floor+0.05")

    _, _, y, act, ym = new7.load_ancsr1_11p("SRE")
    rec("AncSR1-SRE", "AncSR1-SRE", (200, 201, 202), 4, 20, y, act, ym, "mean_fluo > floor+0.05")

    _, _, y, act, ym = new7.load_pard3_pare2()
    rec("ParD3-ParE2", "ParD3-ParE2", (200, 201, 202), 3, 20, y, act, ym, "fitness > 0.5")

    _, _, y, act, ym = new7.load_eqfp611_red()
    rec("eqFP611-Red", "eqFP611-Red", (200, 201, 202), 13, 2, y, act, ym, "red > 0.5 (bimodal)")

    _, _, y, act, ym = new7.load_dhfr_folA_9nt()
    rec("DHFR-folA-9nt", "DHFR-folA-9nt", (200, 201, 202), 9, 4, y, act, ym, "fitness > floor+0.05")

    # avGFP (both regimes)
    _, _, y, _ = load_avgfp_full()
    act = y > 2.5
    rec("avGFP (n=1500)", "avGFP_n1500", (200, 201, 202), 233, 20, y, act, 1.35, "brightness > 2.5")
    rec("avGFP (n=5562)", "avGFP_n5562", (200, 201, 202), 233, 20, y, act, 1.35, "brightness > 2.5")

    out_csv = UPGRADE_DIR / "p1_dms_floor_prevalence.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[P1-3 LOCAL 14] Saved {out_csv} ({len(rows)} rows)", flush=True)
    for r in rows:
        print(f"  {r['dataset']:16s} | N={r['N_total']:6d} | floor_all={r['floor_frac_all']*100:5.1f}% | "
              f"tr={r['train_floor_frac_mean']*100:5.1f}% | te={r['test_floor_frac_mean']*100:5.1f}% | "
              f"inact={r['inactive_frac_all']*100:5.1f}%", flush=True)
    return rows


def audit_proteingym_extended():
    """Fetch ProteinGym v1 substitutions ZIP (marks.hms.harvard.edu) and audit all 69 multi-mutant DMS assays."""
    ref_csv = UPGRADE_DIR / "proteingym_dms_substitutions.csv"
    if not ref_csv.exists():
        print("[P1-3 EXT] proteingym_dms_substitutions.csv missing", flush=True)
        return None
    df_ref = pd.read_csv(ref_csv)
    mm = df_ref[df_ref["includes_multiple_mutants"].astype(str).str.upper() == "TRUE"].copy()
    print(f"[P1-3 EXT] Found {len(mm)} multi-mutant assays in ProteinGym reference catalog.", flush=True)

    # Check if marks.hms.harvard.edu ProteinGym_v1.1 or v1.0 zip is reachable
    candidate_urls = [
        "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/DMS_ProteinGym_substitutions.zip",
        "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.1/DMS_ProteinGym_substitutions.zip",
        "https://marks.hms.harvard.edu/proteingym/DMS_ProteinGym_substitutions.zip",
    ]
    zip_path = UPGRADE_DIR / "DMS_ProteinGym_substitutions.zip"
    downloaded = False
    used_url = None
    if zip_path.exists() and zip_path.stat().st_size > 1_000_000:
        downloaded = True
        used_url = "cached"
    else:
        for url in candidate_urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA}, method="HEAD")
                with urllib.request.urlopen(req, timeout=10) as resp:
                    cl = int(resp.headers.get("Content-Length", "0"))
                    print(f"  HEAD {url} -> {resp.status}, size={cl/1e6:.1f} MB", flush=True)
                    if resp.status == 200 and cl > 1_000_000 and cl < 350_000_000:
                        req_get = urllib.request.Request(url, headers={"User-Agent": UA})
                        with urllib.request.urlopen(req_get, timeout=90) as r2, open(zip_path, "wb") as f:
                            f.write(r2.read())
                        downloaded = True
                        used_url = url
                        break
            except Exception as e:
                print(f"  Skip {url}: {e}", flush=True)

    if not downloaded:
        print("[P1-3 EXT] Could not download ProteinGym substitutions ZIP; skipping extended audit.", flush=True)
        return None

    print(f"[P1-3 EXT] Analyzing all 69 multi-mutant assays from {used_url}...", flush=True)
    ext_rows = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        names_map = {Path(n).name: n for n in zf.namelist()}
        for _, row in mm.iterrows():
            fn = str(row["DMS_filename"])
            if fn not in names_map:
                continue
            with zf.open(names_map[fn]) as f:
                sub = pd.read_csv(f, usecols=["DMS_score"])
            y = sub["DMS_score"].dropna().to_numpy(dtype=float)
            if len(y) < 10:
                continue
            ymin = float(np.min(y))
            ymax = float(np.max(y))
            yrange = max(ymax - ymin, 1e-12)
            exact_floor = float(np.mean(y <= ymin + 1e-6))
            band_1pct = float(np.mean(y <= ymin + 0.01 * yrange))
            band_5pct = float(np.mean(y <= ymin + 0.05 * yrange))
            # Also check if there is a discrete mode in the bottom 10% (e.g., exact floor spike or clipped value)
            vals, cnts = np.unique(np.round(y, 6), return_counts=True)
            bot10_mask = vals <= ymin + 0.10 * yrange
            max_bot10_spike = float(np.max(cnts[bot10_mask]) / len(y)) if np.any(bot10_mask) else 0.0
            ext_rows.append({
                "DMS_id": row["DMS_id"],
                "first_author": row["first_author"],
                "year": int(row["year"]),
                "selection_type": row["coarse_selection_type"],
                "N_total": int(len(y)),
                "N_multi": int(row["DMS_number_multiple_mutants"]),
                "y_min": round(ymin, 6),
                "y_max": round(ymax, 6),
                "exact_floor_frac": round(exact_floor, 6),
                "bottom_1pct_band_frac": round(band_1pct, 6),
                "bottom_5pct_band_frac": round(band_5pct, 6),
                "bottom_10pct_mode_spike_frac": round(max_bot10_spike, 6),
                "source": f"ProteinGym ({used_url})",
            })

    ext_csv = UPGRADE_DIR / "p1_proteingym_multimutant_floor_audit.csv"
    with open(ext_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ext_rows[0].keys()))
        w.writeheader()
        w.writerows(ext_rows)

    n = len(ext_rows)
    ef = np.array([r["exact_floor_frac"] for r in ext_rows])
    b1 = np.array([r["bottom_1pct_band_frac"] for r in ext_rows])
    b5 = np.array([r["bottom_5pct_band_frac"] for r in ext_rows])
    summary = {
        "n_multimutant_assays": n,
        "source_url": used_url,
        "exact_floor_gt_5pct": int(np.sum(ef > 0.05)),
        "exact_floor_gt_20pct": int(np.sum(ef > 0.20)),
        "exact_floor_gt_50pct": int(np.sum(ef > 0.50)),
        "bottom_1pct_band_gt_10pct": int(np.sum(b1 > 0.10)),
        "bottom_1pct_band_gt_20pct": int(np.sum(b1 > 0.20)),
        "bottom_1pct_band_gt_50pct": int(np.sum(b1 > 0.50)),
        "bottom_5pct_band_gt_20pct": int(np.sum(b5 > 0.20)),
        "bottom_5pct_band_gt_50pct": int(np.sum(b5 > 0.50)),
        "bottom_5pct_band_gt_80pct": int(np.sum(b5 > 0.80)),
        "median_bottom_1pct_band": round(float(np.median(b1)), 4),
        "median_bottom_5pct_band": round(float(np.median(b5)), 4),
    }
    json.dump(summary, open(UPGRADE_DIR / "p1_proteingym_floor_summary.json", "w"), indent=2)
    print(f"[P1-3 EXT] Audited {n} ProteinGym multi-mutant assays -> {ext_csv.name}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    # Remove large temp zip after extraction so workspace stays clean
    zip_path.unlink(missing_ok=True)
    return summary


if __name__ == "__main__":
    t0 = time.time()
    audit_local_14()
    audit_proteingym_extended()
    print(f"=== P1-3 DONE in {time.time()-t0:.1f}s ===", flush=True)
