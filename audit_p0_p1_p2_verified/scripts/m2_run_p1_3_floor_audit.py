"""P1-3: Exact floor censoring prevalence audit across all 14 public DMS landscapes."""
import csv
import json
import os
import sys
import time
import platform
from pathlib import Path

PACK_ROOT = Path(os.environ.get("EPISTASIS_PACK_ROOT", str(Path(__file__).resolve().parents[2] / "code_and_lean4")))
DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(Path(__file__).resolve().parents[2] / "data")))
SPLITS_DIR = Path(os.environ.get("EPISTASIS_SPLITS_DIR", str(Path(__file__).resolve().parents[2] / "splits_and_predictions" / "splits")))
OUT_DIR = Path(os.environ.get("EPISTASIS_AUDIT_OUT_DIR", str(Path(__file__).resolve().parents[1] / "outputs")))
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ["EPISTASIS_DATA_DIR"] = str(DATA_DIR)
os.environ["EPISTASIS_PACK_ROOT"] = str(PACK_ROOT)
for sub in ("scripts", "solvers"):
    p = str(PACK_ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd

from benchmark_v743_unified_fair import (
    load_phoq_log1p,
    load_trpb_log10,
    load_ribo_hdv,
    load_ribo_ligase,
    load_mpsa,
)
from benchmark_v70_real_gb1_and_qary import load_real_gb1
from run_new_5datasets_fair_benchmark import (
    load_cr9114_h3,
    load_cr6261_h9,
    load_ancsr1_11p,
    load_pard3_pare2,
    load_eqfp611_red,
    load_dhfr_folA_9nt,
)
from benchmark_v743_avgfp_active_set import load_avgfp_full


def load_gb1_b():
    X, hd, y, fit, _ = load_real_gb1()
    return X, hd, y, fit > 0.01, -3.0

def load_mpsa_5():
    X, hd, y, act, ymin, _ = load_mpsa()
    return X, hd, y, act, ymin


def load_avgfp_audit():
    X, hd, y, L = load_avgfp_full()
    y_min = 1.35
    y_clp = np.maximum(y, y_min)
    act = y > 2.5
    return X, hd, y_clp, act, y_min


def main():
    t0 = time.time()
    print("=== P1-3: Exact 14-Dataset Floor Prevalence Audit ===")
    print(f"Python: {sys.version.split()[0]} | Platform: {platform.platform()}")

    specs = [
        ("PhoQ-A", 4, 20, "Podgornaia & Laub (2015), Science", load_phoq_log1p, ["PhoQ-A_seed100.json", "PhoQ-A_seed101.json", "PhoQ-A_seed102.json"], True),
        ("Ribozyme-HDV-B", 14, 2, "Bendixsen et al. (2019), PLOS Biology", load_ribo_hdv, ["Ribozyme-HDV-B_seed200.json", "Ribozyme-HDV-B_seed201.json", "Ribozyme-HDV-B_seed202.json"], True),
        ("TrpB-B", 4, 20, "Johnston et al. (2024), PNAS", load_trpb_log10, ["TrpB-B_seed200.json", "TrpB-B_seed201.json", "TrpB-B_seed202.json"], True),
        ("GB1-B", 4, 20, "Wu et al. (2016), eLife", load_gb1_b, ["GB1-B_seed200.json", "GB1-B_seed201.json", "GB1-B_seed202.json"], True),
        ("MPSA", 8, 4, "Wong, Kinney & Krainer (2018), Molecular Cell", load_mpsa_5, ["MPSA_seed100.json", "MPSA_seed101.json", "MPSA_seed102.json"], False),
        ("Ligase", 14, 2, "Bendixsen et al. (2019), PLOS Biology", load_ribo_ligase, ["Ligase_seed100.json", "Ligase_seed101.json", "Ligase_seed102.json"], False),
        ("CR9114-H3", 16, 2, "Phillips et al. (2021), eLife", load_cr9114_h3, ["CR9114-H3_seed100.json", "CR9114-H3_seed101.json", "CR9114-H3_seed102.json"], True),
        ("CR6261-H9", 11, 2, "Phillips et al. (2021), eLife", load_cr6261_h9, ["CR6261-H9_seed100.json", "CR6261-H9_seed101.json", "CR6261-H9_seed102.json"], True),
        ("AncSR1-ERE", 4, 20, "Starr et al. (2017), Nature", lambda: load_ancsr1_11p("ERE"), ["AncSR1-ERE_seed200.json", "AncSR1-ERE_seed201.json", "AncSR1-ERE_seed202.json"], True),
        ("AncSR1-SRE", 4, 20, "Starr et al. (2017), Nature", lambda: load_ancsr1_11p("SRE"), ["AncSR1-SRE_seed200.json", "AncSR1-SRE_seed201.json", "AncSR1-SRE_seed202.json"], True),
        ("ParD3-ParE2", 3, 20, "Lite et al. (2020), eLife", load_pard3_pare2, ["ParD3-ParE2_seed200.json", "ParD3-ParE2_seed201.json", "ParD3-ParE2_seed202.json"], True),
        ("eqFP611-Red", 13, 2, "Poelwijk et al. (2019), Nature Communications", load_eqfp611_red, ["eqFP611-Red_seed200.json", "eqFP611-Red_seed201.json", "eqFP611-Red_seed202.json"], True),
        ("DHFR-folA-9nt", 9, 4, "Papkou et al. (2023), Science", load_dhfr_folA_9nt, ["DHFR-folA-9nt_seed200.json", "DHFR-folA-9nt_seed201.json", "DHFR-folA-9nt_seed202.json"], True),
        ("avGFP (n=1500)", 233, 20, "Sarkisyan et al. (2016), Nature", load_avgfp_audit, ["avGFP_n1500_seed200.json", "avGFP_n1500_seed201.json", "avGFP_n1500_seed202.json"], True),
        ("avGFP (n=5562)", 233, 20, "Sarkisyan et al. (2016), Nature", load_avgfp_audit, ["avGFP_n5562_seed200.json", "avGFP_n5562_seed201.json", "avGFP_n5562_seed202.json"], True),
    ]

    rows = []
    for name, L, q, src, loader, sp_files, is_cens in specs:
        X, hd, y, act, y_min = loader()[:5]
        n_total = len(y)
        if is_cens:
            floor_mask = y <= (y_min + 1e-6)
            floor_frac = float(np.mean(floor_mask))
        else:
            floor_mask = np.zeros(n_total, dtype=bool)
            floor_frac = 0.0
        inactive_frac = float(np.mean(~act))

        tr_fracs, te_fracs, n_trs, n_tes = [], [], [], []
        for sf in sp_files:
            with open(SPLITS_DIR / sf) as f:
                sp = json.load(f)
            tr_idx = np.asarray(sp["train_indices"], dtype=np.int64)
            te_idx = np.asarray(sp["test_indices"], dtype=np.int64)
            n_trs.append(len(tr_idx))
            n_tes.append(len(te_idx))
            if is_cens:
                tr_fracs.append(float(np.mean(y[tr_idx] <= (y_min + 1e-6))))
                te_fracs.append(float(np.mean(y[te_idx] <= (y_min + 1e-6))))
            else:
                tr_fracs.append(0.0)
                te_fracs.append(0.0)

        # Bottom 1% narrow-band density (standard definition for comparison)
        y_range = float(np.max(y) - np.min(y))
        bottom_1pct_frac = float(np.mean(y <= (float(np.min(y)) + 0.01 * y_range))) if y_range > 0 else 0.0

        row = {
            "dataset": name,
            "source": src,
            "N_total": n_total,
            "L": L,
            "q": q,
            "is_censored_assay": is_cens,
            "y_min": round(float(y_min), 6) if is_cens else None,
            "floor_frac": round(floor_frac, 6),
            "train_floor_frac_mean": round(float(np.mean(tr_fracs)), 6),
            "test_floor_frac_mean": round(float(np.mean(te_fracs)), 6),
            "inactive_frac": round(inactive_frac, 6),
            "bottom_1pct_band_frac": round(bottom_1pct_frac, 6),
            "n_train_mean": int(round(float(np.mean(n_trs)))),
            "n_test_mean": int(round(float(np.mean(n_tes)))),
        }
        rows.append(row)
        print(
            f"{name:16s} | N={n_total:7d} | L={L:3d},q={q:2d} | y_min={str(row['y_min']):>10s} | "
            f"floor={floor_frac*100:5.2f}% | tr_flr={np.mean(tr_fracs)*100:5.2f}% | te_flr={np.mean(te_fracs)*100:5.2f}% | "
            f"inact={inactive_frac*100:5.2f}% | bot1%={bottom_1pct_frac*100:5.2f}%"
        )

    csv_path = OUT_DIR / "p1_dms_floor_prevalence.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Summary statistics across the 14 unique datasets (exclude duplicate avGFP_n1500 row)
    uniq = [r for r in rows if r["dataset"] != "avGFP (n=1500)"]
    gt20 = sum(r["floor_frac"] >= 0.20 for r in uniq)
    gt50 = sum(r["floor_frac"] >= 0.50 for r in uniq)
    gt80 = sum(r["floor_frac"] >= 0.80 for r in uniq)
    print(f"\nSummary (14 unique datasets): >=20% floor: {gt20}/14 ({gt20/14*100:.1f}%), >=50% floor: {gt50}/14 ({gt50/14*100:.1f}%), >=80% floor: {gt80}/14 ({gt80/14*100:.1f}%)")
    print(f"Saved {csv_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
