"""Standardized read-only loaders for expanded Epistasis Track 1 (v7.2.1) benchmark datasets.

Each loader returns:
    (X_int, hd, y, y_min, L, q, meta)
where:
    X_int : np.ndarray of shape (N, L), dtype int8/int16, values in [0, q-1]
    hd    : np.ndarray of shape (N,), dtype int32, Hamming distance from reference/WT sequence
    y     : np.ndarray of shape (N,), dtype float64, target phenotype (no NaN)
    y_min : float, natural floor / censoring threshold
    L     : int, number of sequence/variable sites
    q     : int, alphabet size
    meta  : dict with dataset provenance, wt_seq, alphabet, phenotype_name, notes
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("EPISTASIS_DATA_DIR", str(Path(__file__).resolve().parent.parent / "data")))

AA_ALPHABET = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}

RNA_ALPHABET = list("ACGU")
RNA_TO_IDX = {a: i for i, a in enumerate(RNA_ALPHABET)}


def _encode_strings(seqs: pd.Series, char_to_idx: Dict[str, int]) -> np.ndarray:
    arr = np.empty((len(seqs), len(seqs.iloc[0])), dtype=np.int8)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            arr[i, j] = char_to_idx[ch]
    return arr


def load_trpb_4site(
    path: Path = DATA_DIR / "trpb_4site.csv",
    drop_imputed: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int, int, Dict[str, Any]]:
    """Johnston et al. (2024) PNAS TrpB 4-site (Tm9D8* positions 183, 184, 227, 228)."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["sequence", "fitness"]).copy()
    # Filter to canonical 20 AA length-4 sequences
    valid_mask = df["sequence"].astype(str).str.match(r"^[ACDEFGHIKLMNPQRSTVWY]{4}$")
    df = df[valid_mask].copy()
    n_imputed = int(df["imputed"].sum()) if "imputed" in df.columns else 0
    if drop_imputed and "imputed" in df.columns:
        df = df[~df["imputed"].astype(bool)].copy()
    df = df.drop_duplicates(subset=["sequence"], keep="first").reset_index(drop=True)

    # Tm9D8* WT at positions 183, 184, 227, 228 (VFVS — verify existence; else use highest-active or mode)
    # Johnston et al. 2024 Table/text: TrpB Tm9D8* V183, F184, V227, S228 -> "VFVS"
    wt_seq = "VFVS"
    wt_in_data = wt_seq in set(df["sequence"])
    if not wt_in_data:
        wt_seq = str(df.loc[df["fitness"].idxmax(), "sequence"])

    X_int = _encode_strings(df["sequence"].astype(str), AA_TO_IDX)
    wt_int = np.array([AA_TO_IDX[c] for c in wt_seq], dtype=np.int8)
    hd = (X_int != wt_int[None, :]).sum(axis=1).astype(np.int32)
    y = df["fitness"].to_numpy(dtype=np.float64)
    # Natural inactive threshold: authors classify active vs inactive (~0.05 floor; inactive median ~0.011)
    y_min = 0.0

    meta = {
        "name": "TrpB_4site_Johnston2024",
        "citation": "Johnston KE et al., PNAS 121(32): e2400439121 (2024); doi:10.1073/pnas.2400439121",
        "wt_seq": wt_seq,
        "wt_in_data": wt_in_data,
        "alphabet": AA_ALPHABET,
        "phenotype_name": "fitness",
        "n_imputed_dropped": n_imputed if drop_imputed else 0,
        "active_fraction": float(df["active"].mean()) if "active" in df.columns else None,
        "source_file": str(path),
        "notes": "Sites 183, 184, 227, 228 (Tm9D8* background). Drop 871 KNN-imputed rows by default.",
    }
    return X_int, hd, y, y_min, 4, 20, meta


def load_phoq(
    path: Path = DATA_DIR / "PhoQ.xlsx",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int, int, Dict[str, Any]]:
    """Podgornaia & Laub (2015) Science PhoQ 4-site (positions 284, 285, 288, 289)."""
    df = pd.read_excel(path)
    df = df.dropna(subset=["Variants", "Fitness"]).copy()
    df["Variants"] = df["Variants"].astype(str).str.strip()
    valid_mask = df["Variants"].str.match(r"^[ACDEFGHIKLMNPQRSTVWY]{4}$")
    df = df[valid_mask].drop_duplicates(subset=["Variants"], keep="first").reset_index(drop=True)

    # E. coli PhoQ WT at positions A284, V285, S288, T289 -> "AVST"
    wt_seq = "AVST"
    wt_in_data = wt_seq in set(df["Variants"])
    if not wt_in_data:
        wt_seq = str(df.loc[df["Fitness"].idxmax(), "Variants"])

    X_int = _encode_strings(df["Variants"], AA_TO_IDX)
    wt_int = np.array([AA_TO_IDX[c] for c in wt_seq], dtype=np.int8)
    hd = (X_int != wt_int[None, :]).sum(axis=1).astype(np.int32)
    y = df["Fitness"].to_numpy(dtype=np.float64)
    y_min = 0.0

    meta = {
        "name": "PhoQ_PodgornaiaLaub2015",
        "citation": "Podgornaia AI & Laub MT, Science 347(6222): 673-677 (2015)",
        "wt_seq": wt_seq,
        "wt_in_data": wt_in_data,
        "alphabet": AA_ALPHABET,
        "phenotype_name": "Fitness",
        "source_file": str(path),
        "notes": "Sites A284, V285, S288, T289. Heavily zero-censored (non-functional variants set to 0.0).",
    }
    return X_int, hd, y, y_min, 4, 20, meta


def load_avgfp(
    path: Path = DATA_DIR / "amino_acid_genotypes_to_brightness.tsv",
    drop_stops: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int, int, Dict[str, Any]]:
    """Sarkisyan et al. (2016) Nature avGFP local fitness landscape (54,025 variants, L=238)."""
    df = pd.read_csv(path, sep="\t")
    df = df.dropna(subset=["medianBrightness"]).copy()
    muts_col = df["aaMutations"].fillna("").astype(str).str.strip()

    if drop_stops:
        keep_mask = ~muts_col.str.contains(r"\*", regex=True)
        df = df[keep_mask].copy()
        muts_col = muts_col[keep_mask].copy()

    # Determine full site span and WT AA per position from mutation strings (format: S<wt><pos><mut>)
    pos_to_wt: Dict[int, str] = {}
    parsed_muts = []
    for mstr in muts_col:
        if mstr == "":
            parsed_muts.append([])
            continue
        entries = []
        for tok in mstr.split(":"):
            # Example: "SA108D" -> wt='A', pos=108, mut='D'
            wt_aa = tok[1]
            mut_aa = tok[-1]
            pos = int(tok[2:-1])
            pos_to_wt[pos] = wt_aa
            entries.append((pos, wt_aa, mut_aa))
        parsed_muts.append(entries)

    positions = sorted(pos_to_wt.keys())
    pos_to_col = {p: j for j, p in enumerate(positions)}
    L = len(positions)
    wt_seq = "".join(pos_to_wt[p] for p in positions)
    wt_int = np.array([AA_TO_IDX[c] for c in wt_seq], dtype=np.int8)

    # Filter out any non-canonical mutations if drop_stops was False
    keep_idx = []
    for i, entries in enumerate(parsed_muts):
        if all(m in AA_TO_IDX for _, _, m in entries):
            keep_idx.append(i)

    X_int = np.broadcast_to(wt_int[None, :], (len(keep_idx), L)).copy()
    for out_i, src_i in enumerate(keep_idx):
        for pos, _, mut_aa in parsed_muts[src_i]:
            X_int[out_i, pos_to_col[pos]] = AA_TO_IDX[mut_aa]

    hd = (X_int != wt_int[None, :]).sum(axis=1).astype(np.int32)
    y = df["medianBrightness"].to_numpy(dtype=np.float64)[keep_idx]
    # Sarkisyan et al. 2016: dark mode centered around ~1.30 (log10 fluorescence)
    y_min = 1.30

    meta = {
        "name": "avGFP_Sarkisyan2016",
        "citation": "Sarkisyan KS et al., Nature 533: 397-401 (2016); Figshare 3102154",
        "wt_seq_len": L,
        "positions_min_max": (positions[0], positions[-1]),
        "alphabet": AA_ALPHABET,
        "phenotype_name": "medianBrightness",
        "drop_stops": drop_stops,
        "source_file": str(path),
        "notes": "Sparse multi-mutant landscape across mutated positions. Dark/non-fluorescent floor near log10 ~1.30.",
    }
    return X_int, hd, y, y_min, L, 20, meta


def load_mpsa(
    path: Path = DATA_DIR / "mpsa_data.csv.gz",
    variable_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int, int, Dict[str, Any]]:
    """Wong et al. (2018) Mol Cell human 5' splice site MPSA (via MAVE-NN)."""
    df = pd.read_csv(path)
    df = df.dropna(subset=["x", "y"]).copy()
    df["x"] = df["x"].astype(str).str.strip().str.upper().str.replace("T", "U", regex=False)
    valid_mask = df["x"].str.match(r"^[ACGU]{9}$")
    df = df[valid_mask].drop_duplicates(subset=["x"], keep="first").reset_index(drop=True)

    X_full = _encode_strings(df["x"], RNA_TO_IDX)
    if variable_only:
        var_cols = np.where(X_full.std(axis=0) > 0)[0]
        X_int = X_full[:, var_cols].copy()
    else:
        var_cols = np.arange(X_full.shape[1])
        X_int = X_full

    # Consensus human 5' splice site: CAG/GUAAGU
    wt_full = "CAGGUAAGU"
    wt_sub = "".join(wt_full[j] for j in var_cols)
    wt_int = np.array([RNA_TO_IDX[c] for c in wt_sub], dtype=np.int8)
    hd = (X_int != wt_int[None, :]).sum(axis=1).astype(np.int32)
    y = df["y"].to_numpy(dtype=np.float64)
    y_min = float(np.min(y))

    meta = {
        "name": "MPSA_5ss_Wong2018",
        "citation": "Wong MS, Kinney JB, Krainer AR, Mol Cell 71: 1012-1026 (2018); via MAVE-NN",
        "wt_seq": wt_sub,
        "variable_positions_0idx": var_cols.tolist(),
        "alphabet": RNA_ALPHABET,
        "phenotype_name": "y (log10 PSI)",
        "source_file": str(path),
        "notes": "NNNGYNNNN 5' splice site (pos 3 is invariant G, pos 4 is U/C). Censored at low PSI when ex_ct=0.",
    }
    return X_int, hd, y, y_min, int(X_int.shape[1]), 4, meta


def load_ribozyme(
    path: Path = DATA_DIR / "ribozyme.csv",
    phenotype: str = "ligase_fitness",
    log10_transform: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int, int, Dict[str, Any]]:
    """Bendixsen et al. (2019) PLOS Biology HDV/Ligase ribozyme intersection (2^14 = 16,384)."""
    assert phenotype in ("ligase_fitness", "hdv_fitness"), f"Unknown phenotype: {phenotype}"
    df = pd.read_csv(path)
    df = df.dropna(subset=["sequence", phenotype]).copy()
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper().str.replace("T", "U", regex=False)
    df = df.drop_duplicates(subset=["sequence"], keep="first").reset_index(drop=True)

    # Biallelic per site (q=2)
    seq_mat = np.array([list(s) for s in df["sequence"]])
    L = seq_mat.shape[1]
    alleles_per_pos = [sorted(np.unique(seq_mat[:, j]).tolist()) for j in range(L)]
    X_int = np.empty((len(df), L), dtype=np.int8)
    for j in range(L):
        mapping = {a: i for i, a in enumerate(alleles_per_pos[j])}
        X_int[:, j] = [mapping[a] for a in seq_mat[:, j]]

    # Use highest-fitness sequence as reference for Hamming distance
    wt_idx = int(df[phenotype].idxmax())
    wt_seq = str(df.loc[wt_idx, "sequence"])
    wt_int = X_int[wt_idx]
    hd = (X_int != wt_int[None, :]).sum(axis=1).astype(np.int32)

    raw_y = df[phenotype].to_numpy(dtype=np.float64)
    if log10_transform:
        pos_vals = raw_y[raw_y > 0]
        eps = float(np.min(pos_vals) * 0.5) if len(pos_vals) > 0 else 1e-6
        y = np.log10(np.maximum(raw_y, eps))
        y_min = float(np.log10(eps))
    else:
        y = raw_y
        y_min = 0.0

    meta = {
        "name": f"Ribozyme_{phenotype}_Bendixsen2019",
        "citation": "Bendixsen DP et al., PLOS Biology 17(6): e3000300 (2019); doi:10.1371/journal.pbio.3000300",
        "wt_seq_ref": wt_seq,
        "alleles_per_pos": alleles_per_pos,
        "phenotype_name": f"log10({phenotype})" if log10_transform else phenotype,
        "zero_count_raw": int((raw_y <= 0).sum()),
        "source_file": str(path),
        "notes": "Complete 2^14 biallelic RNA genotype space connecting HDV and class III ligase ribozymes.",
    }
    return X_int, hd, y, y_min, L, 2, meta


LOADERS = {
    "trpb_4site": load_trpb_4site,
    "phoq": load_phoq,
    "avgfp": load_avgfp,
    "mpsa": load_mpsa,
    "ribozyme_ligase": lambda: load_ribozyme(phenotype="ligase_fitness"),
    "ribozyme_hdv": lambda: load_ribozyme(phenotype="hdv_fitness"),
}


if __name__ == "__main__":
    print("Running smoke test on scripts/loaders.py ...\n")
    for key, fn in LOADERS.items():
        X_int, hd, y, y_min, L, q, meta = fn()
        uniq_hd, cnt_hd = np.unique(hd, return_counts=True)
        hd_dist = {int(k): int(v) for k, v in zip(uniq_hd, cnt_hd)}
        frac_le = float(np.mean(y <= y_min))
        n_uniq_gt = int(len(np.unique(X_int, axis=0)))
        assert X_int.shape == (len(y), L), f"Shape mismatch for {key}"
        assert len(hd) == len(y)
        assert not np.isnan(y).any(), f"NaNs in y for {key}"
        assert X_int.min() >= 0 and X_int.max() < q, f"Alphabet out of range for {key}"
        print(f"=== {key} ({meta['name']}) ===")
        print(f"  L={L}, q={q}, N={len(y)}, unique_genotypes={n_uniq_gt}")
        print(f"  phenotype={meta['phenotype_name']}: min={y.min():.4f}, max={y.max():.4f}, std={y.std():.4f}, y_min={y_min:.4f}, frac<=y_min={frac_le:.4f}")
        print(f"  HD dist: {hd_dist}")
        print(f"  citation: {meta['citation']}")
        print()
    print("ALL LOADER SMOKE TESTS PASSED!")
