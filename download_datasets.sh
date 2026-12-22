#!/usr/bin/env bash
set -euo pipefail
mkdir -p data/pdb

echo "Downloading CR9114 & CR6261 (Phillips et al., eLife 2021)..."
curl -sL "https://cdn.elifesciences.org/articles/71393/elife-71393-fig1-data1-v3.csv" -o data/cr9114.csv
curl -sL "https://cdn.elifesciences.org/articles/71393/elife-71393-fig1-data2-v3.csv" -o data/cr6261.csv

echo "Downloading Omicron BA.1 RBD-ACE2 (Moulana et al., eLife 2022)..."
curl -sL "https://raw.githubusercontent.com/desai-lab/compensatory_epistasis_omicron/main/Titeseq/results/Kds/cleaned_Kds_RBD_ACE2.tsv" -o data/omicron_ace2.tsv

echo "Downloading Poelwijk mTagBFP2-GFP (Nature Comms 2019)..."
curl -sL "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-019-12130-8/MediaObjects/41467_2019_12130_MOESM8_ESM.xlsx" -o data/poelwijk_gfp.xlsx

echo "Downloading 3D Crystal Structures from RCSB PDB (4FQY for CR9114-H3, 3GBN for CR6261-H1)..."
curl -sL "https://files.rcsb.org/download/4FQY.pdb" -o data/pdb/4FQY.pdb
curl -sL "https://files.rcsb.org/download/3GBN.pdb" -o data/pdb/3GBN.pdb

echo "All datasets and PDB structures downloaded into data/."
