# Identifier leakage probes for NetFlow-v2 intrusion detection benchmarks

Code and results for the paper "Measuring Identifier Leakage in NetFlow Intrusion Detection Benchmarks with Endpoint-Disjoint Probes" (ICAIIT 2026, paper 101, revised version).

A probe is a logistic regression trained on one identifier channel. Its ROC-AUC under a random split is compared with its ROC-AUC under a split in which the channel values never appear on both sides. A probe on 39 statistical NetFlow fields serves as a control.

A probe that memorizes values through target encoding falls to ROC-AUC 0.5 under a value-disjoint split by construction, because every unseen value receives the training prior. The revised study therefore adds probes that can generalize to unseen values: /24 and /16 address prefixes and a numeric port encoding.

## Scripts

| File | Content |
|---|---|
| `probes_5seed.py` | First run (R7). Memorizing probes for address, port, port range and DNS_QUERY_ID; random, source-disjoint, endpoint-disjoint and port-disjoint splits |
| `probes_revision2.py` | Second revision run (R9). Reduced controls and TTL ablation for the port splits, DNS flows identified by port 53 or L7_PROTO, DNS splits with disjoint identifiers, address-block statistics, dataset checksums |
| `probes_revision.py` | Revision run (R8). Generalizing probes, control variants, matched-size random splits, attack-category distributions, DNS analysis, cross-dataset port range with control |

All scripts are self-contained Kaggle cells. Every measurement uses five seeds (0 to 4); a seed changes both the stratified sample (200,000 flows per dataset, 150,000 for addresses) and the split.

Probe settings: smoothed target encoding with m = 10, fitted on the training part only; standardization fitted on the training part only; scikit-learn `LogisticRegression` with the L-BFGS solver, L2 penalty, C = 1, `max_iter=1000`. Infinite and missing values are set to 0. The positive class is an attack flow (`Label = 1`).

## Data

The datasets are not included. They are available on Kaggle:

- NF-UNSW-NB15-v2, NF-BoT-IoT-v2, NF-CSE-CIC-IDS2018-v2 (Parquet): https://www.kaggle.com/dhoogla
- NF-UNSW-NB15-v2 with IP address fields (CSV): https://www.kaggle.com/datasets/sankurisrinath/nf-unsw-nb15-v2csv

The NF-v2 datasets were published by Sarhan, Layeghy and Portmann, Mobile Networks and Applications, 2022, doi: 10.1007/s11036-021-01843-0.

Note: in the NF-BoT-IoT-v2 Parquet file the port fields are stored as signed 16-bit integers, so ports above 32767 appear negative. All scripts map them back to 0..65535. The port-range values for NF-BoT-IoT-v2 in `results_probes_5seed*.csv` were computed before this correction and are superseded by `results_revision*.csv`.

## Results (`results/`)

| File | Content |
|---|---|
| `results_probes_5seed.csv`, `results_probes_5seed_summary.csv` | First run, per seed and summary |
| `results_revision.csv`, `results_revision_summary.csv` | Revision run, per seed and summary; ROC-AUC, PR-AUC, sizes and base rates of both sides |
| `attack_dist_revision.csv` | Attack-category counts on each side of every disjoint split |
| `dns_stats_revision.csv` | Share of flows with a DNS query by class, number of distinct identifiers |
| `r9_results.csv`, `r9_summary.csv` | Second revision run, per seed and summary; ROC-AUC, PR-AUC, sizes, attack counts and base rates |
| `r9_dns_indicators.csv`, `r9_dns_crosstab.csv` | DNS flows identified without DNS_QUERY_ID, compared with zero and non-zero identifiers, by class |
| `r9_ip_blocks.csv`, `r9_ip_block_pairs.csv`, `r9_ip_concentration.csv` | Flows, attacks and hosts of every /24 and /16 address block of NF-UNSW-NB15-v2 |
| `r9_files.csv` | File names, sizes, row counts, attack counts and SHA-256 checksums of the four input files |
| `control_features.csv` | Fields of the three control variants (39, 38 and 31 fields) |

## How to run

1. Create a Kaggle notebook and add the four datasets above as input.
2. Paste one script into a cell and run it. No GPU is needed.
3. To run elsewhere, install the requirements with `pip install -r requirements.txt` and change the paths at the top of the script.

## Licence

MIT
