# Identifier leakage probes for NetFlow-v2 intrusion detection benchmarks

Code and results for the paper "Measuring Identifier Leakage in NetFlow Intrusion Detection Benchmarks with Endpoint-Disjoint Probes" (ICAIIT).

The script trains controlled probes, one logistic regression per identifier channel on target-encoded values, and compares their ROC-AUC under a random split and under a split in which the channel values never appear on both sides. A probe on 39 statistical NetFlow fields serves as a control.

## Channels and splits

| Channel | Fields | Splits |
|---|---|---|
| Address (NF-UNSW-NB15-v2 only) | IPV4_SRC_ADDR, IPV4_DST_ADDR | random, source-disjoint, endpoint-disjoint |
| Port | L4_SRC_PORT, L4_DST_PORT | random, port-disjoint |
| Port range (IANA) | 0-1023, 1024-49151, 49152-65535 | random, cross-dataset |
| DNS transaction ID | DNS_QUERY_ID | random |

Every measurement is repeated with five seeds (0 to 4). A seed changes both the stratified sample (200,000 flows per dataset, 150,000 for the address probe) and the split.

## Data

The datasets are not included. They are available on Kaggle:

- NF-UNSW-NB15-v2, NF-BoT-IoT-v2, NF-CSE-CIC-IDS2018-v2 (parquet): https://www.kaggle.com/dhoogla
- NF-UNSW-NB15-v2 with IP address fields (CSV): https://www.kaggle.com/datasets/sankurisrinath/nf-unsw-nb15-v2csv

The NF-v2 datasets were published by Sarhan, Layeghy and Portmann, Mobile Networks and Applications, 2022, doi: 10.1007/s11036-021-01843-0.

## How to run

1. Create a Kaggle notebook and add the four datasets above as input.
2. Paste `probes_5seed.py` into one cell and run it. No GPU is needed, the run takes about 15-25 minutes.
3. To run elsewhere, install the requirements with `pip install -r requirements.txt` and change the paths in `PATHS`, `IP_CSV` and `OUT` at the top of the script.

## Output

- `results_probes_5seed.csv`, one row per experiment, dataset, split, feature and seed
- `results_probes_5seed_summary.csv`, mean and standard deviation over seeds

The files in `results/` are the outputs used in the paper.

## Licence

MIT
