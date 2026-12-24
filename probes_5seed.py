# === R7. ICAIIT maqolasi uchun zondlar, 5 urug' (mustaqil katak) ===
# Hech qaysi oldingi katakka tayanmaydi. Natija:
#   /kaggle/working/results_probes_5seed.csv          (har bir urug' alohida)
#   /kaggle/working/results_probes_5seed_summary.csv  (o'rtacha, std, urug'lar soni)
import os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

OUT = "/kaggle/working"
PATHS = {
    "UNSW": "/kaggle/input/datasets/dhoogla/nfunswnb15v2/NF-UNSW-NB15-V2.parquet",
    "BoT":  "/kaggle/input/datasets/dhoogla/nfbotiotv2/NF-BoT-IoT-V2.parquet",
    "IDS":  "/kaggle/input/datasets/dhoogla/nfcsecicids2018v2/NF-CSE-CIC-IDS2018-V2.parquet",
}
IP_CSV = "/kaggle/input/datasets/sankurisrinath/nf-unsw-nb15-v2csv/NF-UNSW-NB15-v2.csv"
SEEDS = [0, 1, 2, 3, 4]
N_SAMPLE, N_IP, M = 200_000, 150_000, 10.0
ID_COLS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT"]

def clean(df):
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], 0.0).clip(-1e12, 1e12)
    return df

def te(tr_k, tr_y, ev_k):
    gm = float(tr_y.mean())
    g = pd.DataFrame({"k": tr_k, "y": tr_y}).groupby("k")["y"]
    enc = (g.sum() + M * gm) / (g.count() + M)
    return pd.Series(ev_k).map(enc).fillna(gm).to_numpy()

def probe(Xtr, ytr, Xev, yev):
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-6
    p = LogisticRegression(max_iter=1000).fit((Xtr - m) / s, ytr).predict_proba((Xev - m) / s)[:, 1]
    return float(roc_auc_score(yev, p)), float(average_precision_score(yev, p))

def stats_X(df):
    cols = [c for c in df.columns if c not in ID_COLS + ["Label", "Attack"]
            and pd.api.types.is_numeric_dtype(df[c])]
    return np.log1p(np.clip(df[cols].to_numpy(float), 0, None)), len(cols)

def enc_cols(df, cols, y, ti, ei):
    return (np.column_stack([te(df[c].values[ti], y[ti], df[c].values[ti]) for c in cols]),
            np.column_stack([te(df[c].values[ti], y[ti], df[c].values[ei]) for c in cols]))

def disjoint(df, a, b, seed):
    rng = np.random.default_rng(seed)
    vals = pd.concat([df[a], df[b]]).unique(); rng.shuffle(vals)
    A = set(vals[: len(vals) // 2])
    ai, bi = df[a].isin(A).to_numpy(), df[b].isin(A).to_numpy()
    return np.where(ai & bi)[0], np.where(~ai & ~bi)[0]

def port_range(p):
    # NF-BoT-IoT-v2 Parquet stores ports as signed 16-bit integers; map back to 0..65535
    p = np.mod(np.asarray(p).astype(np.int64), 65536)
    return np.where(p <= 1023, 0, np.where(p <= 49151, 1, 2))

rows = []
def add(exp, ds, split, feat, seed, y, ti, ei, Xtr, Xev, extra=None):
    if y[ti].sum() in (0, len(ti)) or y[ei].sum() in (0, len(ei)):
        print(f"  o'tkazildi: {exp}/{ds}/{split}/{feat} seed={seed} (bir tomonda bitta sinf)"); return
    roc, pr = probe(Xtr, y[ti], Xev, y[ei])
    rows.append(dict(exp=exp, dataset=ds, split=split, feature=feat, seed=seed,
                     n_tr=len(ti), n_ev=len(ei), base_tr=round(float(y[ti].mean()), 4),
                     base_ev=round(float(y[ei].mean()), 4), roc_auc=round(roc, 4), pr_auc=round(pr, 4)))
    print(f"  {exp:6s} {ds:5s} {split:18s} {feat:11s} s={seed} ROC={roc:.4f} PR={pr:.4f}", flush=True)

# --- 1) Port, port diapazoni va DNS_QUERY_ID zondlari, uch to'plam ---
samples = {}
for ds, path in PATHS.items():
    full = clean(pd.read_parquet(path))
    print(ds, full.shape, "| stat. ustunlar:", stats_X(full.head(5))[1])
    for seed in SEEDS:
        frac = min(1.0, N_SAMPLE / len(full))
        df = full.groupby("Label", group_keys=False).sample(frac=frac, random_state=seed).reset_index(drop=True)
        y = df["Label"].astype(int).to_numpy()
        Xs, _ = stats_X(df)
        df["SRC_RANGE"], df["DST_RANGE"] = port_range(df["L4_SRC_PORT"].values), port_range(df["L4_DST_PORT"].values)
        samples[(ds, seed)] = df[["L4_SRC_PORT", "L4_DST_PORT", "SRC_RANGE", "DST_RANGE", "Label"]].copy()
        idx = np.random.default_rng(seed).permutation(len(df)); h = len(df) // 2
        tr_r, ev_r = idx[:h], idx[h:]
        tr_d, ev_d = disjoint(df, "L4_SRC_PORT", "L4_DST_PORT", seed)
        for split, (ti, ei) in {"random": (tr_r, ev_r), "port-disjoint": (tr_d, ev_d)}.items():
            add("port", ds, split, "port", seed, y, ti, ei, *enc_cols(df, ["L4_SRC_PORT", "L4_DST_PORT"], y, ti, ei))
            add("port", ds, split, "control", seed, y, ti, ei, Xs[ti], Xs[ei])
        add("range", ds, "random", "port_range", seed, y, tr_r, ev_r, *enc_cols(df, ["SRC_RANGE", "DST_RANGE"], y, tr_r, ev_r))
        if "DNS_QUERY_ID" in df.columns:
            add("dns", ds, "random", "dns_query_id", seed, y, tr_r, ev_r, *enc_cols(df, ["DNS_QUERY_ID"], y, tr_r, ev_r))
    del full

# --- 2) Port diapazoni, to'plamlararo (bir to'plamda o'qitish, boshqasida baholash) ---
for seed in SEEDS:
    for a in PATHS:
        for b in PATHS:
            if a == b: continue
            A, B = samples[(a, seed)], samples[(b, seed)]
            both = pd.concat([A, B], ignore_index=True)
            y = both["Label"].astype(int).to_numpy()
            ti, ei = np.arange(len(A)), np.arange(len(A), len(both))
            add("range", f"{a}>{b}", "cross", "port_range", seed, y, ti, ei,
                *enc_cols(both, ["SRC_RANGE", "DST_RANGE"], y, ti, ei))

# --- 3) IP-manzil zondi, NF-UNSW-NB15-v2 (IP ustunli CSV) ---
raw = clean(pd.read_csv(IP_CSV))
for seed in SEEDS:
    df = raw.sample(frac=1, random_state=seed).head(N_IP).reset_index(drop=True)
    y = df["Label"].astype(int).to_numpy()
    Xs, _ = stats_X(df)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df)); h = len(df) // 2
    src = np.array(df["IPV4_SRC_ADDR"].unique(), dtype=object); rng.shuffle(src)
    g = df["IPV4_SRC_ADDR"].isin(set(src[: len(src) // 2])).to_numpy()
    tr_b, ev_b = disjoint(df, "IPV4_SRC_ADDR", "IPV4_DST_ADDR", seed)
    for split, (ti, ei) in {"random": (idx[:h], idx[h:]),
                            "source-disjoint": (np.where(g)[0], np.where(~g)[0]),
                            "endpoint-disjoint": (tr_b, ev_b)}.items():
        add("ip", "UNSW", split, "ip", seed, y, ti, ei, *enc_cols(df, ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"], y, ti, ei))
        add("ip", "UNSW", split, "control", seed, y, ti, ei, Xs[ti], Xs[ei])
del raw

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "results_probes_5seed.csv"), index=False)
summ = (res.groupby(["exp", "dataset", "split", "feature"])
          .agg(roc_mean=("roc_auc", "mean"), roc_std=("roc_auc", "std"),
               pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std"),
               base_ev=("base_ev", "mean"), n_ev=("n_ev", "mean"), n_seeds=("seed", "count"))
          .round(4).reset_index())
summ.to_csv(os.path.join(OUT, "results_probes_5seed_summary.csv"), index=False)
print("SAQLANDI: results_probes_5seed.csv va results_probes_5seed_summary.csv")
summ
