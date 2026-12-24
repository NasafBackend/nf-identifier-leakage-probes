# === R8. ICAIIT reviziyasi uchun qo'shimcha tajribalar (mustaqil katak) ===
# Natija (/kaggle/working):
#   results_revision.csv          har bir urug' bo'yicha barcha zondlar
#   results_revision_summary.csv  o'rtacha, std, urug'lar soni
#   attack_dist_revision.csv      kesishmaydigan bo'linishlarda hujum turlari taqsimoti
#   dns_stats_revision.csv        DNS_QUERY_ID tahlili
#   control_features.csv          nazorat kanallari ro'yxati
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
# nazoratdan chiqariladigan, yorliq o'rnini bosishi mumkin bo'lgan maydonlar
NODNS = ["DNS_QUERY_ID"]
STRICT = ["DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE",
          "ICMP_TYPE", "ICMP_IPV4_TYPE", "MIN_TTL", "MAX_TTL"]

def clean(df):
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-1e12, 1e12)
    return df

def te(tr_k, tr_y, ev_k):                      # faqat o'qitish qismida moslanadi
    gm = float(tr_y.mean())
    g = pd.DataFrame({"k": tr_k, "y": tr_y}).groupby("k")["y"]
    enc = (g.sum() + M * gm) / (g.count() + M)
    return pd.Series(ev_k).map(enc).fillna(gm).to_numpy()

def probe(Xtr, ytr, Xev, yev):                 # standartlash faqat o'qitish qismida
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-6
    clf = LogisticRegression(max_iter=1000)    # lbfgs, L2, C=1.0
    p = clf.fit((Xtr - m) / s, ytr).predict_proba((Xev - m) / s)[:, 1]
    return float(roc_auc_score(yev, p)), float(average_precision_score(yev, p))

def ctrl_cols(df, drop=()):
    return [c for c in df.columns if c not in ID_COLS + ["Label", "Attack"] + list(drop)
            and pd.api.types.is_numeric_dtype(df[c])]

def ctrl_X(df, cols):
    return np.log1p(np.clip(df[cols].to_numpy(float), 0, None))

def enc_cols(df, cols, y, ti, ei):
    return (np.column_stack([te(df[c].values[ti], y[ti], df[c].values[ti]) for c in cols]),
            np.column_stack([te(df[c].values[ti], y[ti], df[c].values[ei]) for c in cols]))

def disjoint(df, a, b, seed):
    rng = np.random.default_rng(seed)
    vals = pd.concat([df[a], df[b]]).unique(); rng.shuffle(vals)
    A = set(vals[: len(vals) // 2])
    ai, bi = df[a].isin(A).to_numpy(), df[b].isin(A).to_numpy()
    return np.where(ai & bi)[0], np.where(~ai & ~bi)[0]

def matched_random(y, ti, ei, seed):
    # tasodifiy bo'linish, lekin hajmi va sinf soni kesishmaydigan bo'linish bilan bir xil
    rng = np.random.default_rng(seed + 1000)
    pos, neg = rng.permutation(np.where(y == 1)[0]), rng.permutation(np.where(y == 0)[0])
    ptr, pev = int(y[ti].sum()), int(y[ei].sum())
    ntr, nev = len(ti) - ptr, len(ei) - pev
    if ptr + pev > len(pos) or ntr + nev > len(neg):
        return None
    return (np.concatenate([pos[:ptr], neg[:ntr]]),
            np.concatenate([pos[ptr:ptr + pev], neg[ntr:ntr + nev]]))

def port_fix(p):
    # ba'zi parquet fayllarda port 16 bitli ishorali butun son sifatida saqlangan,
    # shuning uchun 32767 dan katta portlar manfiy ko'rinadi; ularni 0..65535 ga qaytaramiz
    return np.mod(np.asarray(p).astype(np.int64), 65536)

def port_range(p):
    p = port_fix(p)
    return np.where(p <= 1023, 0, np.where(p <= 49151, 1, 2))

def port_numeric(df, idx):
    # o'qitishda ko'rilmagan portlarga ham umumlashtira oladigan kodlash
    s, d = port_fix(df["L4_SRC_PORT"].values[idx]), port_fix(df["L4_DST_PORT"].values[idx])
    rs, rd = port_range(s), port_range(d)
    return np.column_stack([np.log1p(s), np.log1p(d)] +
                           [(rs == k).astype(float) for k in range(3)] +
                           [(rd == k).astype(float) for k in range(3)])

def prefix(ip, n):
    return ip.astype(str).str.split(".").str[:n].str.join(".")

rows, adist, dstats = [], [], []
def add(exp, ds, split, feat, seed, y, ti, ei, Xtr, Xev):
    if y[ti].sum() in (0, len(ti)) or y[ei].sum() in (0, len(ei)):
        print(f"  o'tkazildi: {exp}/{ds}/{split}/{feat} s={seed}"); return
    roc, pr = probe(Xtr, y[ti], Xev, y[ei])
    rows.append(dict(exp=exp, dataset=ds, split=split, feature=feat, seed=seed,
                     n_tr=len(ti), n_ev=len(ei), base_tr=round(float(y[ti].mean()), 4),
                     base_ev=round(float(y[ei].mean()), 4), roc_auc=round(roc, 4), pr_auc=round(pr, 4)))
    print(f"  {exp:6s} {ds:8s} {split:22s} {feat:14s} s={seed} ROC={roc:.4f} PR={pr:.4f}", flush=True)

def controls(exp, ds, split, seed, df, y, ti, ei, sets):
    for name, cols in sets.items():
        X = ctrl_X(df, cols)
        add(exp, ds, split, name, seed, y, ti, ei, X[ti], X[ei])

def attack_dist(exp, ds, split, seed, df, ti, ei):
    for side, idx in (("train", ti), ("eval", ei)):
        vc = df["Attack"].iloc[idx].value_counts()
        for k, v in vc.items():
            adist.append(dict(exp=exp, dataset=ds, split=split, seed=seed, side=side,
                              attack=k, count=int(v), share=round(v / len(idx), 4)))

feat_rows = []
# --- 1) Uch to'plam: port, DNS, nazorat variantlari ---
samples = {}
for ds, path in PATHS.items():
    full = clean(pd.read_parquet(path))
    sets = {"control": ctrl_cols(full), "control_noDNS": ctrl_cols(full, NODNS),
            "control_strict": ctrl_cols(full, STRICT)}
    for k, v in sets.items():
        feat_rows.append(dict(dataset=ds, set=k, n=len(v), features=" ".join(v)))
    neg = int((full["L4_SRC_PORT"] < 0).sum() + (full["L4_DST_PORT"] < 0).sum())
    print(ds, full.shape, {k: len(v) for k, v in sets.items()},
          "| port dtype:", full["L4_SRC_PORT"].dtype, "| manfiy port qiymatlari:", neg)
    feat_rows.append(dict(dataset=ds, set="port_dtype", n=neg, features=str(full["L4_SRC_PORT"].dtype)))
    for seed in SEEDS:
        frac = min(1.0, N_SAMPLE / len(full))
        df = full.groupby("Label", group_keys=False).sample(frac=frac, random_state=seed).reset_index(drop=True)
        y = df["Label"].astype(int).to_numpy()
        samples[(ds, seed)] = df
        idx = np.random.default_rng(seed).permutation(len(df)); h = len(df) // 2
        tr_r, ev_r = idx[:h], idx[h:]
        tr_d, ev_d = disjoint(df, "L4_SRC_PORT", "L4_DST_PORT", seed)
        # nazorat variantlari, tasodifiy va kesishmaydigan bo'linishda
        controls("port", ds, "random", seed, df, y, tr_r, ev_r, sets)
        controls("port", ds, "port-disjoint", seed, df, y, tr_d, ev_d, sets)
        # umumlashtira oladigan port kodlashi, kesishmaydigan bo'linishda
        add("port", ds, "port-disjoint", "port_numeric", seed, y, tr_d, ev_d,
            port_numeric(df, tr_d), port_numeric(df, ev_d))
        add("port", ds, "random", "port_numeric", seed, y, tr_r, ev_r,
            port_numeric(df, tr_r), port_numeric(df, ev_r))
        # hajmi va sinf soni bir xil tasodifiy bo'linish
        mr = matched_random(y, tr_d, ev_d, seed)
        if mr is not None:
            ti, ei = mr
            add("port", ds, "matched-random", "port", seed, y, ti, ei,
                *enc_cols(df, ["L4_SRC_PORT", "L4_DST_PORT"], y, ti, ei))
            controls("port", ds, "matched-random", seed, df, y, ti, ei, {"control": sets["control"]})
        attack_dist("port", ds, "port-disjoint", seed, df, tr_d, ev_d)
        # port diapazoni, to'plam ichida (tuzatilgan port qiymatlari bilan qayta hisob)
        df["SRC_RANGE"], df["DST_RANGE"] = port_range(df["L4_SRC_PORT"].values), port_range(df["L4_DST_PORT"].values)
        add("range", ds, "random", "port_range", seed, y, tr_r, ev_r,
            *enc_cols(df, ["SRC_RANGE", "DST_RANGE"], y, tr_r, ev_r))
        controls("range", ds, "random", seed, df.drop(columns=["SRC_RANGE", "DST_RANGE"]), y, tr_r, ev_r,
                 {"control": sets["control"]})
        # DNS_QUERY_ID tahlili
        q = df["DNS_QUERY_ID"].to_numpy()
        nz = q > 0
        dstats.append(dict(dataset=ds, seed=seed,
                           share_nonzero_benign=round(float(nz[y == 0].mean()), 4),
                           share_nonzero_attack=round(float(nz[y == 1].mean()), 4),
                           n_nonzero=int(nz.sum()), n_unique_nonzero=int(len(np.unique(q[nz]))),
                           top_nonzero_value_share=round(float(pd.Series(q[nz]).value_counts(normalize=True).iloc[0]) if nz.any() else 0.0, 4)))
        add("dns", ds, "random", "dns_query_id", seed, y, tr_r, ev_r,
            *enc_cols(df, ["DNS_QUERY_ID"], y, tr_r, ev_r))
        ind = nz.astype(float)[:, None]
        add("dns", ds, "random", "dns_is_nonzero", seed, y, tr_r, ev_r, ind[tr_r], ind[ev_r])
        nzi = np.where(nz)[0]
        if len(nzi) > 1000:
            p = np.random.default_rng(seed).permutation(nzi); hh = len(p) // 2
            add("dns", ds, "random-dns-only", "dns_query_id", seed, y, p[:hh], p[hh:],
                *enc_cols(df, ["DNS_QUERY_ID"], y, p[:hh], p[hh:]))
            qq = np.log1p(q.astype(float))[:, None]
            add("dns", ds, "random-dns-only", "dns_numeric", seed, y, p[:hh], p[hh:], qq[p[:hh]], qq[p[hh:]])
    del full

# --- 2) Port diapazoni va nazorat, to'plamlararo (6 yo'nalish) ---
for seed in SEEDS:
    for a in PATHS:
        for b in PATHS:
            if a == b: continue
            A, B = samples[(a, seed)], samples[(b, seed)]
            both = pd.concat([A, B], ignore_index=True)
            both["SRC_RANGE"] = port_range(both["L4_SRC_PORT"].values)
            both["DST_RANGE"] = port_range(both["L4_DST_PORT"].values)
            y = both["Label"].astype(int).to_numpy()
            ti, ei = np.arange(len(A)), np.arange(len(A), len(both))
            add("range", f"{a}>{b}", "cross", "port_range", seed, y, ti, ei,
                *enc_cols(both, ["SRC_RANGE", "DST_RANGE"], y, ti, ei))
            for name, drop in (("control", ()), ("control_noDNS", NODNS)):
                cols = [c for c in ctrl_cols(both, drop)]
                cols = [c for c in cols if c not in ("SRC_RANGE", "DST_RANGE")]
                X = ctrl_X(both, cols)
                add("range", f"{a}>{b}", "cross", name, seed, y, ti, ei, X[ti], X[ei])

# --- 3) IP-manzil, NF-UNSW-NB15-v2 ---
raw = clean(pd.read_csv(IP_CSV))
sets_ip = {"control": ctrl_cols(raw), "control_noDNS": ctrl_cols(raw, NODNS),
           "control_strict": ctrl_cols(raw, STRICT)}
for seed in SEEDS:
    df = raw.sample(frac=1, random_state=seed).head(N_IP).reset_index(drop=True)
    y = df["Label"].astype(int).to_numpy()
    for n, nm in ((3, "ip_prefix24"), (2, "ip_prefix16")):
        df[nm + "_src"], df[nm + "_dst"] = prefix(df["IPV4_SRC_ADDR"], n), prefix(df["IPV4_DST_ADDR"], n)
    tr_b, ev_b = disjoint(df, "IPV4_SRC_ADDR", "IPV4_DST_ADDR", seed)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df)); h = len(df) // 2
    for split, (ti, ei) in {"random": (idx[:h], idx[h:]), "endpoint-disjoint": (tr_b, ev_b)}.items():
        for nm in ("ip_prefix24", "ip_prefix16"):
            add("ip", "UNSW", split, nm, seed, y, ti, ei, *enc_cols(df, [nm + "_src", nm + "_dst"], y, ti, ei))
        controls("ip", "UNSW", split, seed, df, y, ti, ei, sets_ip)
    mr = matched_random(y, tr_b, ev_b, seed)
    if mr is not None:
        ti, ei = mr
        add("ip", "UNSW", "matched-random", "ip", seed, y, ti, ei,
            *enc_cols(df, ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"], y, ti, ei))
        controls("ip", "UNSW", "matched-random", seed, df, y, ti, ei, {"control": sets_ip["control"]})
    attack_dist("ip", "UNSW", "endpoint-disjoint", seed, df, tr_b, ev_b)
del raw

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "results_revision.csv"), index=False)
summ = (res.groupby(["exp", "dataset", "split", "feature"])
          .agg(roc_mean=("roc_auc", "mean"), roc_std=("roc_auc", "std"),
               pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std"),
               base_ev=("base_ev", "mean"), n_tr=("n_tr", "mean"), n_ev=("n_ev", "mean"),
               n_seeds=("seed", "count")).round(4).reset_index())
summ.to_csv(os.path.join(OUT, "results_revision_summary.csv"), index=False)
pd.DataFrame(adist).to_csv(os.path.join(OUT, "attack_dist_revision.csv"), index=False)
pd.DataFrame(dstats).to_csv(os.path.join(OUT, "dns_stats_revision.csv"), index=False)
pd.DataFrame(feat_rows).to_csv(os.path.join(OUT, "control_features.csv"), index=False)
print("SAQLANDI: results_revision*.csv, attack_dist_revision.csv, dns_stats_revision.csv, control_features.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(summ.to_string())
print(pd.DataFrame(dstats).groupby("dataset").mean(numeric_only=True).round(4).to_string())
