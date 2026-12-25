# === R9. ICAIIT 2-reviziyasi uchun qo'shimcha hisoblar (mustaqil katak, GPU kerak emas) ===
# Natija: /kaggle/working/r9_results.zip (ichida 8 ta CSV)
import os, zipfile, hashlib, numpy as np, pandas as pd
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
DNS = ["DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER"]
FTP, ICMP, TTL = ["FTP_COMMAND_RET_CODE"], ["ICMP_TYPE", "ICMP_IPV4_TYPE"], ["MIN_TTL", "MAX_TTL"]
# qat'iy nazoratdagi farq qaysi maydonlardan kelishini ko'rsatadigan variantlar
VARIANTS = {"control": [], "control_strict": DNS + FTP + ICMP + TTL, "minus_TTL": TTL,
            "minus_DNS": DNS, "minus_ICMP": ICMP, "minus_FTP": FTP, "strict_plus_TTL": DNS + FTP + ICMP}

def clean(df):
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].replace([np.inf, -np.inf], 0.0).fillna(0.0).clip(-1e12, 1e12)
    return df
def te(tr_k, tr_y, ev_k):
    gm = float(tr_y.mean())
    g = pd.DataFrame({"k": tr_k, "y": tr_y}).groupby("k")["y"]
    return pd.Series(ev_k).map((g.sum() + M * gm) / (g.count() + M)).fillna(gm).to_numpy()
def enc(df, cols, y, ti, ei):
    return (np.column_stack([te(df[c].values[ti], y[ti], df[c].values[ti]) for c in cols]),
            np.column_stack([te(df[c].values[ti], y[ti], df[c].values[ei]) for c in cols]))
def probe(Xtr, ytr, Xev, yev):
    m, s = Xtr.mean(0), Xtr.std(0) + 1e-6
    p = LogisticRegression(max_iter=1000).fit((Xtr - m) / s, ytr).predict_proba((Xev - m) / s)[:, 1]
    return float(roc_auc_score(yev, p)), float(average_precision_score(yev, p))
def ctrl_X(df, drop):
    cols = [c for c in df.columns if c not in ID_COLS + ["Label", "Attack"] + list(drop)
            and pd.api.types.is_numeric_dtype(df[c])]
    return np.log1p(np.clip(df[cols].to_numpy(float), 0, None))
def disjoint(df, a, b, seed):
    rng = np.random.default_rng(seed)
    vals = pd.concat([df[a], df[b]]).unique(); rng.shuffle(vals)
    A = set(vals[: len(vals) // 2])
    ai, bi = df[a].isin(A).to_numpy(), df[b].isin(A).to_numpy()
    return np.where(ai & bi)[0], np.where(~ai & ~bi)[0]
def matched_random(y, ti, ei, seed):
    rng = np.random.default_rng(seed + 1000)
    pos, neg = rng.permutation(np.where(y == 1)[0]), rng.permutation(np.where(y == 0)[0])
    ptr, pev = int(y[ti].sum()), int(y[ei].sum())
    ntr, nev = len(ti) - ptr, len(ei) - pev
    if ptr + pev > len(pos) or ntr + nev > len(neg): return None
    return (np.concatenate([pos[:ptr], neg[:ntr]]), np.concatenate([pos[ptr:ptr + pev], neg[ntr:ntr + nev]]))
def port_fix(p): return np.mod(np.asarray(p).astype(np.int64), 65536)
def port_range(p): return np.where(p <= 1023, 0, np.where(p <= 49151, 1, 2))
def port_numeric(df, idx):
    s, d = port_fix(df["L4_SRC_PORT"].values[idx]), port_fix(df["L4_DST_PORT"].values[idx])
    return np.column_stack([np.log1p(s), np.log1p(d)] + [(port_range(s) == k).astype(float) for k in range(3)]
                           + [(port_range(d) == k).astype(float) for k in range(3)])
def prefix(ip, n): return ip.astype(str).str.split(".").str[:n].str.join(".")
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()

rows, dns_tab, dns_cls, files = [], [], [], []
def add(exp, ds, split, feat, seed, y, ti, ei, Xtr, Xev):
    if y[ti].sum() in (0, len(ti)) or y[ei].sum() in (0, len(ei)):
        print(f"  o'tkazildi: {exp}/{ds}/{split}/{feat} s={seed}"); return
    roc, pr = probe(Xtr, y[ti], Xev, y[ei])
    rows.append(dict(exp=exp, dataset=ds, split=split, feature=feat, seed=seed, n_tr=len(ti), n_ev=len(ei),
                     att_tr=int(y[ti].sum()), att_ev=int(y[ei].sum()), base_tr=round(float(y[ti].mean()), 4),
                     base_ev=round(float(y[ei].mean()), 4), roc_auc=round(roc, 4), pr_auc=round(pr, 4)))
    print(f"  {exp:5s} {ds:5s} {split:15s} {feat:16s} s={seed} ROC={roc:.4f} PR={pr:.4f}", flush=True)

for ds, path in PATHS.items():
    full = clean(pd.read_parquet(path))
    files.append(dict(dataset=ds, file=os.path.basename(path), bytes=os.path.getsize(path), rows=len(full),
                      columns=full.shape[1], attack_flows=int(full["Label"].astype(int).sum()), sha256=sha(path)))
    print(ds, full.shape)
    # --- A) DNS oqimlarini DNS_QUERY_ID dan mustaqil aniqlash (to'liq to'plamda) ---
    y = full["Label"].astype(int).to_numpy()
    p53 = (port_fix(full["L4_SRC_PORT"]) == 53) | (port_fix(full["L4_DST_PORT"]) == 53)
    l7 = np.floor(full["L7_PROTO"].to_numpy(float)) == 5              # nDPI, 5 = DNS
    qid, qtype = np.mod(full["DNS_QUERY_ID"].to_numpy(float), 65536), full["DNS_QUERY_TYPE"].to_numpy(float)
    sig = {"port53": p53, "l7_dns": l7, "query_type_nonzero": qtype != 0, "query_id_nonzero": qid != 0,
           "port53_or_l7": p53 | l7}
    for nm, s in sig.items():
        dns_cls.append(dict(dataset=ds, indicator=nm, n=int(s.sum()), share_benign=round(float(s[y == 0].mean()), 5),
                            share_attack=round(float(s[y == 1].mean()), 5),
                            n_id_zero=int((s & (qid == 0)).sum()), n_id_nonzero=int((s & (qid != 0)).sum()),
                            id_nonzero_outside=int((~s & (qid != 0)).sum())))
    t = pd.DataFrame(dict(port53=p53, l7_dns=l7, qtype_nonzero=qtype != 0, id_nonzero=qid != 0, Label=y))
    t = t.groupby(list(t.columns)).size().reset_index(name="flows"); t.insert(0, "dataset", ds); dns_tab.append(t)
    del t, p53, l7, qid, qtype, sig
    # --- B) zondlar ---
    for seed in SEEDS:
        df = full.groupby("Label", group_keys=False).sample(frac=min(1.0, N_SAMPLE / len(full)), random_state=seed).reset_index(drop=True)
        y = df["Label"].astype(int).to_numpy()
        idx = np.random.default_rng(seed).permutation(len(df)); h = len(df) // 2
        tr_r, ev_r = idx[:h], idx[h:]
        tr_d, ev_d = disjoint(df, "L4_SRC_PORT", "L4_DST_PORT", seed)
        mr = matched_random(y, tr_d, ev_d, seed)
        splits = {"random": (tr_r, ev_r), "port-disjoint": (tr_d, ev_d)}
        if mr is not None: splits["matched-random"] = mr
        var = VARIANTS if ds == "UNSW" else {k: VARIANTS[k] for k in ("control", "control_strict")}
        for v, drop in var.items():
            X = ctrl_X(df, drop)
            for sp, (ti, ei) in splits.items(): add("port", ds, sp, v, seed, y, ti, ei, X[ti], X[ei])
        for sp, (ti, ei) in splits.items():
            add("port", ds, sp, "port_memorizing", seed, y, ti, ei, *enc(df, ["L4_SRC_PORT", "L4_DST_PORT"], y, ti, ei))
            add("port", ds, sp, "port_numeric", seed, y, ti, ei, port_numeric(df, ti), port_numeric(df, ei))
        # DNS: mustaqil belgi, bir xil baholash qismida ulushlar bilan birga
        s = ((port_fix(df["L4_SRC_PORT"]) == 53) | (port_fix(df["L4_DST_PORT"]) == 53)
             | (np.floor(df["L7_PROTO"].to_numpy(float)) == 5))
        q = np.mod(df["DNS_QUERY_ID"].to_numpy(float), 65536)   # int16 da manfiy bo'lib qolgan bo'lsa
        for nm, b in (("id_nonzero", q != 0), ("dns_flow_port_or_l7", s)):
            b = b.astype(float)[:, None]; add("dns", ds, "random", nm, seed, y, tr_r, ev_r, b[tr_r], b[ev_r])
            rows[-1].update(ev_share_benign=round(float(b[ev_r][y[ev_r] == 0].mean()), 5),
                            ev_share_attack=round(float(b[ev_r][y[ev_r] == 1].mean()), 5))
        # DNS oqimlari ichida, tasodifiy va identifikatorlari kesishmaydigan bo'linish
        k = np.where(s)[0]
        if len(k) > 1000:
            rg = np.random.default_rng(seed); p = rg.permutation(k); hh = len(p) // 2
            u = rg.permutation(np.unique(q[k])); inA = np.isin(q[k], u[: len(u) // 2])
            num = np.log1p(q)[:, None]
            for sp, (ti, ei) in {"dns-random": (p[:hh], p[hh:]), "dns-id-disjoint": (k[inA], k[~inA])}.items():
                add("dns", ds, sp, "id_memorizing", seed, y, ti, ei, *enc(df, ["DNS_QUERY_ID"], y, ti, ei))
                add("dns", ds, sp, "id_numeric", seed, y, ti, ei, num[ti], num[ei])
    del full

# --- C) Manzil bloklari tuzilishi, NF-UNSW-NB15-v2 ---
raw = clean(pd.read_csv(IP_CSV))
files.append(dict(dataset="UNSW_IP", file=os.path.basename(IP_CSV), bytes=os.path.getsize(IP_CSV), rows=len(raw),
                  columns=raw.shape[1], attack_flows=int(raw["Label"].astype(int).sum()), sha256=sha(IP_CSV)))
blocks, conc = [], []
for side, c in (("src", "IPV4_SRC_ADDR"), ("dst", "IPV4_DST_ADDR")):
    for n, nm in ((3, "/24"), (2, "/16")):
        g = pd.DataFrame(dict(block=prefix(raw[c], n), host=raw[c].astype(str), p24=prefix(raw[c], 3), y=raw["Label"].astype(int)))
        a = g.groupby("block").agg(flows=("y", "size"), attacks=("y", "sum"), hosts=("host", "nunique"),
                                   n_24=("p24", "nunique")).reset_index()
        a["attack_share"] = (a.attacks / a.flows).round(5); a.insert(0, "level", nm); a.insert(0, "side", side); blocks.append(a)
        T, AT = a.flows.sum(), a.attacks.sum()
        lo, hi = a.attack_share <= .01, a.attack_share >= .99
        conc.append(dict(side=side, level=nm, n_blocks=len(a), max_24_per_block=int(a.n_24.max()), blocks_with_attacks=int((a.attacks > 0).sum()),
                         flows_in_blocks_le1pct=round(float(a.flows[lo].sum() / T), 5), flows_in_blocks_ge99pct=round(float(a.flows[hi].sum() / T), 5),
                         attacks_in_top_block=round(float(a.attacks.max() / AT), 5)))
pair = raw.assign(b=prefix(raw["IPV4_SRC_ADDR"], 3) + " > " + prefix(raw["IPV4_DST_ADDR"], 3), y=raw["Label"].astype(int))
pair = pair.groupby("b").agg(flows=("y", "size"), attacks=("y", "sum")).reset_index()
pair["attack_share"] = (pair.attacks / pair.flows).round(5); pair = pair.sort_values("flows", ascending=False)
for seed in SEEDS:
    df = raw.sample(frac=1, random_state=seed).head(N_IP).reset_index(drop=True); y = df["Label"].astype(int).to_numpy()
    for n, nm in ((3, "p24"), (2, "p16")):
        df[nm + "s"], df[nm + "d"] = prefix(df["IPV4_SRC_ADDR"], n), prefix(df["IPV4_DST_ADDR"], n)
    tb, eb = disjoint(df, "IPV4_SRC_ADDR", "IPV4_DST_ADDR", seed)
    pt, pe = disjoint(df, "p24s", "p24d", seed)
    sp = {"endpoint-disjoint": (tb, eb), "block24-disjoint": (pt, pe)}
    mr = matched_random(y, tb, eb, seed)
    if mr is not None: sp["matched-random"] = mr
    for s, (ti, ei) in sp.items():
        if len(ti) < 100 or len(ei) < 100: print("  kichik:", s, len(ti), len(ei)); continue
        for nm in ("p24", "p16"): add("ip", "UNSW", s, nm, seed, y, ti, ei, *enc(df, [nm + "s", nm + "d"], y, ti, ei))
        for v in ("control", "control_strict"):
            X = ctrl_X(df, VARIANTS[v]); add("ip", "UNSW", s, v, seed, y, ti, ei, X[ti], X[ei])

res = pd.DataFrame(rows)
summ = (res.groupby(["exp", "dataset", "split", "feature"]).agg(roc_mean=("roc_auc", "mean"), roc_std=("roc_auc", "std"),
        pr_mean=("pr_auc", "mean"), pr_std=("pr_auc", "std"), base_ev=("base_ev", "mean"), n_tr=("n_tr", "mean"),
        n_ev=("n_ev", "mean"), n_seeds=("seed", "count")).round(4).reset_index())
tabs = {"r9_results.csv": res, "r9_summary.csv": summ, "r9_dns_crosstab.csv": pd.concat(dns_tab), "r9_dns_indicators.csv": pd.DataFrame(dns_cls),
        "r9_ip_blocks.csv": pd.concat(blocks), "r9_ip_concentration.csv": pd.DataFrame(conc), "r9_ip_block_pairs.csv": pair, "r9_files.csv": pd.DataFrame(files)}
with zipfile.ZipFile(os.path.join(OUT, "r9_results.zip"), "w", zipfile.ZIP_DEFLATED) as z:
    for k, v in tabs.items():
        v.to_csv(os.path.join(OUT, k), index=False); z.write(os.path.join(OUT, k), k)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 40)
for k in ("r9_summary.csv", "r9_dns_indicators.csv", "r9_ip_concentration.csv", "r9_files.csv"): print("\n==", k); print(tabs[k].to_string())
print("\nTAYYOR: /kaggle/working/r9_results.zip")
