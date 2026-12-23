# Explainable machine learning for three-hour-ahead fog prediction: Ivato (FMMI), Dhaka (VGHS), Bogota (SKBO)
# Main analysis. Data: hourly METAR, IEM ASOS archive. Fog = visibility < 1 km with FG in the weather codes.
# Run:  python multi_airport.py            (per-airport periods: FMMI 2012-, VGHS 2016-, SKBO 2010-)
#       python multi_airport.py --common   (same 2016-2025 window for all three, sensitivity check)
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")

import os
# ---- data and output folders (relative to this file; see README) -------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.join(_HERE, "data", "")       # folder with the METAR and Open-Meteo CSV files
OUT = os.path.join(_HERE, "results", "")   # all tables and figures are written here
os.makedirs(OUT, exist_ok=True)
AIRPORTS = {
    "FMMI": dict(file="FMMI_2005_2025.csv", on_hour=False, label="Ivato", start=2012),
    "VGHS": dict(file="VGHS_2005_2025.csv", on_hour=True, label="Dhaka", start=2016),
    "SKBO": dict(file="SKBO_2005_2025.csv", on_hour=False, label="Bogota", start=2010),
}
FEATURES = ['temp_c', 'dewp_c', 'dew_dep', 'relh', 'sknt', 'alti', 'vis_km', 'fog', 'cloud_cover',
            'skyl1', 'wind_var', 'wind_u', 'wind_v', 'hour_sin', 'hour_cos', 'month_sin', 'month_cos']
LAGS = False
LAG_BASE = ["dew_dep", "temp_c", "relh", "alti", "vis_km"]
LAG_FEATURES = [f"d{k}h_{v}" for v in LAG_BASE for k in (1, 3)] + ["fog_past3h"]
GRID = np.arange(0.05, 0.9995, 0.001)
H = 3
COUNTS = {}


def prepare(code):
    cfg = AIRPORTS[code]
    d = pd.read_csv(UP + cfg["file"], na_values="M", low_memory=False)
    d = d[["valid", "tmpf", "dwpf", "relh", "drct", "sknt", "alti", "vsby", "skyc1", "skyl1", "wxcodes", "metar"]]
    d["valid"] = pd.to_datetime(d["valid"], format="%Y-%m-%d %H:%M")
    d = d[d["valid"].dt.year >= cfg["start"]]
    n = {"1 raw reports in window": len(d)}
    if cfg["on_hour"]:
        d = d[d["valid"].dt.minute == 0]
    n["2 on-the-hour reports"] = len(d)
    d["temp_c"] = (d["tmpf"] - 32) * 5 / 9
    d["dewp_c"] = (d["dwpf"] - 32) * 5 / 9
    d["vis_km"] = d["vsby"] * 1.609344
    d["dew_dep"] = d["temp_c"] - d["dewp_c"]
    d = d.drop(columns=["tmpf", "dwpf", "vsby"])
    d["month"] = d["valid"].dt.month
    d["hour"] = d["valid"].dt.hour
    d["fog"] = (d["vis_km"] < 1) & d["wxcodes"].fillna("").str.contains("FG")
    fog_at = d.drop_duplicates("valid").set_index("valid")["fog"]
    d = d.sort_values("valid")
    if LAGS:
        u = d.drop_duplicates("valid").set_index("valid")
        for v in LAG_BASE:
            for k in (1, 3):
                prev = u[v].reindex(d["valid"] - pd.Timedelta(hours=k)).values
                d[f"d{k}h_{v}"] = d[v].values - prev
        past = [u["fog"].astype(float).reindex(d["valid"] - pd.Timedelta(hours=k)).values for k in (1, 2, 3)]
        d["fog_past3h"] = np.nanmax(np.vstack(past), axis=0)
        d.loc[np.isnan(np.vstack(past)).all(axis=0), "fog_past3h"] = np.nan
    d["fog_in_h"] = d["fog"].shift(-H)
    d["gap"] = d["valid"].shift(-H) - d["valid"]
    d = d[d["gap"] == pd.Timedelta(hours=H)]
    n["3 exact 3-h pairs"] = len(d)
    d["fog_in_h"] = d["fog_in_h"].astype(int)
    d = d[d["skyc1"] != "///"]
    n["4 after removing '///' cloud"] = len(d)
    d["skyc1"] = d["skyc1"].str.strip()
    d["cloud_cover"] = d["skyc1"].map({'NSC': 0, 'CLR': 0, 'FEW': 1, 'SCT': 2, 'BKN': 3, 'OVC': 4, 'VV': 5}).fillna(0)
    d["skyl1"] = d["skyl1"].fillna(10000)
    d["wind_var"] = d["drct"].isna().astype(int)
    rad = np.radians(d["drct"].fillna(0))
    d["wind_u"] = d["sknt"] * np.sin(rad) * (1 - d["wind_var"])
    d["wind_v"] = d["sknt"] * np.cos(rad) * (1 - d["wind_var"])
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12)
    d["fog"] = d["fog"].astype(int)
    feats = FEATURES + (LAG_FEATURES if LAGS else [])
    d = d.dropna(subset=feats)
    n["5 after removing missing values"] = len(d)
    n["fog targets (fog at t+3 h)"] = int(d["fog_in_h"].sum())
    COUNTS[code] = n
    return d, fog_at


def counts(y, p):
    y = np.asarray(y); p = np.asarray(p)
    return np.array([((y == 1) & (p == 1)).sum(), ((y == 1) & (p == 0)).sum(), ((y == 0) & (p == 1)).sum()])


def csi_of(c):
    s = c.sum()
    return c[0] / s if s > 0 else np.nan


def best_thr(prob, y, grid=GRID):
    y = np.asarray(y)
    pos = np.sort(prob[y == 1]); neg = np.sort(prob[y == 0])
    tp = len(pos) - np.searchsorted(pos, grid, "left")
    fp = len(neg) - np.searchsorted(neg, grid, "left")
    fn = len(pos) - tp
    den = tp + fp + fn
    c = np.where(den > 0, tp / np.maximum(den, 1), 0)
    i = int(np.argmax(c))
    return grid[i], c[i]


def mk_xgb(depth, lr, w):
    return XGBClassifier(n_estimators=300, max_depth=depth, learning_rate=lr, subsample=0.8, colsample_bytree=0.8,
                         scale_pos_weight=w, eval_metric="logloss", random_state=42, n_jobs=2)


def run(code):
    lab = AIRPORTS[code]["label"]
    d, fog_at = prepare(code)
    FEATS = FEATURES + (LAG_FEATURES if LAGS else [])
    X = d[FEATS]; y = d["fog_in_h"]; year = d["valid"].dt.year
    tr, va, te = year <= 2021, year == 2022, year >= 2023
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], np.asarray(y[te])
    print(f"\n===== {code} ({lab}) =====")
    print("rows", len(d), "fog targets", int(y.sum()), "| test rows", len(yte), "test events", int(yte.sum()))
    w = (ytr == 0).sum() / (ytr == 1).sum()

    # ---- settings chosen by expanding-window CV (threshold-free: PR-AUC) over folds up to 2022
    first_year = int(year.min())
    folds = [v for v in range(first_year + 2, 2023)]
    cv = {}
    for depth in [3, 4, 6]:
        for lr in [0.05, 0.1]:
            aps = []
            for v in folds:
                a, b = year < v, year == v
                if y[a].sum() == 0 or y[b].sum() == 0:
                    continue
                m = mk_xgb(depth, lr, (y[a] == 0).sum() / (y[a] == 1).sum()).fit(X[a], y[a])
                aps.append(average_precision_score(y[b], m.predict_proba(X[b])[:, 1]))
            cv[(depth, lr)] = (np.mean(aps), len(aps))
    best_set = max(cv, key=lambda k: cv[k][0])
    print("CV (mean PR-AUC over folds):", {k: round(v[0], 3) for k, v in cv.items()}, "folds:", cv[best_set][1])
    print("chosen settings:", best_set)

    # ---- models
    probs_va, probs_te, thr, models = {}, {}, {}, {}
    models["LR"] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(Xtr, ytr)
    models["RF"] = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=2).fit(Xtr, ytr)
    models["XGB"] = mk_xgb(3, 0.05, w).fit(Xtr, ytr)   # settings picked by the multi-year CV above (same at all airports)
    pred = {"Persistence": Xte["fog"].astype(int).values}
    clim = d[tr].groupby(["month", "hour"])["fog_in_h"].mean()
    def clim_p(rows):
        return clim.reindex(pd.MultiIndex.from_arrays([rows["month"], rows["hour"]])).fillna(ytr.mean()).values
    probs_va["Clim"], probs_te["Clim"] = clim_p(d[va]), clim_p(d[te])
    thr["Clim"], _ = best_thr(probs_va["Clim"], yva)
    pred["Clim"] = (probs_te["Clim"] >= thr["Clim"]).astype(int)
    for k, m in models.items():
        probs_va[k] = m.predict_proba(Xva)[:, 1]
        probs_te[k] = m.predict_proba(Xte)[:, 1]
        thr[k], _ = best_thr(probs_va[k], yva)
        pred[k] = (probs_te[k] >= thr[k]).astype(int)

    # ---- rule-based baseline (dew-point depression and wind), thresholds picked on 2022 like the others
    best = (None, -1)
    for a in [0.5, 1, 1.5, 2, 3, 4]:
        for b in [2, 3, 5, 8, 10]:
            c = csi_of(counts(yva, ((Xva["dew_dep"] <= a) & (Xva["sknt"] <= b)).astype(int)))
            if c > best[1]:
                best = ((a, b), c)
    a, b = best[0]
    pred["Rule"] = ((Xte["dew_dep"] <= a) & (Xte["sknt"] <= b)).astype(int).values
    print(f"rule: dew-point depression <= {a} C and wind <= {b} kt (2022 CSI {best[1]:.3f})")

    # ---- table on test years
    base = ytr.mean()
    bs_clim = np.mean((yte - base) ** 2)
    rows = []
    order = ["Persistence", "Clim", "Rule", "LR", "RF", "XGB"]
    for k in order:
        c = counts(yte, pred[k])
        r = dict(airport=code, model=k, hits=int(c[0]), misses=int(c[1]), false_alarms=int(c[2]),
                 POD=c[0] / (c[0] + c[1]), FAR=c[2] / (c[0] + c[2]) if (c[0] + c[2]) else np.nan, CSI=csi_of(c))
        if k in probs_te:
            iso = IsotonicRegression(out_of_bounds="clip").fit(probs_va[k], yva)
            r["PR_AUC"] = average_precision_score(yte, probs_te[k])
            r["Brier_cal"] = np.mean((iso.predict(probs_te[k]) - yte) ** 2)
            r["BSS"] = 1 - r["Brier_cal"] / bs_clim
        else:
            r["PR_AUC"] = r["Brier_cal"] = r["BSS"] = np.nan
        r["threshold"] = thr.get(k, np.nan)
        rows.append(r)
    tab = pd.DataFrame(rows)
    print("PR-AUC no-skill (base rate in test):", round(yte.mean(), 4))
    print(tab.round(3).to_string(index=False))

    # ---- POD-FAR trade-off (XGB)
    def pf(p, yy, t):
        c = counts(yy, (p >= t).astype(int))
        return c, c[0] / (c[0] + c[1]), (c[2] / (c[0] + c[2]) if (c[0] + c[2]) else np.nan), csi_of(c)
    curve = []
    for t in np.round(np.arange(0.50, 0.9995, 0.0025), 4):
        c, pod, far, cs = pf(probs_te["XGB"], yte, t)
        curve.append(dict(airport=code, threshold=t, POD=pod, FAR=far, CSI=cs))
    curve = pd.DataFrame(curve)
    ops = []
    pv = probs_va["XGB"]
    choices = [("Max CSI (main)", thr["XGB"])]
    for target in (0.6, 0.5, 0.4):
        ok = [t for t in GRID if (lambda c: (c[0] + c[2]) > 0 and c[2] / (c[0] + c[2]) <= target)(counts(yva, (pv >= t).astype(int)))]
        choices.append((f"FAR <= {target} on 2022", ok[0] if ok else None))
    for lab_, t in choices:
        if t is None:
            ops.append(dict(airport=code, operating_point=lab_, threshold=np.nan)); continue
        c, pod, far, cs = pf(probs_te["XGB"], yte, t)
        ops.append(dict(airport=code, operating_point=lab_, threshold=t, hits=int(c[0]), misses=int(c[1]),
                        false_alarms=int(c[2]), POD=pod, FAR=far, CSI=cs))
    ops = pd.DataFrame(ops)
    print(ops.round(3).to_string(index=False))

    # ---- bootstrap by day (paired)
    days = d.loc[Xte.index, "valid"].dt.date.values
    ud, inv = np.unique(days, return_inverse=True)
    cnt = {k: np.zeros((len(ud), 3)) for k in order}
    for k in order:
        p = pred[k]
        for j, (yy, pp) in enumerate([(1, 1), (1, 0), (0, 1)]):
            np.add.at(cnt[k][:, j], inv, ((yte == yy) & (p == pp)).astype(float))
    rng = np.random.default_rng(42)
    B = 2000
    idx = rng.integers(0, len(ud), size=(B, len(ud)))
    boot = {k: np.array([csi_of(cnt[k][i].sum(0)) for i in idx]) for k in order}
    ci = {k: np.nanpercentile(v, [2.5, 97.5]) for k, v in boot.items()}
    tab["CSI_lo"] = [ci[k][0] for k in order]; tab["CSI_hi"] = [ci[k][1] for k in order]
    diffs = []
    for a_, b_ in [("XGB", "Persistence"), ("XGB", "Clim"), ("XGB", "Rule"), ("XGB", "LR"), ("XGB", "RF")]:
        dd = boot[a_] - boot[b_]
        diffs.append(dict(airport=code, comparison=f"{a_} - {b_}", mean_diff=np.nanmean(dd),
                          lo=np.nanpercentile(dd, 2.5), hi=np.nanpercentile(dd, 97.5), P_greater=np.nanmean(dd > 0)))
    dif = pd.DataFrame(diffs)
    print(dif.round(3).to_string(index=False))

    # ---- onset
    on = (Xte["fog"] == 0).values
    onr = []
    for k in ["Persistence", "Clim", "Rule", "LR", "RF", "XGB"]:
        c = counts(yte[on], pred[k][on])
        onr.append(dict(airport=code, model=k, onsets=int(yte[on].sum()), hits=int(c[0]), POD=c[0] / (c[0] + c[1]),
                        FAR=c[2] / (c[0] + c[2]) if (c[0] + c[2]) else np.nan, CSI=csi_of(c)))
    onset = pd.DataFrame(onr)
    print(onset.round(3).to_string(index=False))

    # ---- rolling check
    ry = []
    pooled = {"Persistence": np.zeros(3), "XGB": np.zeros(3)}
    wins = 0
    for Y in range(first_year + 3, 2026):
        a_, b_, c_ = year <= Y - 2, year == Y - 1, year == Y
        if y[a_].sum() == 0 or y[b_].sum() == 0 or y[c_].sum() == 0:
            continue
        ww = (y[a_] == 0).sum() / (y[a_] == 1).sum()
        res = {"Persistence": counts(y[c_], X.loc[c_, "fog"])}
        for nm, (dp, lr_) in {"XGB": (3, 0.05)}.items():
            m = mk_xgb(dp, lr_, ww).fit(X[a_], y[a_])
            t, _ = best_thr(m.predict_proba(X[b_])[:, 1], y[b_])
            res[nm] = counts(y[c_], (m.predict_proba(X[c_])[:, 1] >= t).astype(int))
        for k in pooled:
            pooled[k] += res[k]
        cs = {k: csi_of(v) for k, v in res.items()}
        wins += cs["XGB"] > cs["Persistence"]
        ry.append(dict(airport=code, year=Y, fog=int(y[c_].sum()), **{k: cs[k] for k in cs}))
    roll = pd.DataFrame(ry)
    print(roll.round(2).to_string(index=False))
    print(f"XGB > Persistence in {wins} of {len(roll)} years; pooled CSI:",
          {k: round(csi_of(v), 3) for k, v in pooled.items()})

    # ---- SHAP
    import shap
    Xs = Xte.sample(min(5000, len(Xte)), random_state=42)
    sv = shap.TreeExplainer(models["XGB"]).shap_values(Xs)
    imp = pd.Series(np.abs(sv).mean(0), index=FEATS)
    imp = imp / imp.sum()

    return dict(curve=curve, ops=ops, tab=tab, dif=dif, onset=onset, roll=roll, imp=imp, best_set=best_set, cv=cv,
                pooled={k: csi_of(v) for k, v in pooled.items()}, wins=int(wins), nroll=len(roll),
                rule=(a, b), events=int(yte.sum()))


if __name__ == "__main__":
    args = sys.argv[1:]
    TAG = ""
    if "--lags" in args:            # add 1 h / 3 h trend features
        args.remove("--lags"); LAGS = True; TAG += "_lags"
    if "--common" in args:          # same 2016-2025 window for every airport (sensitivity check)
        args.remove("--common"); TAG += "_common"
        for c in AIRPORTS: AIRPORTS[c]["start"] = 2016
    codes = args or list(AIRPORTS)
    allres = {}
    for c in codes:
        allres[c] = run(c)
        r = allres[c]
        r["tab"].to_csv(OUT + f"results_{c}{TAG}.csv", index=False)
        r["dif"].to_csv(OUT + f"paired_{c}{TAG}.csv", index=False)
        r["onset"].to_csv(OUT + f"onset_{c}{TAG}.csv", index=False)
        r["roll"].to_csv(OUT + f"rolling_{c}{TAG}.csv", index=False)
        r["imp"].to_csv(OUT + f"shap_share_{c}{TAG}.csv")
        r["curve"].to_csv(OUT + f"podfar_curve_{c}{TAG}.csv", index=False)
        r["ops"].to_csv(OUT + f"operating_points_{c}{TAG}.csv", index=False)
    pd.DataFrame(COUNTS).to_csv(OUT + f"row_counts{TAG}.csv")
    print(pd.DataFrame(COUNTS).to_string())
