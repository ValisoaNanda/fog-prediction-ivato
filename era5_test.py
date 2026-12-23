# Diagnostic test: does ERA5 information (via Open-Meteo, value at forecast time t) reduce false alarms?
# Same rows, split, model and threshold rule as the main analysis; only the feature set differs.
import numpy as np, pandas as pd, shap
from sklearn.metrics import average_precision_score
import multi_airport as M

FILES = {"FMMI": "open-meteo-18.75S47.50E1265m.csv",      # Open-Meteo archive (ERA5) CSVs, in the UP folder
         "VGHS": "open-meteo-23.75N90.50E8m.csv",
         "SKBO": "open-meteo-4.75N74.25W2547m.csv"}
ERA = ["era5_blh", "era5_cloud", "era5_cloud_low", "era5_soil_moist", "era5_ground_cooling",
       "era5_wind_shear", "era5_dew_dep"]


def load_era5(code):
    e = pd.read_csv(M.UP + FILES[code], skiprows=3)
    e.columns = ["time", "t2m", "td2m", "cc", "ccl", "sm", "st", "ws10", "ws100", "blh"]
    e["time"] = pd.to_datetime(e["time"])
    out = pd.DataFrame({"time": e["time"],
                        "era5_blh": e["blh"], "era5_cloud": e["cc"], "era5_cloud_low": e["ccl"],
                        "era5_soil_moist": e["sm"],
                        "era5_ground_cooling": e["st"] - e["t2m"],      # soil (0-7 cm) minus air temperature
                        "era5_wind_shear": e["ws100"] - e["ws10"],      # weak mixing / stable layer when large
                        "era5_dew_dep": e["t2m"] - e["td2m"]})
    return out.set_index("time")


if __name__ == "__main__":
    rows, rolls, shares = [], [], []
    for code in ["FMMI", "VGHS", "SKBO"]:
        d, _ = M.prepare(code)
        era = load_era5(code)
        d = d.join(era, on=d["valid"].dt.floor("h"))
        print(f"\n{code}: rows {len(d)}, ERA5 matched {d['era5_cloud'].notna().mean():.1%}, BLH missing {d['era5_blh'].isna().mean():.1%}")
        y, year = d["fog_in_h"], d["valid"].dt.year
        tr, va, te = year <= 2021, year == 2022, year >= 2023
        w = (y[tr] == 0).sum() / (y[tr] == 1).sum()
        yte = y[te].values
        preds, probs = {}, {}
        for name, feats in [("METAR only", M.FEATURES), ("METAR + ERA5", M.FEATURES + ERA)]:
            m = M.mk_xgb(3, 0.05, w).fit(d.loc[tr, feats], y[tr])
            t, _ = M.best_thr(m.predict_proba(d.loc[va, feats])[:, 1], y[va])
            p = m.predict_proba(d.loc[te, feats])[:, 1]
            probs[name], preds[name] = p, (p >= t).astype(int)
            c = M.counts(yte, preds[name])
            rows.append(dict(airport=code, features=name, events=int(yte.sum()), hits=int(c[0]), misses=int(c[1]),
                             false_alarms=int(c[2]), POD=c[0] / (c[0] + c[1]), FAR=c[2] / (c[0] + c[2]),
                             CSI=M.csi_of(c), PR_AUC=average_precision_score(yte, p), threshold=t))
            if name == "METAR + ERA5":
                Xs = d.loc[te, feats].sample(min(5000, te.sum()), random_state=42)
                sv = np.abs(shap.TreeExplainer(m).shap_values(Xs)).mean(0)
                s = pd.Series(sv / sv.sum(), index=feats)
                shares.append(dict(airport=code, ERA5_share=s[ERA].sum(), **{k: s[k] for k in ERA}))
        # FAR of the ERA5 model at the same POD as the METAR-only model (threshold moved on the test set, for illustration only)
        pod0 = rows[-2]["POD"]
        pe = probs["METAR + ERA5"]
        for t in np.sort(np.unique(pe))[::-1]:
            c = M.counts(yte, (pe >= t).astype(int))
            if c[0] / (c[0] + c[1]) >= pod0:
                rows[-1]["FAR_at_same_POD"] = c[2] / (c[0] + c[2]); break
        # paired bootstrap by day
        days = d.loc[te, "valid"].dt.date.values
        ud, inv = np.unique(days, return_inverse=True)
        cnt = {}
        for k, p in preds.items():
            a = np.zeros((len(ud), 3))
            for j, (yy, pp) in enumerate([(1, 1), (1, 0), (0, 1)]):
                np.add.at(a[:, j], inv, ((yte == yy) & (p == pp)).astype(float))
            cnt[k] = a
        idx = np.random.default_rng(42).integers(0, len(ud), size=(2000, len(ud)))
        diff = np.array([M.csi_of(cnt["METAR + ERA5"][i].sum(0)) - M.csi_of(cnt["METAR only"][i].sum(0)) for i in idx])
        rows[-1].update(CSI_gain=np.nanmean(diff), gain_lo=np.nanpercentile(diff, 2.5),
                        gain_hi=np.nanpercentile(diff, 97.5), P_better=np.nanmean(diff > 0))
        # rolling check, both feature sets
        pooled = {"METAR only": np.zeros(3), "METAR + ERA5": np.zeros(3)}
        first = int(year.min())
        for Y in range(first + 3, 2026):
            a_, b_, c_ = year <= Y - 2, year == Y - 1, year == Y
            if y[a_].sum() == 0 or y[b_].sum() == 0 or y[c_].sum() == 0:
                continue
            ww = (y[a_] == 0).sum() / (y[a_] == 1).sum()
            for name, feats in [("METAR only", M.FEATURES), ("METAR + ERA5", M.FEATURES + ERA)]:
                m = M.mk_xgb(3, 0.05, ww).fit(d.loc[a_, feats], y[a_])
                t, _ = M.best_thr(m.predict_proba(d.loc[b_, feats])[:, 1], y[b_])
                pooled[name] += M.counts(y[c_], (m.predict_proba(d.loc[c_, feats])[:, 1] >= t).astype(int))
        for name, c in pooled.items():
            rolls.append(dict(airport=code, features=name, pooled_CSI=M.csi_of(c), hits=int(c[0]),
                              misses=int(c[1]), false_alarms=int(c[2]), FAR=c[2] / (c[0] + c[2])))

    res, roll, sh = pd.DataFrame(rows), pd.DataFrame(rolls), pd.DataFrame(shares)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False)); print(roll.round(3).to_string(index=False)); print((sh.set_index("airport") * 100).round(1).to_string())
    with pd.ExcelWriter(M.OUT + "era5_test_results.xlsx") as wr:
        res.round(4).to_excel(wr, sheet_name="Test 2023-25", index=False)
        roll.round(4).to_excel(wr, sheet_name="Rolling pooled", index=False)
        (sh.set_index("airport") * 100).round(1).to_excel(wr, sheet_name="SHAP share %")
