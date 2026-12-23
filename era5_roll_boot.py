# Paired day-bootstrap of the pooled rolling-check CSI: METAR + ERA5 minus METAR only
import numpy as np, pandas as pd
import multi_airport as M
from era5_test import load_era5, ERA

out = []
for code in ["FMMI", "VGHS", "SKBO"]:
    d, _ = M.prepare(code)
    d = d.join(load_era5(code), on=d["valid"].dt.floor("h"))
    y, year = d["fog_in_h"], d["valid"].dt.year
    yy, pr, days = [], {"METAR only": [], "METAR + ERA5": []}, []
    for Y in range(int(year.min()) + 3, 2026):
        a, b, c = year <= Y - 2, year == Y - 1, year == Y
        if y[a].sum() == 0 or y[b].sum() == 0 or y[c].sum() == 0:
            continue
        w = (y[a] == 0).sum() / (y[a] == 1).sum()
        for name, f in [("METAR only", M.FEATURES), ("METAR + ERA5", M.FEATURES + ERA)]:
            m = M.mk_xgb(3, 0.05, w).fit(d.loc[a, f], y[a])
            t, _ = M.best_thr(m.predict_proba(d.loc[b, f])[:, 1], y[b])
            pr[name].append((m.predict_proba(d.loc[c, f])[:, 1] >= t).astype(int))
        yy.append(y[c].values); days.append(d.loc[c, "valid"].dt.date.values)
    yy = np.concatenate(yy); days = np.concatenate(days)
    ud, inv = np.unique(days, return_inverse=True)
    cnt = {}
    for k in pr:
        p = np.concatenate(pr[k]); a = np.zeros((len(ud), 3))
        for j, (u, v) in enumerate([(1, 1), (1, 0), (0, 1)]):
            np.add.at(a[:, j], inv, ((yy == u) & (p == v)).astype(float))
        cnt[k] = a
    idx = np.random.default_rng(42).integers(0, len(ud), size=(2000, len(ud)))
    diff = np.array([M.csi_of(cnt["METAR + ERA5"][i].sum(0)) - M.csi_of(cnt["METAR only"][i].sum(0)) for i in idx])
    out.append(dict(airport=code, pooled_gain=M.csi_of(cnt["METAR + ERA5"].sum(0)) - M.csi_of(cnt["METAR only"].sum(0)),
                    lo=np.nanpercentile(diff, 2.5), hi=np.nanpercentile(diff, 97.5), P_better=np.mean(diff > 0)))
r = pd.DataFrame(out); print(r.round(3).to_string(index=False))
r.to_csv(M.OUT + "era5_rolling_bootstrap.csv", index=False)
