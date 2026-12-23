import numpy as np, pandas as pd, shap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multi_airport as M

# IEEE two-column width is 7.16 in. Fonts are set so that they stay readable at that size.
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "font.family": "serif"})
NAMES = {"temp_c": "temperature", "dewp_c": "dew point", "dew_dep": "dew-point depression",
         "relh": "humidity", "sknt": "wind speed", "alti": "pressure", "vis_km": "visibility",
         "fog": "fog now", "cloud_cover": "cloud cover", "skyl1": "cloud base", "wind_var": "variable wind",
         "wind_u": "wind (east)", "wind_v": "wind (north)", "hour_sin": "hour (sin)", "hour_cos": "hour (cos)",
         "month_sin": "month (sin)", "month_cos": "month (cos)"}
TOPN = 6

code = "FMMI"
d, fog_at = M.prepare(code)
X, y, year = d[M.FEATURES], d["fog_in_h"], d["valid"].dt.year
tr, va, te = year <= 2021, year == 2022, year >= 2023
w = (y[tr] == 0).sum() / (y[tr] == 1).sum()
m = M.mk_xgb(3, 0.05, w).fit(X[tr], y[tr])
thr, _ = M.best_thr(m.predict_proba(X[va])[:, 1], y[va])
Xte, yte = X[te], y[te]
p = m.predict_proba(Xte)[:, 1]
pred = (p >= thr).astype(int)
cases = {
    "Hit": (pred == 1) & (yte.values == 1),
    "False alarm": (pred == 1) & (yte.values == 0),
    "Miss": (pred == 0) & (yte.values == 1),
}
sv = shap.TreeExplainer(m).shap_values(Xte)
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
for ax, (name, mask) in zip(axes, cases.items()):
    idx = np.where(mask)[0]
    # same rule as before: the case whose probability is closest to the median of its group
    k = idx[np.argsort(np.abs(p[idx] - np.median(p[idx])))[0]]
    row = Xte.iloc[k]
    t = d.loc[Xte.index[k], "valid"]
    print(f"{name}: n={len(idx)}  time={t}  prob={p[k]:.3f} (threshold {thr:.3f})")
    contrib = pd.Series(sv[k], index=M.FEATURES)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:TOPN][::-1]
    ax.barh([f"{NAMES[f]} = {row[f]:.1f}" for f in top.index], top.values,
            color=["#d62728" if v > 0 else "#1f77b4" for v in top.values], height=0.65)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_title(f"{name} (p = {p[k]:.2f})")
    ax.set_xlabel("SHAP value")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
plt.tight_layout(w_pad=0.8)
plt.savefig(M.OUT + "shap_examples_FMMI_ieee.png", dpi=300)
print("saved")
