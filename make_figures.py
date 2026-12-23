# Builds the two comparison figures from the CSV files written by multi_airport.py
import pandas as pd, matplotlib.pyplot as plt
from multi_airport import OUT
names = {"FMMI": "Ivato (FMMI)", "VGHS": "Dhaka (VGHS)", "SKBO": "Bogota (SKBO)"}

# POD-FAR trade-off
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, (c, l) in zip(axes, names.items()):
    cv = pd.read_csv(OUT + f"podfar_curve_{c}.csv").dropna(subset=["FAR"])
    r = pd.read_csv(OUT + f"results_{c}.csv").set_index("model")
    ax.plot(cv.FAR, cv.POD, color="#1f77b4", lw=1.5, label="XGBoost (all thresholds)")
    ax.plot(r.loc["XGB", "FAR"], r.loc["XGB", "POD"], "o", color="#1f77b4", ms=8, label="XGBoost (threshold from 2022)")
    ax.plot(r.loc["Persistence", "FAR"], r.loc["Persistence", "POD"], "s", color="#d62728", ms=7, label="Persistence")
    ax.plot(r.loc["Clim", "FAR"], r.loc["Clim", "POD"], "^", color="#7f7f7f", ms=7, label="Climatology")
    ax.set_title(l, fontsize=10); ax.set_xlabel("False alarm ratio (FAR)"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3)
axes[0].set_ylabel("Probability of detection (POD)"); axes[0].legend(fontsize=7, loc="upper left", frameon=False)
plt.tight_layout(); plt.savefig(OUT + "pod_far_tradeoff.png", dpi=300); plt.close()

# SHAP share by airport (top 10 features)
df = pd.DataFrame({c: pd.read_csv(OUT + f"shap_share_{c}.csv", index_col=0).iloc[:, 0] for c in names})
top = df.mean(axis=1).sort_values(ascending=False).head(10).index[::-1]
fig, ax = plt.subplots(figsize=(7.2, 4.4)); h = 0.26
for i, (c, l) in enumerate(names.items()):
    ax.barh([j + (i - 1) * h for j in range(len(top))], df.loc[top, c] * 100, height=h, label=l,
            color={"FMMI": "#1f77b4", "VGHS": "#ff7f0e", "SKBO": "#7f7f7f"}[c])
ax.set_yticks(range(len(top))); ax.set_yticklabels(top)
ax.set_xlabel("Share of total mean |SHAP| (%)"); ax.legend(frameon=False, loc="lower right")
plt.tight_layout(); plt.savefig(OUT + "shap_comparison.png", dpi=300); plt.close()
print("figures saved")
