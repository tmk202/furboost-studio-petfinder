"""
Generates a clean, self-contained Kaggle Notebook (`notebooks/furboost_kaggle_pipeline.ipynb`)
using only the Python standard library.

The generated notebook embeds the canonical `features.py`, `tree_export.py`, and
`train_pipeline.py` logic directly so it runs end-to-end on Kaggle with zero external
imports or internet access required.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ML_DIR = ROOT / "ml"
OUT_NB = ROOT / "notebooks" / "furboost_kaggle_pipeline.ipynb"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def main() -> None:
    features_src = (ML_DIR / "features.py").read_text(encoding="utf-8")
    tree_src = (ML_DIR / "tree_export.py").read_text(encoding="utf-8")
    train_src = (ML_DIR / "train_pipeline.py").read_text(encoding="utf-8")

    cells = [
        md_cell(
            """# FurBoost Studio — End-to-End ML Pipeline (PetFinder.my AI Fur Good)

**Team `TuNguyen`** · License: MIT (Code) / CC BY 4.0 (Docs)

This reproducible Kaggle Notebook trains, validates, calibrates, audits, and exports **three coupled, browser-native LightGBM models** (<350 KB total JSON bundle, `$0.00/month` hosting & inference cost) powering **FurBoost Studio**:

1. **Model 1 — Pawpularity & Photo-Lift CV (`petfinder-pawpularity-score`, 9,912 photos):**
   - Extracts **24 deterministic pixel-level CV features** from a `64×64` RGB grid (identical math in Python PIL & browser HTML5 Canvas).
   - 5-Fold CV benchmark: `Mean Dummy` → `Ridge` → `LightGBM (24 CV — Deployed)` → `LightGBM (24 CV + 12 Manual Metadata Upper Bound)`.
   - Evaluates empirical before/after `+Δ Pawpularity` under our deterministic **Studio Glow-Up** enhancement (including honest failure analysis on overexposed portraits).
2. **Model 2 — Calibrated Long-Stay Adoption Risk & Counterfactual Uplift (`petfinder-adoption-prediction`, 14,993 profiles):**
   - **Strict Leakage-Free `StratifiedGroupKFold(n_splits=5)` grouped by `RescuerID`** — paired with an explicit audit quantifying ROC-AUC inflation caused by naive `StratifiedKFold`.
   - Platt probability calibration (`Brier Score` & `ECE`), ordinal `QWK`, subgroup fairness audit (Dogs vs Cats, Dark Coat, Non-Klang Valley, Seniors), and counterfactual shelter uplift simulation.
3. **Model 3 — Sponsor-Match Anti-Bot & Click-Fraud Filter (24,000 documented session telemetry logs):**
   - Protects corporate matching pools (RM 2/verified share) from headless scripts, click farms, and stealth replay bots (`Rule-Only` vs `IsolationForest` vs `LightGBM`, reporting `ROC-AUC`, `PR-AUC`, `FPR @ 95% Bot Recall`, and RM fraud saved).
4. **Monte Carlo Unit Economics (5,000 trials per 1,000 MAU):**
   - Models B2C PawCard micro-unlocks (RM 5–15 sandbox) + verified corporate matching minus payment fees vs `$0.00` static CDN hosting & inference.

> **Output Artifacts:** Compact JSON model weights (`pawpularity_cv_model.json`, `adoption_risk_model.json`, `antibot_model.json`), `metrics_summary.json`, and `parity_vectors.json` saved to `/kaggle/working/furboost_models/` for 1:1 drop-in deployment into the live static web app."""
        ),
        md_cell("## 1. Environment Check & Write Canonical Modules (`features.py`, `tree_export.py`, `train_pipeline.py`)"),
        code_cell(
            """import os, sys, json, pathlib
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn
import matplotlib.pyplot as plt

print("Python:", sys.version.split()[0])
print("LightGBM:", lgb.__version__, "| scikit-learn:", sklearn.__version__)
os.makedirs("furboost_ml", exist_ok=True)
if os.path.exists("/kaggle/input"):
    print("Mounted Kaggle inputs:", sorted(os.listdir("/kaggle/input")))
else:
    print("Running outside Kaggle (/kaggle/input not present); pipeline will auto-select synthetic smoke mode.")"""
        ),
        code_cell("%%writefile furboost_ml/features.py\n" + features_src),
        code_cell("%%writefile furboost_ml/tree_export.py\n" + tree_src),
        code_cell("%%writefile furboost_ml/train_pipeline.py\n" + train_src),
        md_cell(
            """## 2. Run Full Reproducible Training, Validation, Leakage Audit & JSON Export

When both `petfinder-adoption-prediction` and `petfinder-pawpularity-score` are attached in `/kaggle/input/`, `--mode auto` trains on **all 9,912 real Pawpularity photos** and **all 14,993 real Adoption Prediction profiles** (~2–3 minutes on Kaggle CPU)."""
        ),
        code_cell(
            """import subprocess, pathlib, shutil

OUT_DIR = "/kaggle/working/furboost_models" if pathlib.Path("/kaggle/working").exists() else "furboost_models"
mode = "kaggle" if pathlib.Path("/kaggle/input").exists() else "auto"
cmd = [sys.executable, "furboost_ml/train_pipeline.py", "--mode", mode, "--out-dir", OUT_DIR]
print("Running:", " ".join(cmd))
subprocess.run(cmd, check=True)

with open(pathlib.Path(OUT_DIR) / "metrics_summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)

if pathlib.Path("/kaggle/working").exists():
    for fp in pathlib.Path(OUT_DIR).glob("*.json"):
        shutil.copy2(fp, pathlib.Path("/kaggle/working") / fp.name)

print("\\nTraining mode:", summary["training_mode"])
print("Total exported 3-model JSON bundle:", summary["bundle_sizes_bytes"]["total_models_kb"], "KB")"""
        ),
        md_cell("## 3. Benchmark Tables, Leakage Audit & Subgroup Fairness Inspection"),
        code_cell(
            """print("=== MODEL 1: PAWPULARITY CV (5-Fold CV) ===")
display(pd.DataFrame(summary["model_1_pawpularity"]["benchmarks"]))
print("Glow-Up Counterfactual Check:", summary["model_1_pawpularity"]["glowup_validation"])

print("\\n=== MODEL 2: ADOPTION LONG-STAY RISK (StratifiedGroupKFold by RescuerID) ===")
display(pd.DataFrame(summary["model_2_adoption_risk"]["benchmarks"]))
print("RescuerID Leakage Audit:", summary["model_2_adoption_risk"]["leakage_audit"])
print("Ordinal AdoptionSpeed QWK (GroupKFold):", summary["model_2_adoption_risk"]["ordinal_qwk_groupkfold"])
print("Mean Counterfactual Risk Reduction (actionable shelter bundle): -",
      summary["model_2_adoption_risk"]["counterfactual_mean_risk_reduction_pct"], "percentage points")

print("\\n=== MODEL 2: SUBGROUP FAIRNESS & CALIBRATION AUDIT ===")
display(pd.DataFrame(summary["model_2_adoption_risk"]["subgroup_audit"]))

print("\\n=== MODEL 3: SPONSOR-MATCH ANTI-BOT FILTER (Temporal Holdout) ===")
display(pd.DataFrame(summary["model_3_antibot"]["benchmarks"]))
print("Estimated Sponsor Fraud Saved per 10,000 shares: RM",
      summary["model_3_antibot"]["rm_fraud_saved_per_10k_shares"])

print("\\n=== MONTE CARLO UNIT ECONOMICS (PER 1,000 MAU / MONTH) ===")
display(pd.DataFrame([summary["unit_economics_per_1k_mau"]]).T.rename(columns={0: "Value"}))"""
        ),
        md_cell("## 4. Diagnostic Visuals (Benchmarks, Leakage Inflation, Subgroup Calibration & Cost Margin)"),
        code_cell(
            """fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.patch.set_facecolor("#FAF6F0")

# Panel 1: Model 1 RMSE ablation (zoomed so differences are clearly readable)
m1_df = pd.DataFrame(summary["model_1_pawpularity"]["benchmarks"])
short_m1 = ["Mean Dummy", "Ridge (24 CV)", "LightGBM (24 CV)", "LGBM (CV+Meta)"]
m1_vals = list(m1_df["rmse"])
axes[0, 0].barh(short_m1, m1_vals, color=["#B8B0A6", "#D99B66", "#2F5D50", "#1E4238"])
axes[0, 0].invert_yaxis()
lo = min(m1_vals) - 0.12
hi = max(m1_vals) + 0.18
axes[0, 0].set_xlim(lo, hi)
for idx, val in enumerate(m1_vals):
    axes[0, 0].text(val + 0.012, idx, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
axes[0, 0].set_title("Model 1: Pawpularity 5-Fold RMSE (Lower is Better)")
axes[0, 0].set_xlabel("RMSE (Pawpularity Points)")

# Panel 2: Model 2 ROC-AUC & RescuerID Leakage Proof
m2_df = pd.DataFrame(summary["model_2_adoption_risk"]["benchmarks"])
leak_val = summary["model_2_adoption_risk"]["leakage_audit"]["naive_stratified_kfold_roc_auc"]
short_m2 = ["Prior Dummy", "LogReg (L2)", "LGBM Raw", "LGBM + Platt", "Naive KFold (LEAKY!)"]
vals = list(m2_df["roc_auc"]) + [leak_val]
colors = ["#B8B0A6", "#D99B66", "#5E8C7D", "#2F5D50", "#B9382C"]
axes[0, 1].barh(short_m2, vals, color=colors)
axes[0, 1].invert_yaxis()
axes[0, 1].set_xlim(0.45, max(vals) + 0.08)
for idx, val in enumerate(vals):
    axes[0, 1].text(val + 0.008, idx, f"{val:.4f}", va="center", fontsize=9, fontweight="bold")
axes[0, 1].set_title("Model 2: Adoption Risk ROC-AUC & RescuerID Leakage Audit")
axes[0, 1].set_xlabel("ROC-AUC")

# Panel 3: Subgroup Actual vs Predicted Calibration
sg_df = pd.DataFrame(summary["model_2_adoption_risk"]["subgroup_audit"])
x = np.arange(len(sg_df))
w = 0.36
axes[1, 0].bar(x - w/2, sg_df["actual_longstay_rate"], width=w, label="Actual Long-Stay Rate", color="#C85A32")
axes[1, 0].bar(x + w/2, sg_df["mean_predicted_risk"], width=w, label="Calibrated Mean Pred", color="#2F5D50")
axes[1, 0].set_xticks(x)
axes[1, 0].set_xticklabels(sg_df["group"], rotation=15, ha="right", fontsize=8.5)
axes[1, 0].set_title("Model 2: Subgroup Calibration Fairness Audit")
axes[1, 0].set_ylabel("P(AdoptionSpeed == 4)")
axes[1, 0].legend(fontsize=8.5)

# Panel 4: Net Shelter Funds Raised (Monte Carlo 5,000 trials / 1,000 MAU)
econ = summary["unit_economics_per_1k_mau"]
cats = ["P10\\nConservative", "P50\\nBase Case", "P90\\nViral Case"]
funds = [econ["net_shelter_funds_rm_p10"], econ["net_shelter_funds_rm_p50"], econ["net_shelter_funds_rm_p90"]]
axes[1, 1].bar(cats, funds, color=["#D99B66", "#2F5D50", "#C85A32"], width=0.55)
axes[1, 1].set_ylim(0, max(funds) * 1.18)
for idx, val in enumerate(funds):
    axes[1, 1].text(idx, val + max(funds) * 0.025, f"RM {val:,.0f}", ha="center", fontweight="bold")
axes[1, 1].set_title("Net Shelter Funds / 1,000 MAU / Mo (Hosting = $0.00)")
axes[1, 1].set_ylabel("MYR (RM) / Month")

plt.tight_layout()
plt.savefig(pathlib.Path(OUT_DIR) / "furboost_diagnostics.png", dpi=150, bbox_inches="tight")
plt.show()"""
        ),
        md_cell("## 5. Export Verification (Exact Bundle Footprint & Python↔JSON Parity Guarantee)"),
        code_cell(
            """out_path = pathlib.Path(OUT_DIR)
for p in sorted(out_path.glob("*")):
    print(f" - {p.name:30s} {p.stat().st_size / 1024:7.1f} KB")

print("\\nMax Python LightGBM vs Exported JSON Parity Errors:")
print("  Model 1 (Pawpularity):", summary["model_1_pawpularity"]["max_python_json_parity_error"])
print("  Model 2 (Adoption):   ", summary["model_2_adoption_risk"]["max_python_json_parity_error"])
print("  Model 3 (Anti-Bot):   ", summary["model_3_antibot"]["max_python_json_parity_error"])"""
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size / 1024:.1f} KB, {len(cells)} cells)")


if __name__ == "__main__":
    main()
