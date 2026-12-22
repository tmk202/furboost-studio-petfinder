# FurBoost Studio — AI Pet Passport & Shelter Rescue Flywheel

**Submission for [PetFinder.my — AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) (Kaggle Research Hackathon)**  
**Team:** `TuNguyen` · **License:** MIT (Code) / CC BY 4.0 (Docs & Media)

![FurBoost Studio Banner](docs/assets/cover_banner.jpg)

## Live System & Deliverables
- **Live Interactive Web App (`$0.00/mo` static GitHub Pages):** https://tmk202.github.io/furboost-studio-petfinder/
- **Public Kaggle Notebook (Executed on Real PetFinder.my Data):** https://www.kaggle.com/code/mocnguyenvn/furboost-studio-petfinder-ai-fur-good-ml-pipeline
- **Local Notebook Source:** [`notebooks/furboost_kaggle_pipeline.ipynb`](notebooks/furboost_kaggle_pipeline.ipynb)
- **Kaggle Competition Writeup (≤1,500 words):** [`WRITEUP.md`](WRITEUP.md)
- **≤3-Minute Demo Walkthrough Script:** [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md)

## What FurBoost Studio Does
Most charity tools rely on guilt-driven appeals alone. **FurBoost Studio** flips the funnel into a joyful **"Buy-One-Boost-One" micro-commerce flywheel** with **zero server or inference burn (`$0.00/month` per 1,000 MAU)**:

1. **PawCard Studio (B2C Paid Micro-Tool · Model 1):** Pet owners upload *any* fresh pet photo to get an instant `<15ms` browser-native **Pawpularity Score (0–100)** (`20.5338` 5-fold RMSE on `9,912` real photos, `16.9 KB`), 6 photography diagnostics, 1-click **Studio Glow-Up** (`77.4%` dark photos improved with a no-harm guardrail), and a collectible **Malaysia Pet Passport / PawCard** PNG. Free watermarked previews drive organic sharing; simulated **RM 5 / RM 10 / RM 15** (DuitNow QR / TNG eWallet / FPX sandbox) unlocks remove the watermark and route **90% of net proceeds** directly to the highest-risk overlooked shelter pet.
2. **Shelter Boost Co-Pilot (Free Rescuer Tool · Model 2):** Free browser-native risk & counterfactual uplift simulator for Malaysian shelters, powered by a Platt-calibrated LightGBM model (`0.7382` ROC-AUC, `0.5075` PR-AUC, `0.0047` ECE, `68.3 KB`) trained on `14,993` real profiles under strict **`StratifiedGroupKFold(RescuerID)`** (exposing `+0.0123` naive-KFold leakage inflation). Ranks actionable interventions (*add photos, sterilize, vaccinate, enrich bio*) while holding immutable pet traits fixed (`-5.15` pct-pt mean risk drop).
3. **Sponsor Match & Anti-Bot Lab (Corporate Fraud Shield · Model 3):** Protects corporate RM 2.00 verified-share matching pools (`0.9983` ROC-AUC, `0.08%` human FPR @ 95% bot recall, `42.4 KB`, saving `RM 2,288`/10k shares) without blocking legitimate Malaysians on shared office/campus WiFi.
4. **1-Line Embeddable PetFinder.my Widget (`docs/js/widget.js`):** Zero-backend `<script>` drop-in for existing PetFinder.my listing pages.

## Architecture & Budget Deployment (`$0.00/mo`)
- **Zero GPU servers, zero LLM API keys, zero database costs.**
- All three LightGBM ensembles are exported via [`ml/tree_export.py`](ml/tree_export.py) into compact flat-array JSON files (**`127.6 KB` total**) executed directly in browser JavaScript ([`docs/js/tree_engine.js`](docs/js/tree_engine.js)) with **verified `<1e-5` Python↔JS numerical parity** ([`tests/test_parity.mjs`](tests/test_parity.mjs)).
- **Strict Compliance:** Zero scraping of PetFinder.my; sandbox/simulated payments only; purely digital delivery.

## Reproducibility & Local Verification
```bash
# 1. Regenerate the self-contained Kaggle Notebook
python3 ml/build_notebook.py

# 2. Train & export compact models (auto-detects /kaggle/input/petfinder-* on Kaggle;
#    or pass --mode synthetic for fast offline CI verification)
python3 ml/train_pipeline.py --mode auto --out-dir docs/models

# 3. Verify Python <-> Browser JS numerical parity (<1e-5) with zero npm installs
node --test tests/test_parity.mjs
```
