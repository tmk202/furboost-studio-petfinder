# FurBoost Studio: A Zero-Cost Browser-Native Pet Passport & Shelter Rescue Flywheel

**Team:** `TuNguyen` · **Competition:** PetFinder.my — AI Fur Good  
**Live System (`$0.00/mo`):** https://tmk202.github.io/furboost-studio-petfinder/  
**Public Repo (MIT Code / CC BY 4.0 Docs):** https://github.com/tmk202/furboost-studio-petfinder  
**Public Kaggle Notebook (Real PetFinder.my Data):** https://www.kaggle.com/code/mocnguyenvn/furboost-studio-petfinder-ai-fur-good-ml-pipeline

---

## 1. The Opportunity: Moving Beyond Guilt-Driven Charity Appeals

Malaysian animal shelters face a structural fundraising bottleneck: sympathy-driven donation appeals suffer rapid donor fatigue, while AI charity tools powered by cloud GPUs or LLM APIs burn scarce funds on recurring server bills. Meanwhile, millions of Malaysian pet owners happily spend RM 5–15 on playful digital keepsakes for their own cats and dogs.

**FurBoost Studio** turns this gap into a **Buy-One-Boost-One digital micro-commerce flywheel** engineered to run **100% client-side in the browser at `$0.00/month` hosting and inference cost**:

1. **PawCard Studio (B2C Paid Micro-Tool):** Any pet owner uploads a fresh photo of their pet and instantly (<15 ms on-device) receives a trained **Pawpularity Score (0–100)**, 6 visual photography diagnostics, a 1-click **Studio Glow-Up** (with quantified `+Δ` lift and a no-harm guardrail), and a customizable **Malaysia Pet Passport / PawCard**. Watermarked previews are free to drive viral WhatsApp/Instagram sharing. Unlocking the crisp 900×1180 HD PNG costs a **sandbox-simulated RM 5 / RM 10 / RM 15** via DuitNow QR, Touch 'n Go eWallet, or FPX, routing **90% of net proceeds** directly to the highest-need overlooked shelter pet.
2. **Shelter Boost Co-Pilot (Free Rescuer Tool):** Shelters and independent rescuers audit listings *before* posting on PetFinder.my, receiving calibrated 100-day long-stay risk estimates and actionable counterfactual plans (*uploading 5 clear photos, sterilizing, enriching bio*) while holding immutable pet traits fixed.
3. **Corporate Sponsor-Match Pool + Anti-Bot Shield:** Pet-care sponsors match every *verified human* PawCard share with RM 2.00 for shelters. A compact on-device anti-bot classifier blocks headless scripts, click farms, and stealth replay bots without penalizing genuine Malaysians on shared office or campus WiFi.
4. **1-Line PetFinder.my Embeddable Widget:** A zero-backend `<script>` snippet lets PetFinder.my drop Buy-One-Boost-One micro-funding directly onto existing listing pages with zero server rewrites.

---

## 2. Transparent Money Flow & Simulated Hooks Disclosure

- **Who pays:** (a) Pet owners unlocking watermark-free HD PawCards (RM 5–15), and (b) corporate pet-food/vet sponsors funding RM 2.00 verified-share match pools. Shelters pay **RM 0**.
- **How funds flow:** Gross B2C unlock minus Malaysian payment rail fee (DuitNow QR / FPX blended ~1.8% + RM 0.25) splits **90% directly into verified shelter micro-grants** (sterilization, vaccination, deworming, kibble vouchers) and **10% into a PetFinder.my operations reserve**. Micro-grants auto-route to the shelter pet ranked highest by `0.65 × Calibrated Long-Stay Risk + 0.35 × Actionable Counterfactual Uplift`.
- **Simulated hooks (explicit compliance):** All checkout buttons, DuitNow/TNG/FPX receipts, corporate RM 2.00 matching balances, demo shelter cohort listings, and Model 3 session telemetry logs are **100% simulated / synthetic**—zero live payments are charged and zero live PetFinder.my endpoints were scraped.

---

## 3. Data Science & Modeling Pipeline (Trained on Real PetFinder.my Data)

All three models were trained, cross-validated, ablated, calibrated, and exported in our public Kaggle Notebook (`furboost-studio-petfinder-ai-fur-good-ml-pipeline`) into a **127.6 KB total flat-array JSON bundle** (`16.9 KB` + `68.3 KB` + `42.4 KB`) executed identically in Python and browser JavaScript (`max_abs_diff < 5e-6`, verified by automated CI parity tests in `tests/test_parity.mjs`).

### Model 1 — Pawpularity & Photo-Lift CV (`9,912` Real PetFinder.my Photos)
- **Problem:** Official Pawpularity metadata supplies 12 manual binary flags (`Eyes`, `Blur`, `Occlusion`, etc.) that are **unavailable** when a real user uploads a fresh photo.
- **Approach:** We engineered **24 deterministic pixel-level CV features** computed on a `64×64` RGB grid identically in Python PIL and browser HTML5 Canvas (<15 ms): exposure mean/std/dynamic range, shadow/highlight clipping, center-vs-border luminance & saturation contrast, center vs. border Laplacian focus ratio, directional border anisotropy (cage-bar proxy), warmth, rule-of-thirds gradient energy, 64-bin color entropy, and aspect ratio.
- **5-Fold CV Results (Real `9,912` Photos):**

| Model (5-Fold KFold) | OOF RMSE (Lower is Better) | Bundle Size |
|---|---|---|
| Mean Baseline (Dummy) | 20.5919 | — |
| Ridge Regression (24 CV features) | 20.5462 | — |
| **LightGBM Compact (24 CV — Deployed)** | **20.5338** | **16.9 KB** |
| LightGBM Upper Bound (24 CV + 12 Manual Metadata) | 20.5360 | Server-only |

- **Honest Tradeoff & Guardrail:** Tightly regularized shallow trees (`45` trees, `max_depth=3`, `min_child_samples=120`) outperform both Dummy and Ridge (`Spearman = 0.0596`; top splits: `center_sharpness`, `center_border_sat_diff`, `center_sat`, `cage_bar_score`). Classical 64×64 pixel cues naturally capture smaller RMSE gains than heavy GPU Vision Transformers (~17.8 RMSE) because Pawpularity also reflects semantic cuteness/eye-contact—a deliberate `$0.00/mo` budget tradeoff. Therefore, FurBoost uses Model 1 strictly for fast zero-cost photography coaching (`77.4%` of held-out dark shelter photos improve under Studio Glow-Up, `+0.58` mean delta) guarded by a **no-harm check** (`Δ ≥ +0.5`), while relying on our much stronger **Model 2** to allocate shelter funds.

### Model 2 — Calibrated Long-Stay Adoption Risk (`14,993` Real PetFinder.my Profiles)
- **Target:** Binary `LongStayRisk = (AdoptionSpeed == 4)` (unadopted after 100 days; base rate `27.99%` across `5,595` unique rescuers), plus secondary 5-class ordinal `QWK = 0.3561`.
- **Leakage-Free Validation & Calibration:** Shelters post multiple pets with correlated outcomes. Naive `StratifiedKFold` achieves `0.7505` ROC-AUC versus **`0.7382`** under strict **`StratifiedGroupKFold(RescuerID)`**—exposing **`+0.0123` ROC-AUC leakage inflation**! Out-of-fold Platt scaling (`sigmoid(a·z + b)`) cuts Expected Calibration Error by **4.3×** (`0.0203` → **`0.0047`**):

| Model (`StratifiedGroupKFold(RescuerID)`) | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|
| Prior Dummy Baseline | 0.4995 | 0.2797 | 0.2016 | 0.0000 |
| Logistic Regression (L2) | 0.7101 | 0.4719 | 0.1794 | 0.0141 |
| LightGBM Uncalibrated (GroupKFold) | 0.7382 | 0.5075 | 0.1729 | 0.0203 |
| **LightGBM + Platt Calibrated (Deployed, 68.3 KB)** | **0.7382** | **0.5075** | **0.1725** | **0.0047** |

- **Subgroup Calibration Fairness Audit (Real Data):**

| Cohort | Count (`n`) | Actual Long-Stay | Calibrated Mean Pred | ROC-AUC |
|---|---|---|---|---|
| Dogs | 8,132 | 29.69% | 29.39% | 0.7392 |
| Cats | 6,861 | 25.99% | 26.34% | 0.7340 |
| Dark / Black Coat | 4,315 | 29.13% | 28.24% | 0.7180 |
| Non-Klang Valley States | 2,434 | 35.05% | 33.64% | 0.7113 |
| Senior (≥36 months) | 1,375 | 37.02% | 35.66% | 0.7396 |

- **Counterfactual Uplift & Exact Attributions:** Holding immutable traits fixed, our browser engine computes exact Saabas tree-path attributions (top splits: `photo_amt_capped`, `age_months`, `quantity_log1p`, `desc_len_log1p`) and simulates actionable shelter upgrades, achieving a **`-5.15` percentage-point** mean long-stay risk reduction across the cohort.

### Model 3 — Sponsor-Match Anti-Bot & Fraud Filter (`24,000` Sessions)
- Trained on a documented 24,000-session behavioral benchmark (88% organic MY/SG traffic including shared office WiFi; 12% headless scripts, click-farm bursts, and stealth replay bots) under a strict 75/25 temporal holdout.
- **Results:** Deployed **LightGBM + Platt (`42.4 KB`)** reaches **`0.9983` ROC-AUC**, **`0.9926` PR-AUC**, **`0.9683` F1@0.5**, and **`0.08%` human False Positive Rate at 95% bot recall**—far surpassing Rule-Only (`0.8753` ROC-AUC / `0.6472` PR-AUC) and IsolationForest (`0.9621` / `0.8594`), saving **`RM 2,288` per 10,000 matched shares** without CAPTCHA friction.

---

## 4. Operating Cost, Budget Deployment & Unit Economics (per 1,000 MAU)

Engineered for the **Budget Deployment Award**, FurBoost Studio eliminates all recurring cloud burn:

| Line Item (1,000 Monthly Active Users) | Typical Cloud / LLM App | FurBoost Studio |
|---|---|---|
| Static Web Hosting & Global CDN | $20–$40 / mo | **$0.00 / mo** (GitHub Pages / Cloudflare Pages) |
| CV + Adoption + Anti-Bot ML Inference | $45–$180 / mo | **$0.00 / mo** (Browser JS + Canvas, **127.6 KB** JSON) |
| Payment Gateway (Paid Transactions Only) | ~2.0% + RM 0.25/tx | ~1.8% + RM 0.25/tx (DuitNow QR / FPX blended) |
| **Fixed Monthly Infrastructure Burn** | **$65–$220 / mo** | **$0.00 / mo** |

In our 5,000-trial **Monte Carlo simulation** (4%–12% paid unlock conversion, avg RM 8.80 ticket, 28% verified-share sponsor match at RM 2.00), **1,000 MAU raises a median RM 1,121.73 (~USD $254.94) per month** in net shelter funds (`P10: RM 863.48`, `P90: RM 1,408.45`) at a **`92.4%` net-to-animals margin**, scaling linearly to 50,000 MAU at `$0.00` marginal ML compute cost.

---

## 5. Limitations & Production Roadmap

- **Limitations:** (1) Browser pixel CV cannot match GPU ViTs on semantic pet cuteness—documented transparently above; (2) Model 3 uses synthetic telemetry until fine-tuned on real PetFinder.my traffic logs; (3) Payment and shelter disbursement rails are sandboxed per hackathon rules.
- **Next Steps:** Connect Billplz/Stripe MY DuitNow QR webhooks, add a Cloudflare D1 free-tier receipt ledger (`$0/mo` up to 50k MAU), and pilot the 1-line embed widget with 2–3 partner shelters (e.g., SPCA Selangor) to measure real adoption-speed lift.
