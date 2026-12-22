# FurBoost Studio: A Zero-Cost Browser-Native Pet Passport & Shelter Rescue Flywheel

**Team:** `TuNguyen` · **Competition:** PetFinder.my — AI Fur Good  
**Live System (`$0.00/mo`):** https://tmk202.github.io/furboost-studio-petfinder/  
**Public Repo (MIT Code / CC BY 4.0 Docs):** https://github.com/tmk202/furboost-studio-petfinder  
**Attached Kaggle Notebook:** `furboost_kaggle_pipeline.ipynb`

---

## 1. The Opportunity: Moving Beyond Guilt-Driven Charity Appeals

Malaysian animal shelters face a structural fundraising bottleneck: sympathy-driven donation campaigns suffer rapid donor fatigue, while AI charity demos powered by cloud GPUs or LLM APIs burn scarce funds on monthly infrastructure bills. Meanwhile, millions of Malaysian pet owners happily spend RM 5–15 on fun digital keepsakes for their own cats and dogs.

**FurBoost Studio** bridges this gap with a **Buy-One-Boost-One digital micro-commerce flywheel** engineered to run **100% client-side in the browser at `$0.00/month` hosting and inference cost**:

1. **PawCard Studio (B2C Paid Micro-Tool):** Any pet owner uploads a fresh photo of their pet and instantly (<15 ms on-device) receives a trained **Pawpularity Score (0–100)**, 6 visual photography diagnostics, a 1-click **Studio Glow-Up** (with quantified `+Δ` lift and a no-harm guardrail), and a customizable **Malaysia Pet Passport / PawCard**. Watermarked previews are free to encourage viral WhatsApp/Instagram sharing. Unlocking the crisp 900×1180 HD PNG costs a **sandbox-simulated RM 5 / RM 10 / RM 15** via DuitNow QR, Touch 'n Go eWallet, or FPX, routing **90% of net proceeds** directly to the highest-need overlooked shelter pet.
2. **Shelter Boost Co-Pilot (Free Rescuer Tool):** Shelters and independent rescuers use our free browser diagnostic to audit listings *before* posting on PetFinder.my, receiving calibrated 100-day long-stay risk estimates and actionable counterfactual tips (*e.g., uploading 5 clear photos, sterilizing, enriching bio*) while holding immutable pet traits fixed.
3. **Corporate Sponsor-Match Pool + Anti-Bot Shield:** Pet-care sponsors match every *verified human* PawCard share with RM 2.00 for shelters. A compact on-device anti-bot classifier blocks headless scripts, click farms, and stealth replay attacks without penalizing real Malaysians on shared office or campus WiFi.
4. **1-Line PetFinder.my Embeddable Widget:** A zero-backend `<script>` snippet lets PetFinder.my drop Buy-One-Boost-One micro-funding directly onto existing listing pages without server rewrites.

---

## 2. Transparent Money Flow & Simulated Hooks Disclosure

- **Who pays:** (a) Pet owners unlocking watermark-free HD PawCards (RM 5–15), and (b) corporate pet-food/vet sponsors funding RM 2.00 verified-share match pools. Shelters pay **RM 0**.
- **How funds flow:** Gross B2C unlock minus Malaysian payment rail fee (DuitNow QR / FPX blended ~1.8% + RM 0.25) splits **90% directly into verified shelter micro-grants** (sterilization, vaccination, deworming, kibble vouchers) and **10% into a PetFinder.my operations reserve**. Micro-grants auto-route to the shelter pet ranked highest by `0.65 × Calibrated Long-Stay Risk + 0.35 × Actionable Counterfactual Uplift`.
- **Simulated hooks (explicit compliance):** All checkout buttons, DuitNow/TNG/FPX receipts, corporate RM 2.00 matching balances, demo shelter cohort listings, and Model 3 session telemetry logs are **100% simulated / synthetic**—zero live payments are charged and zero live PetFinder.my endpoints were scraped.

---

## 3. Data Science & Modeling Pipeline (Three Coupled Browser-Native Models)

All three models are trained, cross-validated, ablated, calibrated, and exported in our attached reproducible Kaggle Notebook (`furboost_kaggle_pipeline.ipynb`) into compact flat-array JSON tree ensembles (`<350 KB` total) executed identically in Python and browser JavaScript (`max_abs_diff < 1e-5`, verified by automated CI parity tests in `tests/test_parity.mjs`).

### Model 1 — Pawpularity & Photo-Lift CV (`petfinder-pawpularity-score`)
- **Problem:** Official Pawpularity metadata provides 12 manual binary flags (`Eyes`, `Blur`, `Occlusion`, etc.) that are **unavailable** when a real user uploads a fresh photo.
- **Approach:** We engineered **24 deterministic pixel-level CV features** computed on a `64×64` RGB grid identically in Python PIL and browser HTML5 Canvas (<15 ms): exposure mean/std/dynamic range, shadow/highlight clipping, center-vs-border luminance & saturation contrast, center vs. border Laplacian focus ratio, directional border line anisotropy (a fast cage-bar/mesh proxy), warmth, rule-of-thirds gradient energy, 64-bin color entropy, and aspect ratio.
- **5-Fold CV Validation & Ablation:** We benchmarked `Mean Dummy` → `Ridge (24 CV)` → `LightGBM Compact (24 CV, deployed)` → `LightGBM Upper Bound (24 CV + 12 manual metadata)`. *(Exact real-dataset 5-fold RMSE values are auto-populated in `docs/models/metrics_summary.json` and Table 1 of the attached Kaggle Notebook.)*
- **Honest Failure Analysis & Guardrail:** Evaluating our deterministic Studio Glow-Up transform across held-out photos reveals strong `+Δ` gains on dim, cluttered shelter images, but occasional negative deltas on already bright, clean studio portraits. Therefore, the live app enforces an explicit **no-harm guardrail**: it only defaults to Studio Glow-Up when predicted `Δ ≥ +0.5` points, transparently keeping the original when it already outscores enhancement.

### Model 2 — Calibrated Long-Stay Adoption Risk & Counterfactual Uplift (`petfinder-adoption-prediction`)
- **Target:** Binary `LongStayRisk = (AdoptionSpeed == 4)` (pet unadopted after 100 days — the highest-need shelter cohort), plus secondary 5-class ordinal `QWK`.
- **Leakage-Free Validation (`StratifiedGroupKFold` by `RescuerID`):** Shelters and rescuers post dozens of listings with correlated text, photo styles, and adoption outcomes. A naive `StratifiedKFold` leaks rescuer identity across train/validation splits and artificially inflates ROC-AUC. Our notebook explicitly audits this gap side-by-side (`StratifiedKFold` vs. `StratifiedGroupKFold(RescuerID)`), preventing optimistic model selection.
- **Calibration & Subgroup Fairness:** Raw LightGBM log-odds are calibrated via out-of-fold Platt scaling (`sigmoid(a·z + b)`), reducing Brier Score and Expected Calibration Error (ECE) so risk probabilities map reliably to funding priority. We audit subgroup calibration across **Dogs, Cats, Black/Dark-Coat Pets, Non-Klang Valley States, and Seniors (≥36 months)** to verify no systematic under-prioritization of disadvantaged cohorts.
- **Counterfactual Uplift & Exact Path Attributions:** Because trees are exported with weighted internal node means, our browser engine computes exact Saabas tree-path attributions per pet and simulates actionable shelter interventions (*5 photos, sterilization, vaccination/deworming, warm bio, fee waiver*) while keeping immutable traits strictly fixed.

### Model 3 — Sponsor-Match Anti-Bot & Engagement Fraud Filter
- **Problem:** Any sponsor-matched sharing pool attracts automated click farms and headless replay scripts.
- **Approach:** Trained on a documented 24,000-session behavioral benchmark (88% organic MY/SG users including shared office WiFi, 12% adversarial abuse split across headless scripts, click-farm bursts, and stealth replay bots) using a strict 75/25 temporal holdout. Compact LightGBM + Platt calibration dramatically outperforms rule-only heuristics and unsupervised `IsolationForest` on ROC-AUC, PR-AUC, and **False Positive Rate at 95% bot recall**, protecting thousands of RM per 10,000 matched shares without adding CAPTCHA friction for genuine users.

---

## 4. Operating Cost, Budget Deployment & Unit Economics (per 1,000 MAU)

Designed from day one for the **Budget Deployment Award**, FurBoost Studio eliminates all variable cloud compute:

| Line Item (1,000 Monthly Active Users) | Typical Cloud / LLM App | FurBoost Studio |
|---|---|---|
| Static Web Hosting & Global CDN | $20–$40 / mo | **$0.00 / mo** (GitHub Pages / Cloudflare Pages) |
| CV + Adoption + Anti-Bot ML Inference | $45–$180 / mo | **$0.00 / mo** (100% browser JS + Canvas, <350 KB JSON) |
| Payment Gateway (Paid Transactions Only) | ~2.0% + RM 0.25/tx | ~1.8% + RM 0.25/tx (DuitNow QR / FPX blended) |
| **Fixed Monthly Infrastructure Burn** | **$65–$220 / mo** | **$0.00 / mo** |

In our 5,000-trial **Monte Carlo simulation** (`furboost_kaggle_pipeline.ipynb`, assuming 4%–12% paid unlock conversion, avg RM 8.80 ticket, and 28% verified-share sponsor match rate at RM 2.00), **1,000 MAU generates a median ~RM 1,100+ (~USD $250+) per month in net shelter funds at ~95%+ net margin to animals**, scaling linearly to 50,000 MAU with `$0.00` marginal ML compute cost.

---

## 5. Limitations & Production Roadmap

- **Current Limitations:** (1) Classical pixel CV features capture lighting, focus, and clutter cleanly at zero cost, but cannot yet detect subtle pet eye-contact semantics like a heavy Vision Transformer (a deliberate cost-vs-accuracy tradeoff documented in our ablation); (2) Model 3 uses a documented synthetic telemetry benchmark until calibrated on real production PetFinder.my traffic logs; (3) Payment and shelter disbursement rails are sandboxed per hackathon rules.
- **Production Next Steps:** Connect Billplz/Stripe MY DuitNow QR webhooks, attach a lightweight Cloudflare D1 free-tier receipt ledger (`$0/mo` up to 50k MAU), and pilot the 1-line embed widget with 2–3 partner shelters (e.g., SPCA Selangor) to measure real adoption-speed uplift.
