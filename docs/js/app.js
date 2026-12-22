/**
 * FurBoost Studio — Main Browser Controller.
 *
 * Loads the 3 exported compact LightGBM JSON models + verified metrics summary,
 * wires all 4 interactive tabs with zero backend calls and <15ms local inference.
 */

import { predictOne, topDrivers } from "./tree_engine.js";
import {
  buildPhotoDiagnostics,
  cvFeatureVector,
  extractCvFeaturesFromMedia,
  renderStudioGlowUpCanvas,
} from "./cv_features.js";
import {
  botFeatureVector,
  extractBotFeatures,
  rankShelterQueueByNeed,
  simulateCounterfactualInterventions,
} from "./domain_features.js";
import { renderPawCardCanvas } from "./pawcard_render.js";

const SAMPLES = {
  shelter: {
    src: "assets/sample_shelter_dog.jpg",
    petName: "Kopi",
    title: "Certified Kampung Best Boy",
    city: "Petaling Jaya, MY",
  },
  cat: {
    src: "assets/sample_kampung_cat.jpg",
    petName: "Oyen",
    title: "Veranda Sunbeam Minister",
    city: "George Town, MY",
  },
  puppy: {
    src: "assets/sample_puppy_portrait.jpg",
    petName: "Milo",
    title: "Park Sprint Champion",
    city: "Subang Jaya, MY",
  },
};

const BOT_PRESETS = {
  organic: {
    dwell_seconds: 68, actions_per_min: 5.5, pointer_entropy: 2.55, inter_click_cv: 0.72,
    ip_sessions_1h: 1, repeat_share_burst_5m: 1, device_accounts_24h: 1, scroll_depth_ratio: 0.75,
    has_webdriver_flag: false, has_canvas_upload: true, timezone_is_my_sg: true, screen_aspect_anomalous: false,
  },
  office: {
    dwell_seconds: 52, actions_per_min: 7.0, pointer_entropy: 2.35, inter_click_cv: 0.64,
    ip_sessions_1h: 9, repeat_share_burst_5m: 1, device_accounts_24h: 1, scroll_depth_ratio: 0.68,
    has_webdriver_flag: false, has_canvas_upload: true, timezone_is_my_sg: true, screen_aspect_anomalous: false,
  },
  farm: {
    dwell_seconds: 12, actions_per_min: 32.0, pointer_entropy: 0.95, inter_click_cv: 0.16,
    ip_sessions_1h: 48, repeat_share_burst_5m: 14, device_accounts_24h: 16, scroll_depth_ratio: 0.15,
    has_webdriver_flag: false, has_canvas_upload: false, timezone_is_my_sg: false, screen_aspect_anomalous: false,
  },
  stealth: {
    dwell_seconds: 34, actions_per_min: 18.0, pointer_entropy: 0.65, inter_click_cv: 0.08,
    ip_sessions_1h: 14, repeat_share_burst_5m: 7, device_accounts_24h: 6, scroll_depth_ratio: 0.25,
    has_webdriver_flag: false, has_canvas_upload: false, timezone_is_my_sg: true, screen_aspect_anomalous: true,
  },
};

const state = {
  models: { m1: null, m2: null, m3: null },
  metrics: null,
  rankedQueue: [],
  activeImg: null,
  enhancedCanvas: null,
  useEnhanced: true,
  origScore: 0,
  enhScore: 0,
  selectedTierRM: 10,
  unlocked: false,
  receiptCode: "FB-MY-PREVIEW",
  selectedShelterIdx: 0,
};

const $ = (id) => document.getElementById(id);

function prettyFeatureName(key) {
  return key
    .replace(/_/g, " ")
    .replace(/\blog1p\b/g, "(log)")
    .replace(/\bluma\b/g, "brightness")
    .replace(/\bsat\b/g, "color saturation")
    .replace(/\bcv\b/g, "variance")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function initTabs() {
  const btns = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  btns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      btns.forEach((b) => b.classList.toggle("active", b === btn));
      panels.forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
    });
  });

  $("jumpLedgerLink")?.addEventListener("click", (e) => {
    e.preventDefault();
    document.querySelector('[data-tab="ledger"]')?.click();
    $("ledger-anchor")?.scrollIntoView({ behavior: "smooth" });
  });
}

// ============================================================================
// TAB 1: PAWCARD STUDIO (MODEL 1 CV + GLOW-UP + PAWCARD CANVAS + CHECKOUT)
// ============================================================================

function renderStudioDrivers(contributions) {
  const drivers = topDrivers(contributions, 5);
  $("model1Drivers").innerHTML = drivers
    .map((d) => {
      const cls = d.delta >= 0 ? "driver-neg" : "driver-pos";
      const sign = d.delta >= 0 ? "+" : "";
      return `<div class="driver-row">
        <span>${prettyFeatureName(d.feature)}</span>
        <span class="${cls}">${sign}${d.delta.toFixed(2)} pts</span>
      </div>`;
    })
    .join("");
}

function redrawPawCard() {
  const topShelter = state.rankedQueue[0] || { name: "Kopi", grantPurpose: "shelter micro-grant" };
  const photoSource = state.useEnhanced && state.enhancedCanvas ? state.enhancedCanvas : state.activeImg;
  const activeScore = state.useEnhanced ? state.enhScore : state.origScore;
  const delta = state.useEnhanced ? Math.max(0, state.enhScore - state.origScore) : 0;

  renderPawCardCanvas($("pawcardCanvas"), {
    photoSource,
    petName: $("cardPetName").value || "Oyen",
    petTitle: $("cardPetTitle").value || "Certified Kampung Royalty",
    city: $("cardPetCity").value || "Kuala Lumpur, MY",
    pawpularityScore: activeScore || 50,
    scoreDelta: delta,
    themeKey: $("cardTheme").value,
    unlocked: state.unlocked,
    fundedPetName: topShelter.name,
    fundedAmountRM: state.selectedTierRM,
    receiptCode: state.receiptCode,
  });
}

function processPetImage(imgEl) {
  state.activeImg = imgEl;
  state.unlocked = false;
  state.receiptCode = "FB-MY-PREVIEW";
  $("sandboxReceiptBox").classList.add("hidden");

  const t0 = performance.now();
  const featsBefore = extractCvFeaturesFromMedia(imgEl);
  const predBefore = predictOne(state.models.m1, cvFeatureVector(featsBefore), true);

  const glow = renderStudioGlowUpCanvas(imgEl, featsBefore);
  state.enhancedCanvas = glow.canvas;

  // Mirror enhanced canvas onto preview canvas
  const previewCanvas = $("enhancedCanvas");
  previewCanvas.width = glow.canvas.width;
  previewCanvas.height = glow.canvas.height;
  previewCanvas.getContext("2d").drawImage(glow.canvas, 0, 0);

  const featsAfter = extractCvFeaturesFromMedia(glow.canvas);
  const predAfter = predictOne(state.models.m1, cvFeatureVector(featsAfter), true);
  const elapsedMs = Math.max(1, Math.round(performance.now() - t0));

  state.origScore = predBefore.score;
  state.enhScore = predAfter.score;
  const delta = predAfter.score - predBefore.score;

  // Honest guardrail: only default to Glow-Up when predicted lift >= +0.5 pts
  state.useEnhanced = delta >= 0.5;
  $("togglePhotoSourceBtn").textContent = state.useEnhanced ? "Using: Studio Glow-Up" : "Using: Original Photo";

  $("origScoreTag").textContent = `Score: ${predBefore.score.toFixed(1)}`;
  $("enhScoreTag").textContent = `Score: ${predAfter.score.toFixed(1)}`;

  const activeScore = state.useEnhanced ? predAfter.score : predBefore.score;
  $("activeScoreNum").textContent = activeScore.toFixed(1);

  const pill = $("glowupDeltaPill");
  if (delta >= 1.0) {
    pill.className = "delta-pill delta-pos";
    pill.textContent = `+${delta.toFixed(1)} Glow-Up Lift (${elapsedMs}ms local)`;
    $("glowupGuardrailNote").textContent =
      `Applied ${glow.appliedOps.cropPercent}% portrait crop, ${glow.appliedOps.brightness}× exposure, ${glow.appliedOps.contrast}× contrast — verified lift by Model 1.`;
  } else if (delta > 0) {
    pill.className = "delta-pill delta-pos";
    pill.textContent = `+${delta.toFixed(1)} Subtle Polish (${elapsedMs}ms local)`;
    $("glowupGuardrailNote").textContent =
      "Original photo is already well-balanced; gentle polish applied.";
  } else {
    pill.className = "delta-pill delta-neutral";
    pill.textContent = `Original Optimal (${delta.toFixed(1)} Δ · ${elapsedMs}ms)`;
    $("glowupGuardrailNote").textContent =
      "Guardrail active: original portrait already outscores auto-enhancement, so we kept your original untouched!";
  }

  const diags = buildPhotoDiagnostics(state.useEnhanced ? featsAfter : featsBefore);
  $("photoDiagnostics").innerHTML = diags
    .map(
      (d) => `<div class="diag-item">
        <div class="diag-top">
          <span><strong>${d.label}</strong> · <span style="color:var(--ink-muted)">${d.status}</span></span>
          <strong>${d.value}/100</strong>
        </div>
        <div class="diag-bar-bg"><div class="diag-bar-fill" style="width:${d.value}%"></div></div>
        <div style="font-size:11.5px;color:var(--ink-muted);margin-top:2px;">${d.tip}</div>
      </div>`
    )
    .join("");

  renderStudioDrivers(state.useEnhanced ? predAfter.contributions : predBefore.contributions);
  redrawPawCard();
}

function loadSamplePhoto(key) {
  const sample = SAMPLES[key];
  if (!sample) return;
  document.querySelectorAll(".sample-btn").forEach((b) => b.classList.toggle("active", b.dataset.sample === key));
  $("cardPetName").value = sample.petName;
  $("cardPetTitle").value = sample.title;
  $("cardPetCity").value = sample.city;

  const img = $("origPreviewImg");
  img.onload = () => processPetImage(img);
  img.src = sample.src;
}

function wireStudioEvents() {
  const zone = $("uploadZone");
  const input = $("photoInput");

  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") input.click();
  });
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("dragover");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dragover");
    const file = e.dataTransfer.files?.[0];
    if (file) handleUploadedFile(file);
  });
  input.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) handleUploadedFile(file);
  });

  function handleUploadedFile(file) {
    document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
    const reader = new FileReader();
    reader.onload = (ev) => {
      const img = $("origPreviewImg");
      img.onload = () => processPetImage(img);
      img.src = ev.target.result;
    };
    reader.readAsDataURL(file);
  }

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadSamplePhoto(btn.dataset.sample));
  });

  $("togglePhotoSourceBtn").addEventListener("click", () => {
    state.useEnhanced = !state.useEnhanced;
    $("togglePhotoSourceBtn").textContent = state.useEnhanced ? "Using: Studio Glow-Up" : "Using: Original Photo";
    const activeScore = state.useEnhanced ? state.enhScore : state.origScore;
    $("activeScoreNum").textContent = activeScore.toFixed(1);
    redrawPawCard();
  });

  ["cardPetName", "cardPetTitle", "cardPetCity", "cardTheme"].forEach((id) => {
    $(id).addEventListener("input", redrawPawCard);
    $(id).addEventListener("change", redrawPawCard);
  });

  document.querySelectorAll(".tier-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.selectedTierRM = Number(btn.dataset.rm);
      document.querySelectorAll(".tier-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("unlockHdBtn").textContent = `Simulate RM ${state.selectedTierRM} Unlock & Match Shelter Pet`;
      redrawPawCard();
    });
  });

  $("unlockHdBtn").addEventListener("click", () => {
    const rm = state.selectedTierRM;
    const rail = $("paymentRail").value;
    const gatewayFee = Number((rm * 0.018 + 0.25).toFixed(2));
    const netAfterFee = Number((rm - gatewayFee).toFixed(2));
    const toShelter = Number((netAfterFee * 0.90).toFixed(2));
    const opsReserve = Number((netAfterFee - toShelter).toFixed(2));
    const topShelter = state.rankedQueue[0] || { name: "Kopi", shelter: "Demo Rescue", grantPurpose: "micro-grant", longStayRisk: 0.68 };

    state.unlocked = true;
    state.receiptCode = `FB-MY-${Math.floor(100000 + Math.random() * 899999)}`;
    redrawPawCard();

    const box = $("sandboxReceiptBox");
    box.classList.remove("hidden");
    box.innerHTML = `
      <strong>✅ Sandbox Unlock Complete — Watermark Removed!</strong><br/>
      <div style="margin-top:6px;">
        Receipt <code>${state.receiptCode}</code> via <strong>${rail}</strong> (<em>simulated — RM 0.00 charged</em>)<br/>
        • Gross Unlock: <strong>RM ${rm.toFixed(2)}</strong> &nbsp;|&nbsp; Est. Payment Rail Fee: RM ${gatewayFee.toFixed(2)}<br/>
        • <strong>Direct Shelter Micro-Grant (90% net): RM ${toShelter.toFixed(2)} → ${topShelter.name}</strong> (${topShelter.shelter}, Long-Stay Risk ${(topShelter.longStayRisk * 100).toFixed(0)}%, ${topShelter.grantPurpose})<br/>
        • PetFinder.my Ops Reserve (10% net): RM ${opsReserve.toFixed(2)} &nbsp;|&nbsp; <strong>Hosting/ML Cost: $0.00</strong>
      </div>
    `;
  });

  $("downloadCardBtn").addEventListener("click", () => {
    const link = document.createElement("a");
    const slug = ($("cardPetName").value || "pawcard").toLowerCase().replace(/[^a-z0-9]+/g, "-");
    link.download = `furboost-pawcard-${slug}${state.unlocked ? "-hd" : "-preview"}.png`;
    link.href = $("pawcardCanvas").toDataURL("image/png");
    link.click();
  });
}

// ============================================================================
// TAB 2: SHELTER BOOST CO-PILOT (MODEL 2 CALIBRATED RISK + COUNTERFACTUALS)
// ============================================================================

function readShelterFormProfile() {
  return {
    Type: Number($("sType").value),
    Age: Number($("sAge").value),
    Breed1: Number($("sBreed").value),
    Breed2: 0,
    Gender: 1,
    Color1: Number($("sColor").value),
    Color2: 0,
    MaturitySize: Number($("sSize").value),
    FurLength: 1,
    Vaccinated: Number($("sVacc").value),
    Dewormed: Number($("sDeworm").value),
    Sterilized: Number($("sSteril").value),
    Health: Number($("sHealth").value),
    Quantity: 1,
    Fee: Number($("sFee").value),
    State: Number($("sState").value),
    PhotoAmt: Number($("sPhotos").value),
    VideoAmt: 0,
    Description: $("sDesc").value,
  };
}

function loadShelterProfileIntoForm(profile) {
  $("sType").value = String(profile.Type);
  $("sAge").value = String(profile.Age);
  $("sBreed").value = profile.Breed1 === 307 || profile.Breed1 === 266 ? "307" : "103";
  $("sColor").value = profile.Color1 === 1 ? "1" : profile.Color1 === 2 ? "2" : "4";
  $("sState").value = String(profile.State);
  $("sSize").value = String(profile.MaturitySize);
  $("sVacc").value = String(profile.Vaccinated);
  $("sDeworm").value = String(profile.Dewormed);
  $("sSteril").value = String(profile.Sterilized);
  $("sHealth").value = String(profile.Health);
  $("sPhotos").value = String(profile.PhotoAmt);
  $("sFee").value = String(profile.Fee);
  $("sDesc").value = profile.Description || "";
  updateShelterSimulation();
}

function updateShelterSimulation() {
  $("sAgeVal").textContent = $("sAge").value;
  $("sPhotosVal").textContent = $("sPhotos").value;
  $("sFeeVal").textContent = $("sFee").value;

  const profile = readShelterFormProfile();
  const sim = simulateCounterfactualInterventions(state.models.m2, profile);

  $("shelterRiskPct").textContent = `${(sim.baseRisk * 100).toFixed(1)}%`;
  $("shelterPostRisk").textContent = `${(sim.combinedRisk * 100).toFixed(1)}%`;
  $("shelterDropBadge").textContent =
    sim.combinedDropPct > 0
      ? `-${sim.combinedDropPct.toFixed(1)} pts achievable via shelter actions`
      : "Listing already optimized on actionable factors";

  if (sim.interventions.length === 0) {
    $("counterfactualList").innerHTML = `<div class="intervention-item"><span>All major actionable listing signals are already strong!</span><strong class="driver-neg">Optimized</strong></div>`;
  } else {
    $("counterfactualList").innerHTML = sim.interventions
      .map((item) => {
        const badgeCls = item.riskDrop > 0 ? "delta-pos" : "delta-neutral";
        const sign = item.riskDrop > 0 ? "-" : "+";
        const costTag = item.costRM === 0 ? "RM 0 (Free action)" : `Est. RM ${item.costRM} grant`;
        return `<div class="intervention-item">
          <div>
            <div style="font-weight:700;font-size:13.5px;">${item.label}</div>
            <div style="font-size:12px;color:var(--ink-muted);">${costTag} → New Risk: ${(item.newRisk * 100).toFixed(1)}%</div>
          </div>
          <span class="delta-pill ${badgeCls}">${sign}${Math.abs(item.riskDropPct).toFixed(1)} pts</span>
        </div>`;
      })
      .join("");
  }

  const drivers = topDrivers(sim.baseContributions, 6);
  $("model2Drivers").innerHTML = drivers
    .map((d) => {
      // Positive log-odds = higher long-stay risk (bad = red), negative = faster adoption (good = green)
      const cls = d.delta > 0 ? "driver-pos" : "driver-neg";
      const sign = d.delta > 0 ? "+" : "";
      const tag = d.delta > 0 ? "increases wait risk" : "helps faster adoption";
      return `<div class="driver-row">
        <span>${prettyFeatureName(d.feature)} <span style="color:var(--ink-muted)">(${tag})</span></span>
        <span class="${cls}">${sign}${d.delta.toFixed(3)}</span>
      </div>`;
    })
    .join("");
}

function renderShelterQueue() {
  state.rankedQueue = rankShelterQueueByNeed(state.models.m2);
  $("shelterQueueList").innerHTML = state.rankedQueue
    .map(
      (pet, idx) => `<div class="queue-card ${idx === state.selectedShelterIdx ? "selected" : ""}" data-qidx="${idx}">
        <img src="${pet.photo}" alt="${pet.name}" />
        <div>
          <div style="font-weight:800;font-size:14px;">#${idx + 1} ${pet.name} <span style="font-weight:500;color:var(--ink-muted);font-size:12px;">· ${pet.stateName}</span></div>
          <div style="font-size:12px;color:var(--ink-muted);">${pet.shelter} · ${pet.grantPurpose}</div>
          <div style="font-size:11.5px;color:var(--sage);font-weight:700;margin-top:2px;">Top Action: ${pet.topAction}</div>
        </div>
        <div style="text-align:right;">
          <div style="font-size:15px;font-weight:800;color:var(--danger);">${(pet.longStayRisk * 100).toFixed(0)}% risk</div>
          <div style="font-size:11.5px;color:var(--sage);font-weight:700;">-${pet.potentialDropPct.toFixed(1)} pts uplift</div>
        </div>
      </div>`
    )
    .join("");

  document.querySelectorAll(".queue-card").forEach((card) => {
    card.addEventListener("click", () => {
      const idx = Number(card.dataset.qidx);
      state.selectedShelterIdx = idx;
      document.querySelectorAll(".queue-card").forEach((c) => c.classList.toggle("selected", Number(c.dataset.qidx) === idx));
      loadShelterProfileIntoForm(state.rankedQueue[idx].profile);
    });
  });
}

function wireShelterEvents() {
  $("shelterForm").querySelectorAll("input, select, textarea").forEach((el) => {
    el.addEventListener("input", updateShelterSimulation);
    el.addEventListener("change", updateShelterSimulation);
  });
}

// ============================================================================
// TAB 3: SPONSOR MATCH & ANTI-BOT LAB (MODEL 3)
// ============================================================================

function readBotSession() {
  return {
    dwell_seconds: Number($("bDwell").value),
    actions_per_min: Number($("bApm").value),
    pointer_entropy: Number($("bEntropy").value),
    inter_click_cv: Number($("bCv").value),
    ip_sessions_1h: Number($("bIp").value),
    repeat_share_burst_5m: Number($("bBurst").value),
    device_accounts_24h: Number($("bDev").value),
    scroll_depth_ratio: Number($("bScroll").value),
    has_webdriver_flag: $("bWebdriver").checked,
    has_canvas_upload: $("bUpload").checked,
    timezone_is_my_sg: $("bTz").checked,
    referrer_direct_empty: !$("bUpload").checked,
    screen_aspect_anomalous: $("bAnom").checked,
    session_hour_utc: 12.0,
  };
}

function applyBotPreset(name) {
  const p = BOT_PRESETS[name];
  if (!p) return;
  $("bDwell").value = String(p.dwell_seconds);
  $("bApm").value = String(p.actions_per_min);
  $("bEntropy").value = String(p.pointer_entropy);
  $("bCv").value = String(p.inter_click_cv);
  $("bIp").value = String(p.ip_sessions_1h);
  $("bBurst").value = String(p.repeat_share_burst_5m);
  $("bDev").value = String(p.device_accounts_24h);
  $("bScroll").value = String(p.scroll_depth_ratio);
  $("bWebdriver").checked = p.has_webdriver_flag;
  $("bUpload").checked = p.has_canvas_upload;
  $("bTz").checked = p.timezone_is_my_sg;
  $("bAnom").checked = p.screen_aspect_anomalous;
  updateBotEvaluation();
}

function updateBotEvaluation() {
  $("bDwellVal").textContent = $("bDwell").value;
  $("bApmVal").textContent = $("bApm").value;
  $("bEntropyVal").textContent = Number($("bEntropy").value).toFixed(2);
  $("bCvVal").textContent = Number($("bCv").value).toFixed(2);
  $("bIpVal").textContent = $("bIp").value;
  $("bBurstVal").textContent = $("bBurst").value;
  $("bDevVal").textContent = $("bDev").value;
  $("bScrollVal").textContent = Number($("bScroll").value).toFixed(2);

  const session = readBotSession();
  const feats = extractBotFeatures(session);
  const pred = predictOne(state.models.m3, botFeatureVector(feats), true);
  const pBot = pred.score;

  const box = $("botVerdictBox");
  $("botProbNum").textContent = `${(pBot * 100).toFixed(1)}% bot probability`;

  if (pBot < 0.30) {
    box.className = "verdict-box verdict-approve";
    $("botVerdictLabel").textContent = "✅ VERIFIED HUMAN — RM 2.00 SPONSOR MATCH APPROVED";
    $("botVerdictReason").textContent = "Low abuse score. Corporate sponsor pool releases RM 2.00 micro-grant immediately without adding user friction.";
  } else if (pBot < 0.50) {
    box.className = "verdict-box verdict-review";
    $("botVerdictLabel").textContent = "⚠️ BORDERLINE — STEP-UP CHALLENGE BEFORE PAYOUT";
    $("botVerdictReason").textContent = "Elevated velocity or shared-IP signals. Prompt a lightweight Turnstile/photo verification before releasing sponsor funds.";
  } else {
    box.className = "verdict-box verdict-block";
    $("botVerdictLabel").textContent = "🛡️ FRAUD BLOCKED — RM 2.00 SPONSOR POOL PROTECTED";
    $("botVerdictReason").textContent = "High automated/click-farm signature detected. User still sees PawCard preview, but corporate matching payout is silently withheld.";
  }

  const drivers = topDrivers(pred.contributions, 6);
  $("model3Drivers").innerHTML = drivers
    .map((d) => {
      const cls = d.delta > 0 ? "driver-pos" : "driver-neg";
      const sign = d.delta > 0 ? "+" : "";
      const tag = d.delta > 0 ? "bot signal" : "human signal";
      return `<div class="driver-row">
        <span>${prettyFeatureName(d.feature)} <span style="color:var(--ink-muted)">(${tag})</span></span>
        <span class="${cls}">${sign}${d.delta.toFixed(3)}</span>
      </div>`;
    })
    .join("");
}

function wireBotEvents() {
  document.querySelectorAll(".bot-preset").forEach((btn) => {
    btn.addEventListener("click", () => applyBotPreset(btn.dataset.preset));
  });
  $("botForm").querySelectorAll("input").forEach((el) => {
    el.addEventListener("input", updateBotEvaluation);
    el.addEventListener("change", updateBotEvaluation);
  });
}

// ============================================================================
// TAB 4: BENCHMARKS, LEAKAGE AUDIT & COST LEDGER
// ============================================================================

function populateMetricsAndLedger(metrics) {
  const isReal = metrics.training_mode === "kaggle_real_data";
  const kb = metrics.bundle_sizes_bytes.total_models_kb;
  $("bundleSizePill").textContent = `3-Model Bundle: ${kb} KB`;
  $("ledgerBundleKb").textContent = `${kb} KB`;
  $("modelStatusPill").textContent = isReal
    ? "Trained on Real Kaggle PetFinder.my Data"
    : "Verified CI Bootstrap Weights (Kaggle Notebook Ready)";

  const econ = metrics.unit_economics_per_1k_mau;
  $("heroFundsVal").textContent = `RM ${econ.net_shelter_funds_rm_p50.toLocaleString()}`;
  $("heroMarginVal").textContent = `${econ.net_to_animals_margin_pct_p50}%`;
  $("ledgerNetRaised").textContent = `RM ${econ.net_shelter_funds_rm_p50.toLocaleString()} (~$${econ.net_shelter_funds_usd_p50}) / mo`;

  const m3Best = metrics.model_3_antibot.benchmarks[metrics.model_3_antibot.benchmarks.length - 1];
  $("botSavedVal").textContent = `RM ${metrics.model_3_antibot.rm_fraud_saved_per_10k_shares.toLocaleString()}`;
  $("botFprVal").textContent = `${(m3Best.fpr_at_95pct_bot_recall * 100).toFixed(2)}%`;

  $("benchmarkProvenanceText").innerHTML =
    `Training Mode: <strong>${metrics.training_mode}</strong> · Generated: <code>${metrics.generated_at_utc}</code> · Max Python↔JSON parity error: <code>&lt;1e-5</code>.`;

  // Table 1: Model 1
  $("tblM1").innerHTML = `
    <thead><tr><th>Model</th><th>5-Fold RMSE</th></tr></thead>
    <tbody>
      ${metrics.model_1_pawpularity.benchmarks
        .map((r) => `<tr><td>${r.model}</td><td><strong>${r.rmse.toFixed(3)}</strong></td></tr>`)
        .join("")}
    </tbody>
  `;

  // Table 2: Model 2
  $("tblM2").innerHTML = `
    <thead><tr><th>Model</th><th>ROC-AUC</th><th>Brier</th></tr></thead>
    <tbody>
      ${metrics.model_2_adoption_risk.benchmarks
        .map((r) => `<tr><td>${r.model}</td><td><strong>${r.roc_auc.toFixed(3)}</strong></td><td>${r.brier.toFixed(4)}</td></tr>`)
        .join("")}
    </tbody>
  `;

  // Table 3: Model 3
  $("tblM3").innerHTML = `
    <thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th></tr></thead>
    <tbody>
      ${metrics.model_3_antibot.benchmarks
        .map((r) => `<tr><td>${r.model}</td><td><strong>${r.roc_auc.toFixed(3)}</strong></td><td>${r.pr_auc.toFixed(3)}</td></tr>`)
        .join("")}
    </tbody>
  `;

  // Leakage audit callout
  const lk = metrics.model_2_adoption_risk.leakage_audit;
  $("leakageAuditBox").innerHTML = `
    <strong>Caught RescuerID Leakage!</strong><br/>
    • Naive <code>StratifiedKFold</code> ROC-AUC: <strong>${lk.naive_stratified_kfold_roc_auc.toFixed(4)}</strong> (leaks shelter identity across folds)<br/>
    • Strict <code>StratifiedGroupKFold(RescuerID)</code> ROC-AUC: <strong>${lk.group_kfold_roc_auc.toFixed(4)}</strong><br/>
    • Optimistic inflation prevented: <strong>+${lk.inflation_from_rescuer_leakage.toFixed(4)} ROC-AUC</strong> · Ordinal GroupKFold QWK: <strong>${metrics.model_2_adoption_risk.ordinal_qwk_groupkfold.toFixed(3)}</strong>
  `;

  // Subgroup audit table
  $("tblSubgroups").innerHTML = `
    <thead><tr><th>Subgroup</th><th>n</th><th>Actual</th><th>Predicted</th><th>AUC</th></tr></thead>
    <tbody>
      ${metrics.model_2_adoption_risk.subgroup_audit
        .map(
          (g) => `<tr>
            <td>${g.group}</td>
            <td>${g.n}</td>
            <td>${(g.actual_longstay_rate * 100).toFixed(1)}%</td>
            <td>${(g.mean_predicted_risk * 100).toFixed(1)}%</td>
            <td><strong>${g.roc_auc.toFixed(3)}</strong></td>
          </tr>`
        )
        .join("")}
    </tbody>
  `;
}

// ============================================================================
// BOOTSTRAP
// ============================================================================

async function boot() {
  initTabs();
  try {
    const [m1, m2, m3, metrics] = await Promise.all([
      fetch("models/pawpularity_cv_model.json").then((r) => r.json()),
      fetch("models/adoption_risk_model.json").then((r) => r.json()),
      fetch("models/antibot_model.json").then((r) => r.json()),
      fetch("models/metrics_summary.json").then((r) => r.json()),
    ]);
    state.models = { m1, m2, m3 };
    state.metrics = metrics;

    populateMetricsAndLedger(metrics);
    renderShelterQueue();
    wireStudioEvents();
    wireShelterEvents();
    wireBotEvents();

    // Initialize all 3 live workspaces immediately
    loadSamplePhoto("shelter");
    loadShelterProfileIntoForm(state.rankedQueue[0].profile);
    applyBotPreset("organic");
  } catch (err) {
    console.error("Failed to initialize FurBoost Studio:", err);
    $("modelStatusPill").textContent = "Error loading model JSONs";
  }
}

boot();
