/**
 * FurBoost Studio — Client-Side 24-Feature CV Extractor & Deterministic Studio Glow-Up.
 *
 * Mirrors ml/features.py line-for-line for exact Python <-> JS numerical parity (<1e-5).
 * Runs in <15ms directly inside browser HTML5 Canvas with $0 GPU / $0 server cost.
 */

export const CV_GRID_SIZE = 64;

export const CV_FEATURE_NAMES = [
  "luma_mean",
  "luma_std",
  "luma_p05",
  "luma_p95",
  "dynamic_range",
  "shadow_clip_ratio",
  "highlight_clip_ratio",
  "sat_mean",
  "sat_std",
  "center_luma",
  "border_luma",
  "center_border_luma_diff",
  "center_sat",
  "border_sat",
  "center_border_sat_diff",
  "center_sharpness",
  "border_sharpness",
  "sharpness_focus_ratio",
  "edge_density",
  "cage_bar_score",
  "warmth_index",
  "thirds_energy",
  "color_entropy",
  "aspect_ratio_clamped",
];

function round6(x) {
  return Math.round(x * 1e6) / 1e6;
}

function percentileSorted(sortedVals, q) {
  const n = sortedVals.length;
  if (n === 0) return 0.0;
  const idx = q * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(lo + 1, n - 1);
  const frac = idx - lo;
  return sortedVals[lo] * (1.0 - frac) + sortedVals[hi] * frac;
}

/**
 * Compute 24 deterministic CV features from a flattened RGB byte buffer
 * of length gridSize * gridSize * 3 (0..255).
 */
export function extractCvFeaturesFromRgbGrid(rgbFlat, origWidth, origHeight, gridSize = CV_GRID_SIZE) {
  const nPix = gridSize * gridSize;
  if (rgbFlat.length !== nPix * 3) {
    throw new Error(`Expected ${nPix * 3} RGB bytes, got ${rgbFlat.length}`);
  }

  const luma = new Float64Array(nPix);
  const sat = new Float64Array(nPix);
  const hist = new Int32Array(64);

  let shadowCnt = 0;
  let highlightCnt = 0;

  const cLo = Math.floor(gridSize / 4);
  const cHi = gridSize - cLo;

  let lumaSum = 0.0;
  let satSum = 0.0;
  let warmSum = 0.0;

  let cLumaSum = 0.0;
  let cSatSum = 0.0;
  let cCnt = 0;
  let bLumaSum = 0.0;
  let bSatSum = 0.0;
  let bCnt = 0;

  for (let y = 0; y < gridSize; y++) {
    const inY = y >= cLo && y < cHi;
    const rowOff = y * gridSize;
    for (let x = 0; x < gridSize; x++) {
      const i = rowOff + x;
      const p = i * 3;
      const r = rgbFlat[p] / 255.0;
      const g = rgbFlat[p + 1] / 255.0;
      const b = rgbFlat[p + 2] / 255.0;

      const yVal = 0.299 * r + 0.587 * g + 0.114 * b;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const sVal = mx <= 1e-6 ? 0.0 : (mx - mn) / mx;
      const wVal = r - b;

      luma[i] = yVal;
      sat[i] = sVal;

      lumaSum += yVal;
      satSum += sVal;
      warmSum += wVal;

      if (yVal < 0.08) shadowCnt++;
      else if (yVal > 0.94) highlightCnt++;

      const rb = Math.min(3, Math.floor(r * 4.0));
      const gb = Math.min(3, Math.floor(g * 4.0));
      const bb = Math.min(3, Math.floor(b * 4.0));
      hist[(rb << 4) | (gb << 2) | bb]++;

      if (inY && x >= cLo && x < cHi) {
        cLumaSum += yVal;
        cSatSum += sVal;
        cCnt++;
      } else {
        bLumaSum += yVal;
        bSatSum += sVal;
        bCnt++;
      }
    }
  }

  const lumaMean = lumaSum / nPix;
  const satMean = satSum / nPix;
  const warmthIndex = warmSum / nPix;

  let lumaVar = 0.0;
  let satVar = 0.0;
  for (let i = 0; i < nPix; i++) {
    const dl = luma[i] - lumaMean;
    const ds = sat[i] - satMean;
    lumaVar += dl * dl;
    satVar += ds * ds;
  }
  const lumaStd = Math.sqrt(lumaVar / nPix);
  const satStd = Math.sqrt(satVar / nPix);

  const sortedLuma = Float64Array.from(luma).sort();
  const lumaP05 = percentileSorted(sortedLuma, 0.05);
  const lumaP95 = percentileSorted(sortedLuma, 0.95);
  const dynamicRange = lumaP95 - lumaP05;

  const centerLuma = cLumaSum / Math.max(cCnt, 1);
  const borderLuma = bLumaSum / Math.max(bCnt, 1);
  const centerSat = cSatSum / Math.max(cCnt, 1);
  const borderSat = bSatSum / Math.max(bCnt, 1);

  let cLapSum = 0.0;
  let cLapCnt = 0;
  let bLapSum = 0.0;
  let bLapCnt = 0;
  let strongEdgeCnt = 0;
  const interiorCnt = (gridSize - 2) * (gridSize - 2);
  let gxSum = 0.0;
  let gySum = 0.0;
  let thirdsSum = 0.0;
  let thirdsCnt = 0;

  const t1 = gridSize / 3.0;
  const t2 = (2.0 * gridSize) / 3.0;

  for (let y = 1; y < gridSize - 1; y++) {
    const inY = y >= cLo && y < cHi;
    const nearTy = Math.abs(y - t1) <= 4.0 || Math.abs(y - t2) <= 4.0;
    const rowOff = y * gridSize;
    for (let x = 1; x < gridSize - 1; x++) {
      const i = rowOff + x;
      const cV = luma[i];
      const up = luma[i - gridSize];
      const dn = luma[i + gridSize];
      const lf = luma[i - 1];
      const rt = luma[i + 1];

      const lap = Math.abs(4.0 * cV - up - dn - lf - rt);
      const gx = Math.abs(rt - lf);
      const gy = Math.abs(dn - up);
      const grad = gx + gy;

      gxSum += gx;
      gySum += gy;
      if (grad > 0.18) strongEdgeCnt++;

      if (inY && x >= cLo && x < cHi) {
        cLapSum += lap;
        cLapCnt++;
      } else {
        bLapSum += lap;
        bLapCnt++;
      }

      const nearTx = Math.abs(x - t1) <= 4.0 || Math.abs(x - t2) <= 4.0;
      if (nearTy && nearTx) {
        thirdsSum += grad;
        thirdsCnt++;
      }
    }
  }

  const centerSharpness = cLapSum / Math.max(cLapCnt, 1);
  const borderSharpness = bLapSum / Math.max(bLapCnt, 1);
  const sharpnessFocusRatio = centerSharpness / (borderSharpness + 0.015);
  const edgeDensity = strongEdgeCnt / Math.max(interiorCnt, 1);

  const gradTotal = gxSum + gySum + 1e-6;
  const axisAnisotropy = Math.abs(gxSum - gySum) / gradTotal;
  const cageBarScore = borderSharpness * (0.5 + axisAnisotropy);
  const thirdsEnergy = thirdsSum / Math.max(thirdsCnt, 1);

  let entropy = 0.0;
  const maxEnt = Math.log(64.0);
  for (let i = 0; i < 64; i++) {
    if (hist[i] > 0) {
      const pBin = hist[i] / nPix;
      entropy -= pBin * Math.log(pBin);
    }
  }
  const colorEntropy = entropy / maxEnt;
  const ar = origWidth / Math.max(origHeight, 1.0);
  const aspectRatioClamped = Math.max(0.4, Math.min(2.5, ar));

  return {
    luma_mean: round6(lumaMean),
    luma_std: round6(lumaStd),
    luma_p05: round6(lumaP05),
    luma_p95: round6(lumaP95),
    dynamic_range: round6(dynamicRange),
    shadow_clip_ratio: round6(shadowCnt / nPix),
    highlight_clip_ratio: round6(highlightCnt / nPix),
    sat_mean: round6(satMean),
    sat_std: round6(satStd),
    center_luma: round6(centerLuma),
    border_luma: round6(borderLuma),
    center_border_luma_diff: round6(centerLuma - borderLuma),
    center_sat: round6(centerSat),
    border_sat: round6(borderSat),
    center_border_sat_diff: round6(centerSat - borderSat),
    center_sharpness: round6(centerSharpness),
    border_sharpness: round6(borderSharpness),
    sharpness_focus_ratio: round6(sharpnessFocusRatio),
    edge_density: round6(edgeDensity),
    cage_bar_score: round6(cageBarScore),
    warmth_index: round6(warmthIndex),
    thirds_energy: round6(thirdsEnergy),
    color_entropy: round6(colorEntropy),
    aspect_ratio_clamped: round6(aspectRatioClamped),
  };
}

export function cvFeatureVector(featDict) {
  return CV_FEATURE_NAMES.map((name) => Number(featDict[name]));
}

/**
 * Extract 24 CV features directly from an HTMLImageElement or HTMLCanvasElement.
 */
export function extractCvFeaturesFromMedia(imgOrCanvas) {
  const origW = imgOrCanvas.naturalWidth || imgOrCanvas.width;
  const origH = imgOrCanvas.naturalHeight || imgOrCanvas.height;

  const off = document.createElement("canvas");
  off.width = CV_GRID_SIZE;
  off.height = CV_GRID_SIZE;
  const ctx = off.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "medium";
  ctx.drawImage(imgOrCanvas, 0, 0, CV_GRID_SIZE, CV_GRID_SIZE);

  const rgba = ctx.getImageData(0, 0, CV_GRID_SIZE, CV_GRID_SIZE).data;
  const rgb = new Uint8Array(CV_GRID_SIZE * CV_GRID_SIZE * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i];
    rgb[j + 1] = rgba[i + 1];
    rgb[j + 2] = rgba[i + 2];
  }
  return extractCvFeaturesFromRgbGrid(rgb, origW, origH, CV_GRID_SIZE);
}

/**
 * Deterministic Studio Glow-Up enhancement on an offscreen HTML5 Canvas:
 *  - Gentle portrait-focused crop (removes cluttered shelter walls/bars)
 *  - Adaptive exposure & warm portrait contrast lift
 *  - Subtle soft-edge vignette to spotlight the pet's face and eyes
 */
export function renderStudioGlowUpCanvas(img, featsBefore) {
  const origW = img.naturalWidth || img.width;
  const origH = img.naturalHeight || img.height;

  // Smart crop: pull in 9% when cluttered/wide to bring pet closer to center
  const cropRatio = featsBefore.cage_bar_score > 0.10 || featsBefore.sharpness_focus_ratio < 1.15 ? 0.095 : 0.055;
  const sx = Math.round(origW * cropRatio);
  const sy = Math.round(origH * cropRatio * 0.85);
  const sw = Math.max(64, origW - 2 * sx);
  const sh = Math.max(64, origH - 2 * sy);

  const maxDim = 900;
  const scale = Math.min(1, maxDim / Math.max(sw, sh));
  const outW = Math.round(sw * scale);
  const outH = Math.round(sh * scale);

  const canvas = document.createElement("canvas");
  canvas.width = outW;
  canvas.height = outH;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  // Adaptive exposure gain
  let brightGain = 1.04;
  if (featsBefore.luma_mean < 0.44) {
    brightGain = Math.min(1.30, 0.52 / Math.max(featsBefore.luma_mean, 0.20));
  } else if (featsBefore.luma_mean > 0.72) {
    brightGain = 0.93;
  }
  const contrastGain = featsBefore.dynamic_range < 0.55 ? 1.14 : 1.07;
  const satGain = featsBefore.sat_mean < 0.34 ? 1.14 : 1.05;

  ctx.filter = `brightness(${brightGain.toFixed(2)}) contrast(${contrastGain.toFixed(2)}) saturate(${satGain.toFixed(2)})`;
  ctx.drawImage(img, sx, sy, sw, sh, 0, 0, outW, outH);
  ctx.filter = "none";

  // Subtle warm center spotlight + gentle border calm (increases center_border_luma_diff cleanly)
  const rad = ctx.createRadialGradient(
    outW * 0.5, outH * 0.46, outW * 0.22,
    outW * 0.5, outH * 0.5, Math.max(outW, outH) * 0.75
  );
  rad.addColorStop(0, "rgba(255, 246, 232, 0.07)");
  rad.addColorStop(0.65, "rgba(255, 246, 232, 0.0)");
  rad.addColorStop(1, "rgba(24, 18, 14, 0.16)");
  ctx.fillStyle = rad;
  ctx.fillRect(0, 0, outW, outH);

  return {
    canvas,
    appliedOps: {
      cropPercent: Math.round(cropRatio * 100),
      brightness: Number(brightGain.toFixed(2)),
      contrast: Number(contrastGain.toFixed(2)),
      saturation: Number(satGain.toFixed(2)),
    },
  };
}

/**
 * Translate raw 24 CV metrics into actionable human photography diagnostics.
 */
export function buildPhotoDiagnostics(feats) {
  return [
    {
      label: "Lighting & Exposure",
      value: Math.round(Math.max(0, Math.min(100, 100 - Math.abs(feats.luma_mean - 0.54) * 210))),
      status: feats.luma_mean < 0.38 ? "Too Dim" : feats.luma_mean > 0.72 ? "Overexposed" : "Balanced",
      tip: feats.luma_mean < 0.38 ? "Move near a window or apply Studio Glow-Up." : "Exposure is in the sweet spot.",
    },
    {
      label: "Subject Focus Separation",
      value: Math.round(Math.max(0, Math.min(100, (feats.sharpness_focus_ratio / 1.8) * 100))),
      status: feats.sharpness_focus_ratio >= 1.15 ? "Crisp Center" : "Flat / Busy",
      tip: feats.sharpness_focus_ratio < 1.15 ? "Tighter portrait crop isolates eyes from background." : "Pet stands out cleanly from background.",
    },
    {
      label: "Center Spotlight Contrast",
      value: Math.round(Math.max(0, Math.min(100, 50 + feats.center_border_luma_diff * 220))),
      status: feats.center_border_luma_diff >= 0.02 ? "Popping" : "Shadowed Subject",
      tip: feats.center_border_luma_diff < 0.02 ? "Pet is darker than backdrop — lift midtones." : "Good subject-to-backdrop contrast.",
    },
    {
      label: "Background Clutter / Cage Proxy",
      value: Math.round(Math.max(0, Math.min(100, 100 - feats.cage_bar_score * 320))),
      status: feats.cage_bar_score > 0.14 ? "Cluttered / Bars" : "Clean Frame",
      tip: feats.cage_bar_score > 0.14 ? "High border line energy detected (mesh/wall) — crop in." : "Minimal distracting background lines.",
    },
    {
      label: "Color Warmth & Vibrancy",
      value: Math.round(Math.max(0, Math.min(100, 48 + feats.warmth_index * 180 + feats.sat_mean * 45))),
      status: feats.warmth_index < -0.04 ? "Cool / Fluorescent" : "Warm & Inviting",
      tip: feats.warmth_index < -0.04 ? "Fluorescent tint detected — warm tone boosts clicks." : "Natural inviting daylight tone.",
    },
    {
      label: "Shadow Detail Preservation",
      value: Math.round(Math.max(0, Math.min(100, (1 - feats.shadow_clip_ratio * 2.5) * 100))),
      status: feats.shadow_clip_ratio > 0.12 ? "Crushed Shadows" : "Clean Detail",
      tip: feats.shadow_clip_ratio > 0.12 ? "Dark fur detail is clipping — gentle lift helps dark coats." : "Good detail in dark areas.",
    },
  ];
}
