/**
 * FurBoost Studio — Automated Python <-> Browser JS Parity & Contract Tests.
 * Runs via Node built-in test runner (`node --test tests/test_parity.mjs`) with zero npm dependencies.
 */

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { predictOne } from "../docs/js/tree_engine.js";
import { CV_FEATURE_NAMES, CV_GRID_SIZE, extractCvFeaturesFromRgbGrid } from "../docs/js/cv_features.js";
import {
  adoptionFeatureVector,
  botFeatureVector,
  extractAdoptionFeatures,
  extractBotFeatures,
  rankShelterQueueByNeed,
  simulateCounterfactualInterventions,
} from "../docs/js/domain_features.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODELS_DIR = path.resolve(__dirname, "../docs/models");

function loadJson(filename) {
  return JSON.parse(fs.readFileSync(path.join(MODELS_DIR, filename), "utf-8"));
}

function buildDeterministicRgbGrid() {
  const rgb = new Uint8Array(CV_GRID_SIZE * CV_GRID_SIZE * 3);
  let p = 0;
  for (let y = 0; y < CV_GRID_SIZE; y++) {
    for (let x = 0; x < CV_GRID_SIZE; x++) {
      const dx = (x - 31.5) / 18.0;
      const dy = (y - 31.5) / 18.0;
      const dist = Math.sqrt(dx * dx + dy * dy);
      let r, g, b;
      if (dist < 1.0) {
        r = Math.trunc(Math.min(255, Math.max(0, 210 - dist * 50 + ((x * 7 + y * 3) % 21))));
        g = Math.trunc(Math.min(255, Math.max(0, 150 - dist * 45 + ((x * 5 + y * 11) % 19))));
        b = Math.trunc(Math.min(255, Math.max(0, 95 - dist * 30 + ((x * 3 + y * 7) % 15))));
      } else {
        const bar = x % 8 === 0 ? 40 : 0;
        r = Math.trunc(Math.min(255, 55 + bar + (y % 17)));
        g = Math.trunc(Math.min(255, 58 + bar + (x % 13)));
        b = Math.trunc(Math.min(255, 62 + bar + ((x + y) % 11)));
      }
      rgb[p++] = r;
      rgb[p++] = g;
      rgb[p++] = b;
    }
  }
  return rgb;
}

test("3-model compact JSON bundle stays under 450 KB Budget Deployment ceiling", () => {
  const metrics = loadJson("metrics_summary.json");
  assert.ok(metrics.bundle_sizes_bytes.total_models_kb < 450,
    `Expected total bundle < 450 KB, got ${metrics.bundle_sizes_bytes.total_models_kb} KB`);
  assert.equal(metrics.unit_economics_per_1k_mau.monthly_hosting_cost_usd, 0);
  assert.equal(metrics.unit_economics_per_1k_mau.monthly_inference_cost_usd, 0);
});

test("CV 24-feature pixel extractor matches Python bit-for-bit (<1e-5)", () => {
  const parity = loadJson("parity_vectors.json");
  const expected = parity.cv_pixel_fixture.expected_features;
  const rgb = buildDeterministicRgbGrid();
  const actual = extractCvFeaturesFromRgbGrid(
    rgb,
    parity.cv_pixel_fixture.orig_width,
    parity.cv_pixel_fixture.orig_height,
    parity.cv_pixel_fixture.grid_size
  );

  for (const name of CV_FEATURE_NAMES) {
    const diff = Math.abs(actual[name] - expected[name]);
    assert.ok(diff < 1e-5, `CV feature ${name} mismatch: js=${actual[name]} py=${expected[name]} diff=${diff}`);
  }
});

test("Model 1 (Pawpularity CV) JS tree inference matches Python golden vectors (<1e-5)", () => {
  const m1 = loadJson("pawpularity_cv_model.json");
  const parity = loadJson("parity_vectors.json");

  for (const [idx, vec] of parity.model_1_vectors.entries()) {
    const pred = predictOne(m1, vec.features, true);
    const diff = Math.abs(pred.score - vec.expected_score);
    assert.ok(diff < 1e-5, `Model 1 vector #${idx} score diff=${diff}`);
    // Attribution additivity check: baseValue + sum(contribs) == raw
    const contribSum = Object.values(pred.contributions).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(pred.baseValue + contribSum - pred.raw) < 1e-4, "Model 1 attributions must sum to raw output");
  }
});

test("Model 2 (Adoption Risk) features + Platt inference match Python golden vectors (<1e-5)", () => {
  const m2 = loadJson("adoption_risk_model.json");
  const parity = loadJson("parity_vectors.json");

  const fix = parity.adoption_profile_fixture;
  const feats = extractAdoptionFeatures(fix.profile);
  for (const [k, expVal] of Object.entries(fix.expected_features)) {
    const diff = Math.abs(feats[k] - expVal);
    assert.ok(diff < 1e-5, `Adoption feature ${k} mismatch: js=${feats[k]} py=${expVal}`);
  }
  const predFix = predictOne(m2, adoptionFeatureVector(feats), true);
  assert.ok(Math.abs(predFix.score - fix.expected_score) < 1e-5, "Adoption fixture score mismatch");

  for (const [idx, vec] of parity.model_2_vectors.entries()) {
    const pred = predictOne(m2, vec.features, true);
    assert.ok(Math.abs(pred.score - vec.expected_score) < 1e-5, `Model 2 vector #${idx} mismatch`);
  }
});

test("Model 3 (Anti-Bot) features + Platt inference match Python golden vectors (<1e-5)", () => {
  const m3 = loadJson("antibot_model.json");
  const parity = loadJson("parity_vectors.json");

  const fix = parity.bot_session_fixture;
  const feats = extractBotFeatures(fix.session);
  for (const [k, expVal] of Object.entries(fix.expected_features)) {
    const diff = Math.abs(feats[k] - expVal);
    assert.ok(diff < 1e-5, `Bot feature ${k} mismatch: js=${feats[k]} py=${expVal}`);
  }
  const predFix = predictOne(m3, botFeatureVector(feats), true);
  assert.ok(Math.abs(predFix.score - fix.expected_score) < 1e-5, "Bot fixture score mismatch");
  assert.ok(predFix.score > 0.5, `Expected obvious headless bot fixture to score > 0.5, got ${predFix.score}`);

  for (const [idx, vec] of parity.model_3_vectors.entries()) {
    const pred = predictOne(m3, vec.features, true);
    assert.ok(Math.abs(pred.score - vec.expected_score) < 1e-5, `Model 3 vector #${idx} mismatch`);
  }
});

test("Shelter counterfactual simulator and marginal-need ranker operate cleanly", () => {
  const m2 = loadJson("adoption_risk_model.json");
  const queue = rankShelterQueueByNeed(m2);
  assert.equal(queue.length, 4);
  assert.ok(queue[0].priorityScore >= queue[queue.length - 1].priorityScore);

  const sim = simulateCounterfactualInterventions(m2, queue[0].profile);
  assert.ok(sim.baseRisk > 0 && sim.baseRisk < 1);
  assert.ok(Array.isArray(sim.interventions) && sim.interventions.length >= 1);
});
