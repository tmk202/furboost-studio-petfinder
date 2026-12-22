/**
 * FurBoost Studio — Zero-Dependency Browser GBDT Inference & Attribution Engine.
 *
 * Mirrors ml/tree_export.py bit-for-bit (<1e-6 parity verified by tests/test_parity.mjs).
 * Executes compact exported LightGBM JSON trees + Platt calibration + exact tree-path
 * (Saabas) feature attributions in <1ms on any browser or Node.js runtime.
 */

export function sigmoid(x) {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1.0 / (1.0 + z);
  }
  const z = Math.exp(x);
  return z / (1.0 + z);
}

/**
 * Predict a single feature vector with a compact furboost-gbdt-v1 JSON model.
 * @param {object} model Exported JSON model object
 * @param {number[]} featureVector Ordered numeric array matching model.features
 * @param {boolean} returnContributions Whether to return per-feature path attributions
 */
export function predictOne(model, featureVector, returnContributions = false) {
  const nFeat = model.features.length;
  if (featureVector.length !== nFeat) {
    throw new Error(`Expected ${nFeat} features for ${model.model_name}, got ${featureVector.length}`);
  }

  let rawSum = 0.0;
  let baseValue = 0.0;
  const contribs = returnContributions ? new Float64Array(nFeat) : null;

  const trees = model.trees;
  for (let t = 0; t < trees.length; t++) {
    const tree = trees[t];
    const fArr = tree.f;
    const tArr = tree.t;
    const lArr = tree.l;
    const rArr = tree.r;
    const dArr = tree.d;
    const vArr = tree.v;

    let node = 0;
    baseValue += vArr[0];
    while (fArr[node] !== -1) {
      const fi = fArr[node];
      const x = featureVector[fi];
      const parentV = vArr[node];
      let nxt;
      if (x === null || x === undefined || Number.isNaN(x)) {
        nxt = dArr[node] === 1 ? lArr[node] : rArr[node];
      } else if (x <= tArr[node]) {
        nxt = lArr[node];
      } else {
        nxt = rArr[node];
      }
      if (contribs !== null) {
        contribs[fi] += vArr[nxt] - parentV;
      }
      node = nxt;
    }
    rawSum += vArr[node];
  }

  let score;
  if (model.task === "binary") {
    if (model.platt) {
      score = sigmoid(model.platt.a * rawSum + model.platt.b);
    } else {
      score = sigmoid(rawSum);
    }
  } else {
    score = rawSum;
    if (model.clip) {
      const [lo, hi] = model.clip;
      score = Math.max(lo, Math.min(hi, score));
    }
  }

  const out = { raw: rawSum, score, baseValue };
  if (contribs !== null) {
    const map = {};
    for (let i = 0; i < nFeat; i++) {
      map[model.features[i]] = contribs[i];
    }
    out.contributions = map;
  }
  return out;
}

/**
 * Return top-K positive and negative feature attributions for human-readable explainability.
 */
export function topDrivers(contributions, topK = 4) {
  const entries = Object.entries(contributions).map(([feature, delta]) => ({
    feature,
    delta,
    abs: Math.abs(delta),
  }));
  entries.sort((a, b) => b.abs - a.abs);
  return entries.slice(0, topK);
}
