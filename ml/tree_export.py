"""
Compact LightGBM JSON Tree Exporter & Pure-Python Reference Evaluator.

Exports trained LightGBM GBDT models into an ultra-compact flat-array JSON format
(<150 KB per model) that executes identically in Python and browser JavaScript
with zero runtime dependencies and exact tree-path feature attributions.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple


def _flatten_lgbm_tree(tree_structure: Dict[str, Any]) -> Dict[str, List[Any]]:
    """Flatten a LightGBM recursive tree dict into compact parallel arrays."""
    feat: List[int] = []
    thresh: List[float] = []
    left: List[int] = []
    right: List[int] = []
    default_left: List[int] = []
    val: List[float] = []

    def visit(node: Dict[str, Any]) -> int:
        idx = len(feat)
        if "leaf_value" in node:
            feat.append(-1)
            thresh.append(0.0)
            left.append(-1)
            right.append(-1)
            default_left.append(1)
            val.append(round(float(node["leaf_value"]), 6))
            return idx

        # Placeholder slot
        feat.append(int(node["split_feature"]))
        thresh.append(round(float(node["threshold"]), 6))
        left.append(-1)
        right.append(-1)
        default_left.append(1 if node.get("default_left", True) else 0)
        # Store internal node expected value (approx via child weighted avg after recursion)
        val.append(0.0)

        l_idx = visit(node["left_child"])
        r_idx = visit(node["right_child"])
        left[idx] = l_idx
        right[idx] = r_idx

        # Compute weighted internal value for exact path-based feature attribution
        l_cnt = float(node.get("left_child", {}).get("leaf_count", node.get("left_child", {}).get("internal_count", 1.0)))
        r_cnt = float(node.get("right_child", {}).get("leaf_count", node.get("right_child", {}).get("internal_count", 1.0)))
        denom = max(l_cnt + r_cnt, 1.0)
        val[idx] = round((val[l_idx] * l_cnt + val[r_idx] * r_cnt) / denom, 6)
        return idx

    visit(tree_structure)
    return {
        "f": feat,
        "t": thresh,
        "l": left,
        "r": right,
        "d": default_left,
        "v": val,
    }


def export_lgbm_booster(
    booster: Any,
    feature_names: List[str],
    task: str,
    model_name: str,
    metadata: Optional[Dict[str, Any]] = None,
    platt_params: Optional[Tuple[float, float]] = None,
    clip_range: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """
    Export a trained LightGBM Booster (or LGBMRegressor/LGBMClassifier) to compact JSON dict.

    task: 'regression' | 'binary'
    platt_params: optional (coef, intercept) applied to raw log-odds: sigmoid(coef * raw + intercept)
    """
    if hasattr(booster, "booster_"):
        booster = booster.booster_

    dump = booster.dump_model()
    trees = [_flatten_lgbm_tree(t["tree_structure"]) for t in dump["tree_info"]]

    payload: Dict[str, Any] = {
        "schema_version": "furboost-gbdt-v1",
        "model_name": model_name,
        "task": task,
        "features": list(feature_names),
        "n_trees": len(trees),
        "trees": trees,
        "metadata": metadata or {},
    }
    if platt_params is not None:
        payload["platt"] = {
            "a": round(float(platt_params[0]), 6),
            "b": round(float(platt_params[1]), 6),
        }
    if clip_range is not None:
        payload["clip"] = [float(clip_range[0]), float(clip_range[1])]
    return payload


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def predict_one(
    model: Dict[str, Any],
    feature_vector: List[float],
    return_contributions: bool = False,
) -> Dict[str, Any]:
    """
    Exact reference inference matching docs/js/tree_engine.js bit-for-bit.
    Also computes Saabas / tree-path feature attributions for explainability.
    """
    n_feat = len(model["features"])
    if len(feature_vector) != n_feat:
        raise ValueError(f"Expected {n_feat} features, got {len(feature_vector)}")

    raw_sum = 0.0
    base_value = 0.0
    contribs = [0.0] * n_feat

    for tree in model["trees"]:
        f_arr = tree["f"]
        t_arr = tree["t"]
        l_arr = tree["l"]
        r_arr = tree["r"]
        d_arr = tree["d"]
        v_arr = tree["v"]

        node = 0
        base_value += v_arr[0]
        while f_arr[node] != -1:
            fi = f_arr[node]
            x = feature_vector[fi]
            parent_v = v_arr[node]
            if x is None or (isinstance(x, float) and math.isnan(x)):
                nxt = l_arr[node] if d_arr[node] == 1 else r_arr[node]
            elif x <= t_arr[node]:
                nxt = l_arr[node]
            else:
                nxt = r_arr[node]
            if return_contributions:
                contribs[fi] += v_arr[nxt] - parent_v
            node = nxt
        raw_sum += v_arr[node]

    task = model["task"]
    if task == "binary":
        if "platt" in model and model["platt"] is not None:
            calibrated_logit = model["platt"]["a"] * raw_sum + model["platt"]["b"]
            score = sigmoid(calibrated_logit)
        else:
            score = sigmoid(raw_sum)
    else:
        score = raw_sum
        if "clip" in model and model["clip"] is not None:
            lo, hi = model["clip"]
            score = max(lo, min(hi, score))

    out: Dict[str, Any] = {
        "raw": raw_sum,
        "score": score,
        "base_value": base_value,
    }
    if return_contributions:
        out["contributions"] = {
            name: contribs[i] for i, name in enumerate(model["features"])
        }
    return out


def save_compact_json(payload: Dict[str, Any], path: str) -> int:
    """Save JSON with minimal separators and return byte size."""
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    with open(path, "w", encoding="utf-8") as f:
        f.write(raw)
    return len(raw.encode("utf-8"))
