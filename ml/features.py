"""
Canonical Feature Engineering for FurBoost Studio (Python <-> Browser JS 1:1 Parity).

Contains three deterministic feature pipelines:
1. Model 1 (Pawpularity CV): 24 pixel-level features computed from a 64x64 RGB grid
   (identical integer/float math in Python PIL and browser HTML5 Canvas).
2. Model 2 (Adoption Risk): 22 leakage-free tabular & text features matching the
   PetFinder.my Adoption Prediction schema.
3. Model 3 (Anti-Bot Sponsor Filter): 14 session-telemetry features separating organic
   Malaysian pet owners from automated click-farms / headless bot bursts.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Sequence, Tuple

# ==============================================================================
# MODEL 1: 24-FEATURE CLIENT-SIDE CV EXTRACTOR (64x64 RGB GRID)
# ==============================================================================

CV_GRID_SIZE = 64

CV_FEATURE_NAMES: List[str] = [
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
]


def _percentile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    idx = q * (n - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, n - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def extract_cv_features_from_rgb_grid(
    rgb_flat: Sequence[int],
    orig_width: int,
    orig_height: int,
    grid_size: int = CV_GRID_SIZE,
) -> Dict[str, float]:
    """
    Compute 24 deterministic CV features from a flattened RGB byte buffer
    of length `grid_size * grid_size * 3` (row-major, values 0..255).

    This exact algorithm is mirrored line-for-line in docs/js/cv_features.js.
    """
    n_pix = grid_size * grid_size
    if len(rgb_flat) != n_pix * 3:
        raise ValueError(f"Expected {n_pix * 3} RGB bytes, got {len(rgb_flat)}")

    luma = [0.0] * n_pix
    sat = [0.0] * n_pix
    warm = [0.0] * n_pix

    shadow_cnt = 0
    highlight_cnt = 0
    # 64-bin quantized color histogram (4 levels per channel = 4*4*4 = 64 bins)
    hist = [0] * 64

    c_lo = grid_size // 4        # 16
    c_hi = grid_size - c_lo      # 48

    luma_sum = 0.0
    sat_sum = 0.0
    warm_sum = 0.0

    c_luma_sum = 0.0
    c_sat_sum = 0.0
    c_cnt = 0
    b_luma_sum = 0.0
    b_sat_sum = 0.0
    b_cnt = 0

    for y in range(grid_size):
        in_y = c_lo <= y < c_hi
        row_off = y * grid_size
        for x in range(grid_size):
            i = row_off + x
            p = i * 3
            r = rgb_flat[p] / 255.0
            g = rgb_flat[p + 1] / 255.0
            b = rgb_flat[p + 2] / 255.0

            y_val = 0.299 * r + 0.587 * g + 0.114 * b
            mx = max(r, g, b)
            mn = min(r, g, b)
            s_val = 0.0 if mx <= 1e-6 else (mx - mn) / mx
            w_val = (r - b)

            luma[i] = y_val
            sat[i] = s_val
            warm[i] = w_val

            luma_sum += y_val
            sat_sum += s_val
            warm_sum += w_val

            if y_val < 0.08:
                shadow_cnt += 1
            elif y_val > 0.94:
                highlight_cnt += 1

            rb = min(3, int(r * 4.0))
            gb = min(3, int(g * 4.0))
            bb = min(3, int(b * 4.0))
            hist[(rb << 4) | (gb << 2) | bb] += 1

            if in_y and (c_lo <= x < c_hi):
                c_luma_sum += y_val
                c_sat_sum += s_val
                c_cnt += 1
            else:
                b_luma_sum += y_val
                b_sat_sum += s_val
                b_cnt += 1

    luma_mean = luma_sum / n_pix
    sat_mean = sat_sum / n_pix
    warmth_index = warm_sum / n_pix

    luma_var = 0.0
    sat_var = 0.0
    for i in range(n_pix):
        dl = luma[i] - luma_mean
        ds = sat[i] - sat_mean
        luma_var += dl * dl
        sat_var += ds * ds
    luma_std = math.sqrt(luma_var / n_pix)
    sat_std = math.sqrt(sat_var / n_pix)

    sorted_luma = sorted(luma)
    luma_p05 = _percentile_sorted(sorted_luma, 0.05)
    luma_p95 = _percentile_sorted(sorted_luma, 0.95)
    dynamic_range = luma_p95 - luma_p05

    center_luma = c_luma_sum / max(c_cnt, 1)
    border_luma = b_luma_sum / max(b_cnt, 1)
    center_sat = c_sat_sum / max(c_cnt, 1)
    border_sat = b_sat_sum / max(b_cnt, 1)

    # Laplacian & directional gradients on interior pixels (1 .. grid_size-2)
    c_lap_sum = 0.0
    c_lap_cnt = 0
    b_lap_sum = 0.0
    b_lap_cnt = 0
    strong_edge_cnt = 0
    interior_cnt = (grid_size - 2) * (grid_size - 2)
    gx_sum = 0.0
    gy_sum = 0.0
    thirds_sum = 0.0
    thirds_cnt = 0

    t1 = grid_size / 3.0
    t2 = 2.0 * grid_size / 3.0

    for y in range(1, grid_size - 1):
        in_y = c_lo <= y < c_hi
        near_ty = (abs(y - t1) <= 4.0) or (abs(y - t2) <= 4.0)
        row_off = y * grid_size
        for x in range(1, grid_size - 1):
            i = row_off + x
            c_v = luma[i]
            up = luma[i - grid_size]
            dn = luma[i + grid_size]
            lf = luma[i - 1]
            rt = luma[i + 1]

            lap = abs(4.0 * c_v - up - dn - lf - rt)
            gx = abs(rt - lf)
            gy = abs(dn - up)
            grad = gx + gy

            gx_sum += gx
            gy_sum += gy
            if grad > 0.18:
                strong_edge_cnt += 1

            if in_y and (c_lo <= x < c_hi):
                c_lap_sum += lap
                c_lap_cnt += 1
            else:
                b_lap_sum += lap
                b_lap_cnt += 1

            near_tx = (abs(x - t1) <= 4.0) or (abs(x - t2) <= 4.0)
            if near_ty and near_tx:
                thirds_sum += grad
                thirds_cnt += 1

    center_sharpness = c_lap_sum / max(c_lap_cnt, 1)
    border_sharpness = b_lap_sum / max(b_lap_cnt, 1)
    sharpness_focus_ratio = center_sharpness / (border_sharpness + 0.015)
    edge_density = strong_edge_cnt / max(interior_cnt, 1)

    # Cage-bar / fence proxy: axis-aligned repetitive border gradient imbalance + high border edge energy
    grad_total = gx_sum + gy_sum + 1e-6
    axis_anisotropy = abs(gx_sum - gy_sum) / grad_total
    cage_bar_score = border_sharpness * (0.5 + axis_anisotropy)

    thirds_energy = thirds_sum / max(thirds_cnt, 1)

    # Normalized Shannon color entropy (0..1) over 64 RGB bins
    entropy = 0.0
    max_ent = math.log(64.0)
    for cnt in hist:
        if cnt > 0:
            p_bin = cnt / n_pix
            entropy -= p_bin * math.log(p_bin)
    color_entropy = entropy / max_ent

    ar = float(orig_width) / max(float(orig_height), 1.0)
    aspect_ratio_clamped = max(0.4, min(2.5, ar))

    return {
        "luma_mean": round(luma_mean, 6),
        "luma_std": round(luma_std, 6),
        "luma_p05": round(luma_p05, 6),
        "luma_p95": round(luma_p95, 6),
        "dynamic_range": round(dynamic_range, 6),
        "shadow_clip_ratio": round(shadow_cnt / n_pix, 6),
        "highlight_clip_ratio": round(highlight_cnt / n_pix, 6),
        "sat_mean": round(sat_mean, 6),
        "sat_std": round(sat_std, 6),
        "center_luma": round(center_luma, 6),
        "border_luma": round(border_luma, 6),
        "center_border_luma_diff": round(center_luma - border_luma, 6),
        "center_sat": round(center_sat, 6),
        "border_sat": round(border_sat, 6),
        "center_border_sat_diff": round(center_sat - border_sat, 6),
        "center_sharpness": round(center_sharpness, 6),
        "border_sharpness": round(border_sharpness, 6),
        "sharpness_focus_ratio": round(sharpness_focus_ratio, 6),
        "edge_density": round(edge_density, 6),
        "cage_bar_score": round(cage_bar_score, 6),
        "warmth_index": round(warmth_index, 6),
        "thirds_energy": round(thirds_energy, 6),
        "color_entropy": round(color_entropy, 6),
        "aspect_ratio_clamped": round(aspect_ratio_clamped, 6),
    }


def extract_cv_features_from_pil(image: Any) -> Dict[str, float]:
    """Extract the 24 CV features from a PIL Image."""
    from PIL import Image

    rgb_img = image.convert("RGB")
    orig_w, orig_h = rgb_img.size
    small = rgb_img.resize((CV_GRID_SIZE, CV_GRID_SIZE), Image.Resampling.BILINEAR)
    raw_bytes = list(small.tobytes())
    return extract_cv_features_from_rgb_grid(raw_bytes, orig_w, orig_h, CV_GRID_SIZE)


def cv_feature_vector(feat_dict: Dict[str, float]) -> List[float]:
    return [float(feat_dict[name]) for name in CV_FEATURE_NAMES]


# ==============================================================================
# MODEL 2: ADOPTION RISK & COUNTERFACTUAL UPLIFT FEATURES (PETFINDER SCHEMA)
# ==============================================================================

ADOPTION_FEATURE_NAMES: List[str] = [
    "is_dog",
    "age_months",
    "age_log1p",
    "is_puppy_kitten",
    "is_senior",
    "is_mixed_breed",
    "gender_male",
    "gender_mixed",
    "is_dark_coat",
    "maturity_size",
    "fur_length",
    "vaccinated_yes",
    "vaccinated_unsure",
    "dewormed_yes",
    "sterilized_yes",
    "health_not_healthy",
    "quantity_log1p",
    "fee_is_free",
    "fee_log1p",
    "is_klang_valley",
    "photo_amt_capped",
    "has_video",
    "desc_len_log1p",
    "desc_word_count_log1p",
    "desc_has_medical_mention",
    "desc_has_friendly_words",
]

# Official PetFinder.my State IDs for Kuala Lumpur (41401) & Selangor (41326)
KLANG_VALLEY_STATE_IDS = {41401, 41326}
# Official PetFinder.my Breed IDs for Mixed Breed (307 = Dog Mixed, 266 = Domestic Short Hair)
MIXED_BREED_IDS = {307, 266, 265, 264, 0}

_MEDICAL_RE = re.compile(
    r"\b(spay|neuter|steriliz|vaccin|deworm|vet|clinic|healthy|microchip|medicat|injur|mange|tick)\w*",
    re.IGNORECASE,
)
_FRIENDLY_RE = re.compile(
    r"\b(friendly|playful|gentle|sweet|loving|cuddle|calm|obedient|toilet|litter|trained|sociable|good with)\b",
    re.IGNORECASE,
)


def extract_adoption_features(profile: Dict[str, Any]) -> Dict[str, float]:
    """
    Deterministic feature extraction from a PetFinder.my listing dictionary.
    Mirrored line-for-line in docs/js/app.js for exact Python <-> JS parity.
    """
    pet_type = int(profile.get("Type", 1))  # 1 = Dog, 2 = Cat
    age = max(0.0, min(240.0, float(profile.get("Age", 6))))
    breed1 = int(profile.get("Breed1", 307))
    breed2 = int(profile.get("Breed2", 0))
    gender = int(profile.get("Gender", 1))  # 1=Male, 2=Female, 3=Mixed
    color1 = int(profile.get("Color1", 1))  # 1=Black, 2=Brown
    color2 = int(profile.get("Color2", 0))
    maturity = int(profile.get("MaturitySize", 2))
    fur = int(profile.get("FurLength", 1))
    vacc = int(profile.get("Vaccinated", 3))  # 1=Yes, 2=No, 3=Not Sure
    deworm = int(profile.get("Dewormed", 3))
    steril = int(profile.get("Sterilized", 3))
    health = int(profile.get("Health", 1))  # 1=Healthy, 2=Minor, 3=Serious
    qty = max(1, int(profile.get("Quantity", 1)))
    fee = max(0.0, float(profile.get("Fee", 0)))
    state = int(profile.get("State", 41326))
    photo_amt = max(0.0, min(15.0, float(profile.get("PhotoAmt", 1))))
    video_amt = max(0, int(profile.get("VideoAmt", 0)))
    desc = str(profile.get("Description", "") or "").strip()

    is_mixed = 1.0 if (breed1 in MIXED_BREED_IDS or (breed2 != 0 and breed2 != breed1)) else 0.0
    is_dark = 1.0 if (color1 == 1 and color2 in (0, 1, 2)) else 0.0
    words = [w for w in desc.split() if w]

    return {
        "is_dog": 1.0 if pet_type == 1 else 0.0,
        "age_months": round(age, 6),
        "age_log1p": round(math.log1p(age), 6),
        "is_puppy_kitten": 1.0 if age <= 4.0 else 0.0,
        "is_senior": 1.0 if age >= 36.0 else 0.0,
        "is_mixed_breed": is_mixed,
        "gender_male": 1.0 if gender == 1 else 0.0,
        "gender_mixed": 1.0 if gender == 3 else 0.0,
        "is_dark_coat": is_dark,
        "maturity_size": float(maturity),
        "fur_length": float(fur),
        "vaccinated_yes": 1.0 if vacc == 1 else 0.0,
        "vaccinated_unsure": 1.0 if vacc == 3 else 0.0,
        "dewormed_yes": 1.0 if deworm == 1 else 0.0,
        "sterilized_yes": 1.0 if steril == 1 else 0.0,
        "health_not_healthy": 1.0 if health >= 2 else 0.0,
        "quantity_log1p": round(math.log1p(qty), 6),
        "fee_is_free": 1.0 if fee <= 0.0 else 0.0,
        "fee_log1p": round(math.log1p(fee), 6),
        "is_klang_valley": 1.0 if state in KLANG_VALLEY_STATE_IDS else 0.0,
        "photo_amt_capped": photo_amt,
        "has_video": 1.0 if video_amt > 0 else 0.0,
        "desc_len_log1p": round(math.log1p(len(desc)), 6),
        "desc_word_count_log1p": round(math.log1p(len(words)), 6),
        "desc_has_medical_mention": 1.0 if _MEDICAL_RE.search(desc) else 0.0,
        "desc_has_friendly_words": 1.0 if _FRIENDLY_RE.search(desc) else 0.0,
    }


def adoption_feature_vector(feat_dict: Dict[str, float]) -> List[float]:
    return [float(feat_dict[name]) for name in ADOPTION_FEATURE_NAMES]


# ==============================================================================
# MODEL 3: ANTI-BOT SPONSOR-MATCH FRAUD FILTER FEATURES
# ==============================================================================

BOT_FEATURE_NAMES: List[str] = [
    "dwell_seconds_log1p",
    "actions_per_min",
    "pointer_entropy",
    "scroll_depth_ratio",
    "inter_click_cv",
    "ip_sessions_1h_log1p",
    "device_accounts_24h",
    "has_webdriver_flag",
    "has_canvas_upload",
    "timezone_is_my_sg",
    "repeat_share_burst_5m",
    "referrer_direct_empty",
    "screen_aspect_anomalous",
    "session_hour_utc_sin",
]


def extract_bot_features(session: Dict[str, Any]) -> Dict[str, float]:
    """Deterministic session telemetry features for Model 3 (Sponsor-Match Anti-Bot)."""
    dwell = max(0.0, float(session.get("dwell_seconds", 45.0)))
    apm = max(0.0, min(120.0, float(session.get("actions_per_min", 6.0))))
    p_ent = max(0.0, min(4.0, float(session.get("pointer_entropy", 2.1))))
    scroll = max(0.0, min(1.0, float(session.get("scroll_depth_ratio", 0.65))))
    ic_cv = max(0.0, min(3.0, float(session.get("inter_click_cv", 0.55))))
    ip_1h = max(0.0, float(session.get("ip_sessions_1h", 1.0)))
    dev_24h = max(1.0, min(50.0, float(session.get("device_accounts_24h", 1.0))))
    webdriver = 1.0 if session.get("has_webdriver_flag", False) else 0.0
    uploaded = 1.0 if session.get("has_canvas_upload", True) else 0.0
    tz_mysg = 1.0 if session.get("timezone_is_my_sg", True) else 0.0
    burst_5m = max(0.0, min(50.0, float(session.get("repeat_share_burst_5m", 0.0))))
    ref_empty = 1.0 if session.get("referrer_direct_empty", False) else 0.0
    scr_anom = 1.0 if session.get("screen_aspect_anomalous", False) else 0.0
    hour_utc = float(session.get("session_hour_utc", 12.0)) % 24.0

    return {
        "dwell_seconds_log1p": round(math.log1p(dwell), 6),
        "actions_per_min": round(apm, 6),
        "pointer_entropy": round(p_ent, 6),
        "scroll_depth_ratio": round(scroll, 6),
        "inter_click_cv": round(ic_cv, 6),
        "ip_sessions_1h_log1p": round(math.log1p(ip_1h), 6),
        "device_accounts_24h": round(dev_24h, 6),
        "has_webdriver_flag": webdriver,
        "has_canvas_upload": uploaded,
        "timezone_is_my_sg": tz_mysg,
        "repeat_share_burst_5m": round(burst_5m, 6),
        "referrer_direct_empty": ref_empty,
        "screen_aspect_anomalous": scr_anom,
        "session_hour_utc_sin": round(math.sin(2.0 * math.pi * hour_utc / 24.0), 6),
    }


def bot_feature_vector(feat_dict: Dict[str, float]) -> List[float]:
    return [float(feat_dict[name]) for name in BOT_FEATURE_NAMES]
