/**
 * FurBoost Studio — Adoption Risk & Anti-Bot Feature Extractors + Counterfactual Uplift.
 *
 * Mirrors ml/features.py 1:1 (<1e-6 parity verified by tests/test_parity.mjs).
 */

import { predictOne } from "./tree_engine.js";

export const ADOPTION_FEATURE_NAMES = [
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
];

export const BOT_FEATURE_NAMES = [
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
];

const KLANG_VALLEY_STATE_IDS = new Set([41401, 41326]);
const MIXED_BREED_IDS = new Set([307, 266, 265, 264, 0]);

const MEDICAL_RE = /\b(spay|neuter|steriliz|vaccin|deworm|vet|clinic|healthy|microchip|medicat|injur|mange|tick)\w*/i;
const FRIENDLY_RE = /\b(friendly|playful|gentle|sweet|loving|cuddle|calm|obedient|toilet|litter|trained|sociable|good with)\b/i;

function round6(x) {
  return Math.round(x * 1e6) / 1e6;
}

export function extractAdoptionFeatures(profile) {
  const petType = Number(profile.Type ?? 1);
  const age = Math.max(0.0, Math.min(240.0, Number(profile.Age ?? 6)));
  const breed1 = Number(profile.Breed1 ?? 307);
  const breed2 = Number(profile.Breed2 ?? 0);
  const gender = Number(profile.Gender ?? 1);
  const color1 = Number(profile.Color1 ?? 1);
  const color2 = Number(profile.Color2 ?? 0);
  const maturity = Number(profile.MaturitySize ?? 2);
  const fur = Number(profile.FurLength ?? 1);
  const vacc = Number(profile.Vaccinated ?? 3);
  const deworm = Number(profile.Dewormed ?? 3);
  const steril = Number(profile.Sterilized ?? 3);
  const health = Number(profile.Health ?? 1);
  const qty = Math.max(1, Number(profile.Quantity ?? 1));
  const fee = Math.max(0.0, Number(profile.Fee ?? 0));
  const state = Number(profile.State ?? 41326);
  const photoAmt = Math.max(0.0, Math.min(15.0, Number(profile.PhotoAmt ?? 1)));
  const videoAmt = Math.max(0, Number(profile.VideoAmt ?? 0));
  const desc = String(profile.Description ?? "").trim();

  const isMixed = MIXED_BREED_IDS.has(breed1) || (breed2 !== 0 && breed2 !== breed1) ? 1.0 : 0.0;
  const isDark = color1 === 1 && (color2 === 0 || color2 === 1 || color2 === 2) ? 1.0 : 0.0;
  const words = desc ? desc.split(/\s+/).filter(Boolean) : [];

  return {
    is_dog: petType === 1 ? 1.0 : 0.0,
    age_months: round6(age),
    age_log1p: round6(Math.log1p(age)),
    is_puppy_kitten: age <= 4.0 ? 1.0 : 0.0,
    is_senior: age >= 36.0 ? 1.0 : 0.0,
    is_mixed_breed: isMixed,
    gender_male: gender === 1 ? 1.0 : 0.0,
    gender_mixed: gender === 3 ? 1.0 : 0.0,
    is_dark_coat: isDark,
    maturity_size: maturity,
    fur_length: fur,
    vaccinated_yes: vacc === 1 ? 1.0 : 0.0,
    vaccinated_unsure: vacc === 3 ? 1.0 : 0.0,
    dewormed_yes: deworm === 1 ? 1.0 : 0.0,
    sterilized_yes: steril === 1 ? 1.0 : 0.0,
    health_not_healthy: health >= 2 ? 1.0 : 0.0,
    quantity_log1p: round6(Math.log1p(qty)),
    fee_is_free: fee <= 0.0 ? 1.0 : 0.0,
    fee_log1p: round6(Math.log1p(fee)),
    is_klang_valley: KLANG_VALLEY_STATE_IDS.has(state) ? 1.0 : 0.0,
    photo_amt_capped: photoAmt,
    has_video: videoAmt > 0 ? 1.0 : 0.0,
    desc_len_log1p: round6(Math.log1p(desc.length)),
    desc_word_count_log1p: round6(Math.log1p(words.length)),
    desc_has_medical_mention: MEDICAL_RE.test(desc) ? 1.0 : 0.0,
    desc_has_friendly_words: FRIENDLY_RE.test(desc) ? 1.0 : 0.0,
  };
}

export function adoptionFeatureVector(featDict) {
  return ADOPTION_FEATURE_NAMES.map((name) => Number(featDict[name]));
}

export function extractBotFeatures(session) {
  const dwell = Math.max(0.0, Number(session.dwell_seconds ?? 45.0));
  const apm = Math.max(0.0, Math.min(120.0, Number(session.actions_per_min ?? 6.0)));
  const pEnt = Math.max(0.0, Math.min(4.0, Number(session.pointer_entropy ?? 2.1)));
  const scroll = Math.max(0.0, Math.min(1.0, Number(session.scroll_depth_ratio ?? 0.65)));
  const icCv = Math.max(0.0, Math.min(3.0, Number(session.inter_click_cv ?? 0.55)));
  const ip1h = Math.max(0.0, Number(session.ip_sessions_1h ?? 1.0));
  const dev24h = Math.max(1.0, Math.min(50.0, Number(session.device_accounts_24h ?? 1.0)));
  const webdriver = session.has_webdriver_flag ? 1.0 : 0.0;
  const uploaded = session.has_canvas_upload ? 1.0 : 0.0;
  const tzMySg = session.timezone_is_my_sg ? 1.0 : 0.0;
  const burst5m = Math.max(0.0, Math.min(50.0, Number(session.repeat_share_burst_5m ?? 0.0)));
  const refEmpty = session.referrer_direct_empty ? 1.0 : 0.0;
  const scrAnom = session.screen_aspect_anomalous ? 1.0 : 0.0;
  const rawHour = Number(session.session_hour_utc ?? 12.0);
  const hourUtc = ((rawHour % 24.0) + 24.0) % 24.0;

  return {
    dwell_seconds_log1p: round6(Math.log1p(dwell)),
    actions_per_min: round6(apm),
    pointer_entropy: round6(pEnt),
    scroll_depth_ratio: round6(scroll),
    inter_click_cv: round6(icCv),
    ip_sessions_1h_log1p: round6(Math.log1p(ip1h)),
    device_accounts_24h: round6(dev24h),
    has_webdriver_flag: webdriver,
    has_canvas_upload: uploaded,
    timezone_is_my_sg: tzMySg,
    repeat_share_burst_5m: round6(burst5m),
    referrer_direct_empty: refEmpty,
    screen_aspect_anomalous: scrAnom,
    session_hour_utc_sin: round6(Math.sin((2.0 * Math.PI * hourUtc) / 24.0)),
  };
}

export function botFeatureVector(featDict) {
  return BOT_FEATURE_NAMES.map((name) => Number(featDict[name]));
}

/**
 * Evaluate actionable shelter interventions on a profile while keeping immutable traits
 * (species, age, breed, coat color, state) strictly fixed.
 */
export function simulateCounterfactualInterventions(model, baseProfile) {
  const baseFeats = extractAdoptionFeatures(baseProfile);
  const basePred = predictOne(model, adoptionFeatureVector(baseFeats), true);

  const scenarios = [
    {
      id: "photos_5",
      label: "Upload 5 clear daylight photos (via Glow-Up)",
      costRM: 0,
      applicable: Number(baseProfile.PhotoAmt ?? 1) < 5,
      patch: { PhotoAmt: 5 },
    },
    {
      id: "sterilize",
      label: "Subsidize spay / neuter (Sterilized = Yes)",
      costRM: 80,
      applicable: Number(baseProfile.Sterilized ?? 3) !== 1,
      patch: { Sterilized: 1 },
    },
    {
      id: "vaccinate",
      label: "Complete core vaccination + deworming",
      costRM: 45,
      applicable: Number(baseProfile.Vaccinated ?? 3) !== 1 || Number(baseProfile.Dewormed ?? 3) !== 1,
      patch: { Vaccinated: 1, Dewormed: 1 },
    },
    {
      id: "bio_upgrade",
      label: "Add warm personality & medical transparency bio",
      costRM: 0,
      applicable: String(baseProfile.Description ?? "").length < 180 || !FRIENDLY_RE.test(String(baseProfile.Description ?? "")),
      patch: {
        Description:
          (String(baseProfile.Description ?? "").trim() +
            " Gentle, playful, and sociable companion. Vet checked, toilet trained, calm around family, and ready for a loving home.").trim(),
      },
    },
    {
      id: "fee_zero",
      label: "Waive / sponsor adoption fee (RM 0)",
      costRM: Number(baseProfile.Fee ?? 0),
      applicable: Number(baseProfile.Fee ?? 0) > 0,
      patch: { Fee: 0 },
    },
  ];

  const results = [];
  const combinedPatch = {};
  for (const sc of scenarios) {
    if (!sc.applicable) continue;
    const modProfile = { ...baseProfile, ...sc.patch };
    const modFeats = extractAdoptionFeatures(modProfile);
    const modPred = predictOne(model, adoptionFeatureVector(modFeats), false);
    const riskDrop = basePred.score - modPred.score;
    results.push({
      ...sc,
      newRisk: modPred.score,
      riskDrop,
      riskDropPct: Number((riskDrop * 100).toFixed(1)),
    });
    if (riskDrop > 0) {
      Object.assign(combinedPatch, sc.patch);
    }
  }

  results.sort((a, b) => b.riskDrop - a.riskDrop);
  const fullProfile = { ...baseProfile, ...combinedPatch };
  const fullPred = predictOne(model, adoptionFeatureVector(extractAdoptionFeatures(fullProfile)), false);

  return {
    baseRisk: basePred.score,
    baseContributions: basePred.contributions,
    interventions: results,
    combinedRisk: fullPred.score,
    combinedDropPct: Number(((basePred.score - fullPred.score) * 100).toFixed(1)),
  };
}

/**
 * Curated representative Malaysian shelter cohort (synthetic demo profiles grounded in
 * official PetFinder.my schema — zero scraped listings) used for "Buy-One-Boost-One"
 * marginal-need allocation.
 */
export const DEMO_SHELTER_QUEUE = [
  {
    id: "MY-SLG-409",
    name: "Kopi",
    shelter: "Klang Valley Rescue Collective (Demo)",
    stateName: "Selangor",
    photo: "assets/sample_shelter_dog.jpg",
    grantGoalRM: 90,
    grantPurpose: "Sterilization + 14-day kibble voucher",
    profile: {
      Type: 1, Age: 44, Breed1: 307, Breed2: 0, Gender: 1, Color1: 2, Color2: 1,
      MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2,
      Health: 1, Quantity: 1, Fee: 100, State: 41326, PhotoAmt: 1, VideoAmt: 0,
      Description: "Rescued brown kampung dog found near workshop. Quiet.",
    },
  },
  {
    id: "MY-JHR-217",
    name: "Milo Hitam",
    shelter: "Southern Paws Shelter (Demo)",
    stateName: "Johor",
    photo: "assets/sample_puppy_portrait.jpg",
    grantGoalRM: 65,
    grantPurpose: "Core vaccination + deworming + photo boost",
    profile: {
      Type: 1, Age: 38, Breed1: 307, Breed2: 0, Gender: 1, Color1: 1, Color2: 0,
      MaturitySize: 3, FurLength: 1, Vaccinated: 3, Dewormed: 2, Sterilized: 2,
      Health: 2, Quantity: 1, Fee: 50, State: 41336, PhotoAmt: 1, VideoAmt: 0,
      Description: "Black adult dog recovering from minor paw scrape. Needs foster or adopter.",
    },
  },
  {
    id: "MY-PNG-118",
    name: "Oyen",
    shelter: "Penang Street Cat Aid (Demo)",
    stateName: "Penang",
    photo: "assets/sample_kampung_cat.jpg",
    grantGoalRM: 50,
    grantPurpose: "Spay subsidy + vet checkup",
    profile: {
      Type: 2, Age: 26, Breed1: 266, Breed2: 0, Gender: 2, Color1: 4, Color2: 7,
      MaturitySize: 2, FurLength: 1, Vaccinated: 1, Dewormed: 1, Sterilized: 2,
      Health: 1, Quantity: 1, Fee: 0, State: 41327, PhotoAmt: 2, VideoAmt: 0,
      Description: "Friendly ginger kampung cat, calm and gentle around people.",
    },
  },
  {
    id: "MY-PRK-502",
    name: "Siti & 2 Kittens",
    shelter: "Ipoh Stray Care (Demo)",
    stateName: "Perak",
    photo: "assets/sample_kampung_cat.jpg",
    grantGoalRM: 110,
    grantPurpose: "Family medical pack + vaccination",
    profile: {
      Type: 2, Age: 18, Breed1: 266, Breed2: 0, Gender: 3, Color1: 1, Color2: 2,
      MaturitySize: 2, FurLength: 1, Vaccinated: 2, Dewormed: 2, Sterilized: 2,
      Health: 1, Quantity: 3, Fee: 0, State: 41330, PhotoAmt: 1, VideoAmt: 0,
      Description: "Mother cat and kittens rescued from wet market.",
    },
  },
];

/**
 * Rank shelter pets by calibrated Model 2 long-stay risk * marginal counterfactual uplift.
 */
export function rankShelterQueueByNeed(model) {
  return DEMO_SHELTER_QUEUE.map((pet) => {
    const sim = simulateCounterfactualInterventions(model, pet.profile);
    const priorityScore = sim.baseRisk * 0.65 + (Math.max(0, sim.combinedDropPct) / 100) * 0.35;
    return {
      ...pet,
      longStayRisk: sim.baseRisk,
      potentialDropPct: sim.combinedDropPct,
      topAction: sim.interventions[0]?.label || "Maintain verified listing",
      priorityScore,
    };
  }).sort((a, b) => b.priorityScore - a.priorityScore);
}
