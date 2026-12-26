// Scores an SBA 7(a) application with the exported logistic model (docs/model.json), in the browser or in Node.
// The feature rules are the ones in sba_risk/features.py, written out again here. tests/test_browser.py runs this
// file against the Python scorer, so if the two ever disagree, CI fails.

const NUMERIC = ["log_amount", "guarantee_share", "rate_gap", "jobs", "log_amount_per_job"];
const CATEGORICAL = [
  "fixed_or_variable", "revolver", "collateral", "program", "business_type",
  "business_age", "naics2", "naics3", "state", "franchise",
];
const FEATURES = NUMERIC.concat(CATEGORICAL);

const given = (v) => v !== null && v !== undefined && !(typeof v === "number" && Number.isNaN(v));

function program(method) {
  if (!given(method)) return "other";
  const m = String(method);
  if (/capline/i.test(m) || m.includes("EWCP") || m.startsWith("Export") || m.startsWith("International Trade"))
    return "trade_or_line";
  if (m.startsWith("Community Advantage")) return "community_advantage";
  if (m.includes("Express")) return "express";
  if (m.startsWith("Preferred")) return "preferred";
  if (m === "7a General" || m.startsWith("Certified")) return "general";
  return "other";
}

function businessAge(age) {
  if (!given(age)) return "existing"; // a blank only shows up after a loan goes bad, see features.py
  const a = String(age);
  if (a.startsWith("Existing") || /^Less than .* years old but at least /s.test(a) || a === "Change of Ownership")
    return "existing";
  if (a.startsWith("New")) return "new";
  if (a.startsWith("Startup")) return "startup";
  return "unknown";
}

// Model inputs from the API's field names, as the SERVE query in features.py makes them.
function features(app, model) {
  const gross = Number(app.gross_approval);
  const jobs = given(app.jobs_supported) ? Number(app.jobs_supported) : null;
  const month = String(app.approval_date).slice(0, 7);
  const fv = app.fixed_or_variable;
  const table = given(fv) ? model.rates[fv] : undefined;
  const last = model.last_month; // a later month uses the latest rate known, and the caller is told
  const usual = table ? table[month < last ? month : last] : undefined;
  const rate = given(app.initial_interest_rate) ? Number(app.initial_interest_rate) : null;
  const code = given(app.naics_code) ? String(app.naics_code) : null;
  return {
    log_amount: Math.log(gross),
    guarantee_share: given(app.sba_guaranteed_approval) ? Number(app.sba_guaranteed_approval) / gross : null,
    rate_gap: rate !== null && rate > 0 && usual !== undefined ? rate - usual : null,
    jobs,
    log_amount_per_job: Math.log(gross / Math.max(jobs === null ? 1 : jobs, 1)),
    fixed_or_variable: given(fv) ? String(fv) : null,
    revolver: given(app.revolver) ? String(app.revolver) : null,
    collateral: given(app.collateral) ? String(app.collateral) : null,
    program: program(app.processing_method),
    business_type: given(app.business_type) ? String(app.business_type) : "unknown",
    business_age: businessAge(app.business_age),
    naics2: code === null ? "unknown" : code.slice(0, 2),
    naics3: code === null ? "unknown" : code.slice(0, 3),
    state: given(app.project_state) ? String(app.project_state) : "unknown",
    franchise: given(app.franchise_code) ? "Y" : "N",
    rate_month_missing: month > last,
  };
}

const clip = (p) => Math.min(Math.max(p, 1e-7), 1 - 1e-7);
const logit = (p) => Math.log(clip(p) / (1 - clip(p)));
const sigmoid = (z) => 1 / (1 + Math.exp(-z));

function probability(model, x) {
  let z = model.intercept;
  for (const f of NUMERIC) {
    const n = model.numeric[f];
    const v = x[f] === null ? n.median : x[f];
    z += (n.weight * (v - n.mean)) / n.scale;
  }
  for (const f of CATEGORICAL) {
    const w = model.categories[f][x[f] === null ? "null" : x[f]];
    z += w === undefined ? model.unknown[f] : w;
  }
  const c = model.calibration;
  return sigmoid(c.slope * logit(sigmoid(z)) + c.intercept);
}

function score(model, app, reasons = 3) {
  const x = features(app, model);
  const p = probability(model, x);
  const drops = FEATURES.map((f, i) => {
    const swapped = { ...x, [f]: model.reference[f] };
    return { i, drop: logit(p) - logit(probability(model, swapped)) };
  });
  const round9 = (v) => Math.round(v * 1e9) / 1e9; // ties go to the input listed first, as in score.py
  drops.sort((a, b) => round9(b.drop) - round9(a.drop) || a.i - b.i);
  return {
    probability: p,
    times_average: p / model.train_rate,
    risk_decile: model.decile_cutoffs.filter((c) => c <= p).length + 1,
    reasons: drops
      .slice(0, reasons)
      .filter((d) => d.drop > 0)
      .map((d) => ({ feature: FEATURES[d.i], label: model.labels[FEATURES[d.i]], log_odds: Math.round(d.drop * 1000) / 1000 })),
    warnings: x.rate_month_missing ? ["no market rate for this month yet; used the latest known"] : [],
  };
}

if (typeof module !== "undefined") {
  module.exports = { features, score };
  // node docs/scorer.js model.json applications.json  ->  scores as JSON, for tests/test_browser.py
  if (require.main === module) {
    const fs = require("fs");
    const model = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
    const apps = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
    process.stdout.write(JSON.stringify(apps.map((a) => score(model, a))));
  }
}
