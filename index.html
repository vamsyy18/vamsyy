

import math
from flask import Flask, jsonify, request, Response

app = Flask(__name__)

# Grounded Pima Indians Diabetes Dataset feature stats (768 records)
FEATURE_META = {
    "pregnancies": {"mean": 3.845, "sd": 3.37, "coef": 0.123, "min": 0, "max": 20},
    "glucose":     {"mean": 120.9, "sd": 30.5, "coef": 1.07,  "min": 40, "max": 450},
    "bp":          {"mean": 69.11, "sd": 12.1, "coef": -0.05, "min": 35, "max": 160},
    "skin":        {"mean": 20.54, "sd": 10.5, "coef": 0.04,  "min": 0, "max": 99},
    "insulin":     {"mean": 79.8,  "sd": 85.0, "coef": -0.06, "min": 0, "max": 900},
    "bmi":         {"mean": 31.99, "sd": 6.9,  "coef": 0.65,  "min": 10, "max": 70},
    "dpf":         {"mean": 0.4719, "sd": 0.33, "coef": 0.31, "min": 0.05, "max": 2.5},
    "age":         {"mean": 33.24, "sd": 11.76, "coef": 0.38, "min": 18, "max": 120},
}
INTERCEPT = -0.82


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


@app.route("/")
def index():
    return Response(HTML_TEMPLATE, mimetype="text/html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """REST endpoint for Diabetes Risk Estimation (Limitation 01-04 compliant)."""
    data = request.get_json(force=True, silent=True) or {}
    glucose_type = data.get("glucose_type", "ogtt")
    threshold = float(data.get("threshold", 0.30))
    symptoms_count = int(data.get("symptoms_count", 0))

    # Input validation (Limitation 04)
    values = {}
    errors = []
    for key, meta in FEATURE_META.items():
        if key not in data:
            values[key] = meta["mean"]
            continue
        try:
            v = float(data[key])
        except (ValueError, TypeError):
            errors.append(f"{key} must be a valid number")
            continue
        if v < meta["min"] or v > meta["max"]:
            errors.append(f"{key} ({v}) must be between {meta['min']} and {meta['max']}")
        else:
            values[key] = v

    if "sbp" in data:
        try:
            sbp = float(data["sbp"])
            if sbp < 70 or sbp > 260:
                errors.append(f"sbp ({sbp}) must be between 70 and 260")
            elif "bp" in values and sbp <= values["bp"]:
                errors.append("Systolic BP must be greater than Diastolic BP")
        except (ValueError, TypeError):
            errors.append("sbp must be a valid number")

    if errors:
        return jsonify({"error": "Invalid inputs", "details": errors}), 400

    # Map fasting glucose to comparable 2h OGTT scale for Pima calibration
    model_glucose = (
        min(450.0, max(40.0, values["glucose"] * 1.38))
        if glucose_type == "fasting"
        else values["glucose"]
    )

    z = INTERCEPT
    contributions = {}
    for key, meta in FEATURE_META.items():
        used = model_glucose if key == "glucose" else values[key]
        contrib = meta["coef"] * ((used - meta["mean"]) / meta["sd"])
        contributions[key] = round(contrib, 3)
        z += contrib

    z += min(symptoms_count * 0.14, 0.56)
    prob = sigmoid(z)
    pct = round(prob * 100)

    medium_cutoff = max(0.15, threshold - 0.14)
    if prob >= threshold or (glucose_type == "fasting" and values["glucose"] >= 126) or values["glucose"] >= 200 or values["glucose"] < 70:
        tier = "high"
        advice = "High risk, please see a doctor for confirmatory blood testing (fasting glucose / HbA1c)."
    elif prob >= medium_cutoff:
        tier = "medium"
        advice = "Medium risk — consider scheduling a routine glucose screening with a doctor."
    else:
        tier = "low"
        advice = "Low risk — continue routine annual checkups and healthy habits."

    return jsonify({
        "disclaimer": "This is a risk estimate, not a medical diagnosis.",
        "risk_tier": tier,
        "probability_pct": pct,
        "threshold": threshold,
        "advice": advice,
        "contributions": contributions,
    })


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>CareLens AI — Healthcare Assistance &amp; Diabetes Risk Prediction</title>
  <script src="https://cdn.tailwindcss.com/3.4.17"></script>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <script src="https://unpkg.com/lucide@0.460.0/dist/umd/lucide.min.js"></script>
  <style>
    :root {
      --primary: #0f766e;
      --primary-light: #14b8a6;
      --primary-soft: #f0fdfa;
      --surface: #ffffff;
      --bg: #f8fafc;
      --ink: #0f172a;
      --muted: #475569;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      background-color: var(--bg);
      color: var(--ink);
      -webkit-font-smoothing: antialiased;
    }

    .tabular-nums { font-variant-numeric: tabular-nums; }

    .nav-tab {
      transition: all 0.18s ease;
      white-space: nowrap;
    }
    .nav-tab.active {
      background-color: #0f766e;
      color: #ffffff;
      box-shadow: 0 1px 3px rgba(15, 118, 110, 0.28);
    }
    .nav-tab:not(.active):hover {
      background-color: #e2e8f0;
      color: #0f172a;
    }

    .field-input {
      width: 100%;
      border: 1.5px solid #cbd5e1;
      border-radius: 0.625rem;
      padding: 0.55rem 0.75rem;
      font-size: 0.9375rem;
      background: #ffffff;
      color: #0f172a;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .field-input:focus {
      outline: none;
      border-color: #0f766e;
      box-shadow: 0 0 0 3px rgba(20, 184, 166, 0.18);
    }
    .field-input.invalid {
      border-color: #dc2626;
      background-color: #fef2f2;
    }
    .field-input.invalid:focus {
      box-shadow: 0 0 0 3px rgba(220, 38, 38, 0.15);
    }

    .risk-badge-low {
      background-color: #ecfdf5;
      color: #065f46;
      border: 1px solid #a7f3d0;
    }
    .risk-badge-medium {
      background-color: #fffbeb;
      color: #92400e;
      border: 1px solid #fde68a;
    }
    .risk-badge-high {
      background-color: #fef2f2;
      color: #991b1b;
      border: 1px solid #fecaca;
    }

    .symptom-chip input:checked + span {
      background-color: #f0fdfa;
      border-color: #0f766e;
      color: #0f766e;
      font-weight: 600;
    }

    input[type="range"] {
      accent-color: #0f766e;
    }

    .no-scrollbar::-webkit-scrollbar { display: none; }
    .no-scrollbar { -ms-overflow-style: none; scrollbar-width: none; }

    @media print {
      .no-print { display: none !important; }
      body { background: #ffffff; }
      .print-card { box-shadow: none !important; border: 1px solid #cbd5e1 !important; }
    }
  </style>
</head>
<body class="min-h-screen flex flex-col">

  <!-- Persistent Medical Safety Disclaimer (Limitation 01) -->
  <div class="bg-amber-50 border-b border-amber-200 px-4 py-2.5 text-amber-950 text-xs sm:text-sm" role="alert">
    <div class="max-w-6xl mx-auto flex items-start sm:items-center gap-2.5">
      <i data-lucide="shield-alert" class="w-4 h-4 text-amber-600 shrink-0 mt-0.5 sm:mt-0"></i>
      <p class="leading-snug">
        <strong class="font-semibold">Medical Disclaimer:</strong>
        This is a <strong>risk estimate, not a diagnosis</strong>. CareLens AI is an educational decision-support prototype grounded in the public Pima Indians Diabetes benchmark dataset. Always consult a qualified doctor for medical advice or emergencies.
      </p>
    </div>
  </div>

  <!-- Top Navigation Header -->
  <header class="bg-white border-b border-slate-200 sticky top-0 z-30 no-print">
    <div class="max-w-6xl mx-auto px-4 py-3 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
      <div class="flex items-center justify-between">
        <div class="flex items-center gap-2.5">
          <div class="w-9 h-9 rounded-xl bg-teal-700 text-white flex items-center justify-center shadow-sm">
            <i data-lucide="activity" class="w-5 h-5"></i>
          </div>
          <div>
            <h1 class="text-lg font-bold tracking-tight text-slate-900 leading-none">CareLens AI</h1>
            <p class="text-[11px] text-slate-500 mt-0.5 whitespace-nowrap">Diabetes &amp; Symptom Assistant</p>
          </div>
        </div>
        <span class="md:hidden inline-flex items-center gap-1 text-[11px] font-medium px-2 py-1 rounded-full bg-teal-50 text-teal-800 border border-teal-200">
          <i data-lucide="lock" class="w-3 h-3"></i> Local Only
        </span>
      </div>

      <nav class="flex items-center gap-1.5 overflow-x-auto no-scrollbar pb-0.5 md:pb-0" aria-label="Main navigation">
        <button type="button" data-tab="home" class="nav-tab active px-2 py-1.5 rounded-lg text-xs font-medium text-slate-700 inline-flex items-center gap-1.5">
          <i data-lucide="home" class="w-4 h-4"></i>
          Home
        </button>
        <button type="button" data-tab="checker" class="nav-tab px-2 py-1.5 rounded-lg text-xs font-medium text-slate-700 inline-flex items-center gap-1.5">
          <i data-lucide="heart-pulse" class="w-4 h-4"></i>
          Risk Checker
        </button>
        <button type="button" data-tab="symptoms" class="nav-tab px-2 py-1.5 rounded-lg text-xs font-medium text-slate-700 inline-flex items-center gap-1.5">
          <i data-lucide="stethoscope" class="w-4 h-4"></i>
          Symptom Guide
        </button>
        <button type="button" data-tab="metrics" class="nav-tab px-2 py-1.5 rounded-lg text-xs font-medium text-slate-700 inline-flex items-center gap-1.5">
          <i data-lucide="bar-chart-3" class="w-4 h-4"></i>
          Model &amp; Recall
        </button>
        <button type="button" data-tab="history" class="nav-tab px-2 py-1.5 rounded-lg text-xs font-medium text-slate-700 inline-flex items-center gap-1.5">
          <i data-lucide="clipboard-list" class="w-4 h-4"></i>
          Saved Checks
          <span id="history-count-badge" class="ml-0.5 px-1.5 py-0.5 text-[10px] rounded-full bg-slate-200 text-slate-800 font-semibold">0</span>
        </button>
        <button type="button" data-tab="data" class="nav-tab px-2 py-1.5 rounded-lg text-xs font-medium text-slate-700 inline-flex items-center gap-1.5">
          <i data-lucide="database" class="w-4 h-4"></i>
          Data &amp; Deploy
        </button>
      </nav>

      <button type="button" id="btn-auth-open" class="shrink-0 px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition whitespace-nowrap">
        <i data-lucide="user-plus" class="w-3.5 h-3.5"></i>
        <span id="auth-btn-label">Register</span>
      </button>

    </div>
  </header>

  <!-- Main Workspace -->
  <main class="flex-1 max-w-6xl w-full mx-auto px-4 py-6">

    <!-- ================= TAB 0: HOME / PROTOTYPE WEBSITE ================= -->
    <section id="tab-home" class="space-y-8">
      <!-- Hero Banner -->
      <div class="bg-gradient-to-br from-teal-900 via-teal-800 to-slate-900 text-white rounded-3xl p-6 sm:p-10 shadow-md overflow-hidden relative">
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center relative z-10">
          <div class="lg:col-span-7 space-y-5">
            <span class="inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1 rounded-full bg-teal-500/20 border border-teal-300/30 text-teal-100">
              <i data-lucide="sparkles" class="w-3.5 h-3.5"></i>
              IGNITE 2026 &middot; Problem Statement 2 Prototype
            </span>
            <h2 class="text-3xl sm:text-4xl font-bold tracking-tight leading-tight">
              AI-Based Healthcare Assistance &amp; Risk Prediction
            </h2>
            <p class="text-sm sm:text-base text-teal-50/90 leading-relaxed max-w-xl">
              Many people do not know how serious their symptoms or health numbers are. CareLens AI turns simple inputs&mdash;age, blood pressure, sugar level, BMI, and symptoms&mdash;into a clear risk estimate, plain-English explanation, and practical guidance on when to see a doctor.
            </p>
            <div class="flex flex-wrap gap-3 pt-1">
              <button type="button" data-go-tab="checker" class="px-5 py-3 rounded-xl bg-white text-teal-900 hover:bg-teal-50 font-semibold text-sm shadow-sm transition inline-flex items-center gap-2">
                <i data-lucide="heart-pulse" class="w-4 h-4"></i>
                Start Risk Check
              </button>
              <button type="button" data-go-tab="symptoms" class="px-5 py-3 rounded-xl bg-teal-700/80 hover:bg-teal-600 text-white border border-teal-400/40 font-semibold text-sm transition inline-flex items-center gap-2">
                <i data-lucide="stethoscope" class="w-4 h-4"></i>
                Open Symptom Guide
              </button>
            </div>
          </div>

          <!-- Hero Snapshot Card -->
          <div class="lg:col-span-5">
            <div class="bg-white/10 backdrop-blur-sm border border-white/20 rounded-2xl p-5 space-y-4">
              <div class="flex items-center justify-between border-b border-white/15 pb-3">
                <span class="text-xs font-semibold uppercase tracking-wider text-teal-200">Prototype Highlights</span>
                <span class="text-[11px] font-medium px-2 py-0.5 rounded-full bg-emerald-400/20 text-emerald-100 border border-emerald-300/30">Ready to Deploy</span>
              </div>
              <div class="grid grid-cols-2 gap-3">
                <div class="rounded-xl bg-white/10 p-3">
                  <p class="text-[11px] text-teal-200">Public Dataset</p>
                  <p class="text-xl font-bold tabular-nums mt-0.5">768 rows</p>
                  <p class="text-[10px] text-teal-100/80">Pima Indians Diabetes</p>
                </div>
                <div class="rounded-xl bg-white/10 p-3">
                  <p class="text-[11px] text-teal-200">Recall @ 0.30 Cutoff</p>
                  <p class="text-xl font-bold tabular-nums mt-0.5">79.6%</p>
                  <p class="text-[10px] text-teal-100/80">vs 0% dummy baseline</p>
                </div>
                <div class="rounded-xl bg-white/10 p-3">
                  <p class="text-[11px] text-teal-200">Patient Data Stored</p>
                  <p class="text-xl font-bold tabular-nums mt-0.5">Zero</p>
                  <p class="text-[10px] text-teal-100/80">100% browser-side</p>
                </div>
                <div class="rounded-xl bg-white/10 p-3">
                  <p class="text-[11px] text-teal-200">Limitations Solved</p>
                  <p class="text-xl font-bold tabular-nums mt-0.5">4 / 4</p>
                  <p class="text-[10px] text-teal-100/80">Safety, privacy, recall, checks</p>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- How It Works -->
      <div class="space-y-4">
        <div>
          <h3 class="text-lg font-bold text-slate-900">How CareLens AI Works</h3>
          <p class="text-xs sm:text-sm text-slate-600 mt-0.5">Three transparent steps from raw health numbers to clear, safe guidance.</p>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-2">
            <span class="w-8 h-8 rounded-lg bg-teal-50 text-teal-800 border border-teal-200 font-bold text-sm inline-flex items-center justify-center">1</span>
            <h4 class="text-sm font-bold text-slate-900">Enter Numbers &amp; Symptoms</h4>
            <p class="text-xs sm:text-sm text-slate-600 leading-relaxed">Input age, blood pressure, sugar level, BMI, and optional symptoms. Strict range checks immediately block impossible values like age 500.</p>
          </div>
          <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-2">
            <span class="w-8 h-8 rounded-lg bg-teal-50 text-teal-800 border border-teal-200 font-bold text-sm inline-flex items-center justify-center">2</span>
            <h4 class="text-sm font-bold text-slate-900">Explainable Risk Estimate</h4>
            <p class="text-xs sm:text-sm text-slate-600 leading-relaxed">A calibrated logistic regression model estimates Low, Medium, or High risk and explains which factors drove the score in plain English.</p>
          </div>
          <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-2">
            <span class="w-8 h-8 rounded-lg bg-teal-50 text-teal-800 border border-teal-200 font-bold text-sm inline-flex items-center justify-center">3</span>
            <h4 class="text-sm font-bold text-slate-900">Actionable Next Steps</h4>
            <p class="text-xs sm:text-sm text-slate-600 leading-relaxed">Receive clear advice on when to meet a doctor, plus personalized self-care, home remedies, and educational OTC vs. prescription overviews.</p>
          </div>
        </div>
      </div>

      <!-- 4 Limitations Solved -->
      <div class="bg-white border border-slate-200 rounded-2xl p-5 sm:p-6 shadow-sm space-y-4">
        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h3 class="text-lg font-bold text-slate-900">How All 4 Limitations Are Solved</h3>
            <p class="text-xs sm:text-sm text-slate-600 mt-0.5">Directly mapped to the IGNITE 2026 Problem Statement 2 requirements.</p>
          </div>
          <button type="button" data-go-tab="metrics" class="text-xs font-semibold text-teal-700 hover:underline inline-flex items-center gap-1 shrink-0">
            Inspect model metrics <i data-lucide="arrow-right" class="w-3.5 h-3.5"></i>
          </button>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div class="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-1.5">
            <div class="flex items-center gap-2">
              <span class="text-xs font-bold px-2 py-0.5 rounded bg-amber-100 text-amber-900">01</span>
              <h4 class="text-sm font-bold text-slate-900">Not a Doctor</h4>
            </div>
            <p class="text-xs sm:text-sm text-slate-600 leading-relaxed">A persistent top banner states this is a risk estimate, not a diagnosis. High-risk results explicitly say <strong>&ldquo;High risk, please see a doctor.&rdquo;</strong></p>
          </div>

          <div class="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-1.5">
            <div class="flex items-center gap-2">
              <span class="text-xs font-bold px-2 py-0.5 rounded bg-teal-100 text-teal-900">02</span>
              <h4 class="text-sm font-bold text-slate-900">Health Data Is Private</h4>
            </div>
            <p class="text-xs sm:text-sm text-slate-600 leading-relaxed">Zero real patient data is collected or transmitted. Benchmarks come strictly from the public <strong>Pima Indians Diabetes (NIDDK)</strong> dataset.</p>
          </div>

          <div class="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-1.5">
            <div class="flex items-center gap-2">
              <span class="text-xs font-bold px-2 py-0.5 rounded bg-sky-100 text-sky-900">03</span>
              <h4 class="text-sm font-bold text-slate-900">Precision &amp; Recall Over Accuracy</h4>
            </div>
            <p class="text-xs sm:text-sm text-slate-600 leading-relaxed">Missing a sick person is worse than a false alarm. The interactive cutoff defaults to <strong>0.30 (Screening Mode)</strong>, raising recall to <strong>79.6%</strong> on published test splits.</p>
          </div>

          <div class="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-1.5">
            <div class="flex items-center gap-2">
              <span class="text-xs font-bold px-2 py-0.5 rounded bg-rose-100 text-rose-900">04</span>
              <h4 class="text-sm font-bold text-slate-900">Wrong Input Protection</h4>
            </div>
            <p class="text-xs sm:text-sm text-slate-600 leading-relaxed">Strict client-side validation checks every numeric field and flags out-of-range entries (try the <strong>Test Age 500</strong> demo preset inside Risk Checker).</p>
          </div>
        </div>
      </div>

      <!-- Explore Prototype Sections -->
      <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <button type="button" data-go-tab="checker" class="text-left bg-white hover:border-teal-400 border border-slate-200 rounded-2xl p-4 shadow-sm transition space-y-1.5">
          <i data-lucide="heart-pulse" class="w-5 h-5 text-teal-700"></i>
          <h4 class="text-sm font-bold text-slate-900">Risk Checker</h4>
          <p class="text-xs text-slate-600">Interactive diabetes screening, factor chart &amp; validation demos.</p>
        </button>
        <button type="button" data-go-tab="symptoms" class="text-left bg-white hover:border-teal-400 border border-slate-200 rounded-2xl p-4 shadow-sm transition space-y-1.5">
          <i data-lucide="stethoscope" class="w-5 h-5 text-teal-700"></i>
          <h4 class="text-sm font-bold text-slate-900">Symptom Guide</h4>
          <p class="text-xs text-slate-600">Causes, self-care, natural remedies, OTC/Rx classes &amp; red flags.</p>
        </button>
        <button type="button" data-go-tab="metrics" class="text-left bg-white hover:border-teal-400 border border-slate-200 rounded-2xl p-4 shadow-sm transition space-y-1.5">
          <i data-lucide="bar-chart-3" class="w-5 h-5 text-teal-700"></i>
          <h4 class="text-sm font-bold text-slate-900">Model &amp; Recall</h4>
          <p class="text-xs text-slate-600">Class imbalance charts &amp; precision/recall threshold trade-offs.</p>
        </button>
        <button type="button" data-go-tab="data" class="text-left bg-white hover:border-teal-400 border border-slate-200 rounded-2xl p-4 shadow-sm transition space-y-1.5">
          <i data-lucide="database" class="w-5 h-5 text-teal-700"></i>
          <h4 class="text-sm font-bold text-slate-900">Data &amp; Deploy</h4>
          <p class="text-xs text-slate-600">Public dataset stats &amp; 2-minute static hosting steps.</p>
        </button>
      </div>
    </section>

    <!-- ================= TAB 1: RISK CHECKER ================= -->
    <section id="tab-checker" class="hidden space-y-6">
      <!-- Intro Strip & Demo Presets -->
      <div class="bg-white border border-slate-200 rounded-2xl p-4 sm:p-5 shadow-sm flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div>
          <h2 class="text-base sm:text-lg font-semibold text-slate-900">Diabetes Risk Screening &amp; Plain-English Guidance</h2>
          <p class="text-xs sm:text-sm text-slate-600 mt-1 max-w-2xl">
            Enter simple health numbers and optional symptoms to estimate your diabetes risk using an interpretable logistic regression model. All calculations happen privately in your browser.
          </p>
        </div>
        <div class="flex flex-wrap lg:flex-nowrap items-center gap-2 shrink-0 no-print">
          <span class="text-xs font-medium text-slate-500 mr-1">Demo presets:</span>
          <button type="button" data-preset="low" class="preset-btn px-2.5 py-1.5 rounded-lg text-xs font-medium bg-emerald-50 text-emerald-800 border border-emerald-200 hover:bg-emerald-100 transition">Low Risk</button>
          <button type="button" data-preset="medium" class="preset-btn px-2.5 py-1.5 rounded-lg text-xs font-medium bg-amber-50 text-amber-800 border border-amber-200 hover:bg-amber-100 transition">Medium Risk</button>
          <button type="button" data-preset="high" class="preset-btn px-2.5 py-1.5 rounded-lg text-xs font-medium bg-rose-50 text-rose-800 border border-rose-200 hover:bg-rose-100 transition">High Risk</button>
          <button type="button" data-preset="invalid" class="preset-btn px-2.5 py-1.5 rounded-lg text-xs font-medium bg-slate-100 text-slate-700 border border-slate-300 hover:bg-slate-200 transition">Test Age 500</button>
        </div>
      </div>

      <!-- 2-Column Assessment + Results Grid -->
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">

        <!-- Left Column: Input Form -->
        <form id="risk-form" class="lg:col-span-6 bg-white border border-slate-200 rounded-2xl p-5 shadow-sm print-card space-y-5" novalidate>
          <div class="flex items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <h3 class="text-sm sm:text-base font-semibold text-slate-900">Your Health Inputs</h3>
              <p class="text-xs text-slate-500">Strict validation blocks impossible values (Limitation 04)</p>
            </div>
            <div class="inline-flex rounded-lg bg-slate-100 p-0.5 border border-slate-200 text-xs font-medium no-print">
              <button type="button" id="mode-simple" class="px-2.5 py-1 rounded-md bg-white text-slate-900 shadow-sm">Simple</button>
              <button type="button" id="mode-full" class="px-2.5 py-1 rounded-md text-slate-600 hover:text-slate-900">Full Clinical</button>
            </div>
          </div>

          <!-- Validation Alert Banner (shown when any input is out of range) -->
          <div id="validation-summary" class="hidden rounded-xl bg-rose-50 border border-rose-200 p-3 text-xs sm:text-sm text-rose-800 flex items-start gap-2">
            <i data-lucide="alert-circle" class="w-4 h-4 text-rose-600 shrink-0 mt-0.5"></i>
            <div>
              <p class="font-semibold">Please fix invalid inputs before calculating:</p>
              <p id="validation-summary-text" class="mt-0.5 text-rose-700"></p>
            </div>
          </div>

          <!-- Core Numeric Inputs -->
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label for="input-age" class="block text-xs font-semibold text-slate-700 mb-1">Age (years)</label>
              <input id="input-age" type="number" step="1" value="32" class="field-input tabular-nums" aria-describedby="hint-age err-age" />
              <p id="hint-age" class="text-[11px] text-slate-500 mt-1">Valid range: 18 – 120 years</p>
              <p id="err-age" class="hidden text-[11px] text-rose-600 font-medium mt-0.5"></p>
            </div>

            <div>
              <div class="flex items-center justify-between gap-1 mb-1">
                <label for="input-glucose" class="block text-xs font-semibold text-slate-700">Glucose (mg/dL)</label>
                <span id="glucose-ada-badge" class="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">Normal Range</span>
              </div>
              <div class="flex gap-1.5">
                <input id="input-glucose" type="number" step="1" value="112" class="field-input tabular-nums flex-1" aria-describedby="hint-glucose err-glucose" />
                <select id="input-glucose-type" class="field-input text-xs w-28 shrink-0 px-2" aria-label="Glucose test type">
                  <option value="ogtt" selected>2h / Post-meal</option>
                  <option value="fasting">Fasting</option>
                </select>
              </div>
              <p id="hint-glucose" class="text-[11px] text-slate-500 mt-1">Valid: 40 – 450 mg/dL &middot; Type affects accuracy</p>
              <p id="err-glucose" class="hidden text-[11px] text-rose-600 font-medium mt-0.5"></p>
            </div>

            <div>
              <label for="input-bp" class="block text-xs font-semibold text-slate-700 mb-1">Blood Pressure (Sys / Dia mm Hg)</label>
              <div class="grid grid-cols-2 gap-1.5">
                <input id="input-sbp" type="number" step="1" value="118" placeholder="Sys" class="field-input tabular-nums" aria-label="Systolic blood pressure" />
                <input id="input-bp" type="number" step="1" value="72" placeholder="Dia" class="field-input tabular-nums" aria-describedby="hint-bp err-bp" aria-label="Diastolic blood pressure" />
              </div>
              <p id="hint-bp" class="text-[11px] text-slate-500 mt-1">Valid: Sys 70–260 &middot; Dia 35–160 &middot; Sys &gt; Dia</p>
              <p id="err-bp" class="hidden text-[11px] text-rose-600 font-medium mt-0.5"></p>
            </div>

            <div>
              <div class="flex items-center justify-between mb-1">
                <label for="input-bmi" class="block text-xs font-semibold text-slate-700">BMI (kg/m&sup2;)</label>
                <button type="button" id="open-bmi-calc" class="text-[11px] font-medium text-teal-700 hover:underline no-print">Calculate BMI</button>
              </div>
              <input id="input-bmi" type="number" step="0.1" value="25.4" class="field-input tabular-nums" aria-describedby="hint-bmi err-bmi" />
              <p id="hint-bmi" class="text-[11px] text-slate-500 mt-1">Valid: 10 – 70 kg/m&sup2; (Healthy: 18.5–24.9)</p>
              <p id="err-bmi" class="hidden text-[11px] text-rose-600 font-medium mt-0.5"></p>
            </div>
          </div>

          <!-- Extra Clinical Inputs (Full Mode) -->
          <div id="full-clinical-fields" class="hidden pt-3 border-t border-slate-100 space-y-4">
            <p class="text-xs font-semibold text-teal-800 bg-teal-50 border border-teal-100 rounded-lg px-3 py-1.5 inline-flex items-center gap-1.5">
              <i data-lucide="stethoscope" class="w-3.5 h-3.5"></i>
              Additional Pima Dataset Clinical Parameters
            </p>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <label for="input-pregnancies" class="block text-xs font-semibold text-slate-700 mb-1">Pregnancies</label>
                <input id="input-pregnancies" type="number" step="1" value="1" class="field-input tabular-nums" />
                <p class="text-[11px] text-slate-500 mt-1">Valid: 0 – 20 (Enter 0 if N/A)</p>
                <p id="err-pregnancies" class="hidden text-[11px] text-rose-600 font-medium mt-0.5"></p>
              </div>

              <div>
                <label for="input-dpf" class="block text-xs font-semibold text-slate-700 mb-1">Family History Score (DPF)</label>
                <input id="input-dpf" type="number" step="0.01" value="0.37" class="field-input tabular-nums" />
                <p class="text-[11px] text-slate-500 mt-1">Valid: 0.05 – 2.50 (Dataset median: 0.37)</p>
                <p id="err-dpf" class="hidden text-[11px] text-rose-600 font-medium mt-0.5"></p>
              </div>

              <div>
                <label for="input-insulin" class="block text-xs font-semibold text-slate-700 mb-1">2-Hour Serum Insulin (&micro;U/mL)</label>
                <input id="input-insulin" type="number" step="1" value="80" class="field-input tabular-nums" />
                <p class="text-[11px] text-slate-500 mt-1">Valid: 0 – 900 (Optional lab test)</p>
                <p id="err-insulin" class="hidden text-[11px] text-rose-600 font-medium mt-0.5"></p>
              </div>

              <div>
                <label for="input-skin" class="block text-xs font-semibold text-slate-700 mb-1">Skin Fold Thickness (mm)</label>
                <input id="input-skin" type="number" step="1" value="23" class="field-input tabular-nums" />
                <p class="text-[11px] text-slate-500 mt-1">Valid: 0 – 99 (Dataset median: 23 mm)</p>
                <p id="err-skin" class="hidden text-[11px] text-rose-600 font-medium mt-0.5"></p>
              </div>
            </div>
          </div>

          <!-- Symptom Screening Checklist -->
          <div class="pt-3 border-t border-slate-100">
            <label class="block text-xs font-semibold text-slate-700 mb-2">Current Symptoms <span class="font-normal text-slate-500">(optional, used to strengthen guidance)</span></label>
            <div class="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <label class="symptom-chip cursor-pointer">
                <input type="checkbox" class="sr-only symptom-cb" value="thirst" data-label="excessive thirst" />
                <span class="flex items-center gap-2 px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-xs text-slate-700 hover:border-teal-400 transition">
                  <i data-lucide="droplets" class="w-3.5 h-3.5 shrink-0"></i> Excessive thirst
                </span>
              </label>
              <label class="symptom-chip cursor-pointer">
                <input type="checkbox" class="sr-only symptom-cb" value="urination" data-label="frequent urination" />
                <span class="flex items-center gap-2 px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-xs text-slate-700 hover:border-teal-400 transition">
                  <i data-lucide="clock" class="w-3.5 h-3.5 shrink-0"></i> Frequent urination
                </span>
              </label>
              <label class="symptom-chip cursor-pointer">
                <input type="checkbox" class="sr-only symptom-cb" value="fatigue" data-label="unexplained fatigue" />
                <span class="flex items-center gap-2 px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-xs text-slate-700 hover:border-teal-400 transition">
                  <i data-lucide="battery-low" class="w-3.5 h-3.5 shrink-0"></i> Unexplained fatigue
                </span>
              </label>
              <label class="symptom-chip cursor-pointer">
                <input type="checkbox" class="sr-only symptom-cb" value="vision" data-label="blurred vision" />
                <span class="flex items-center gap-2 px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-xs text-slate-700 hover:border-teal-400 transition">
                  <i data-lucide="eye-off" class="w-3.5 h-3.5 shrink-0"></i> Blurred vision
                </span>
              </label>
              <label class="symptom-chip cursor-pointer">
                <input type="checkbox" class="sr-only symptom-cb" value="healing" data-label="slow-healing wounds" />
                <span class="flex items-center gap-2 px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-xs text-slate-700 hover:border-teal-400 transition">
                  <i data-lucide="bandage" class="w-3.5 h-3.5 shrink-0"></i> Slow-healing cuts
                </span>
              </label>
              <label class="symptom-chip cursor-pointer">
                <input type="checkbox" class="sr-only symptom-cb" value="tingling" data-label="tingling hands or feet" />
                <span class="flex items-center gap-2 px-3 py-2 rounded-lg border border-slate-200 bg-slate-50 text-xs text-slate-700 hover:border-teal-400 transition">
                  <i data-lucide="zap" class="w-3.5 h-3.5 shrink-0"></i> Tingling hands / feet
                </span>
              </label>
            </div>
          </div>

          <!-- Recall-Focused Threshold Slider -->
          <div class="pt-3 border-t border-slate-100">
            <div class="flex items-center justify-between mb-1">
              <label for="input-threshold" class="text-xs font-semibold text-slate-700">High-Risk Screening Cutoff</label>
              <span id="threshold-display" class="text-xs font-bold text-teal-800 bg-teal-50 px-2 py-0.5 rounded-full tabular-nums">0.30 (Screening)</span>
            </div>
            <input id="input-threshold" type="range" min="0.20" max="0.65" step="0.05" value="0.30" class="w-full cursor-pointer" />
            <div class="flex justify-between text-[11px] text-slate-500 mt-0.5">
              <span>0.20 (Higher Recall)</span>
              <span>0.50 (Default ML)</span>
              <span>0.65 (Fewer False Alarms)</span>
            </div>
          </div>

          <!-- Submit Actions -->
          <div class="flex flex-wrap gap-2.5 pt-2 no-print">
            <button type="submit" id="btn-assess" class="flex-1 bg-teal-700 hover:bg-teal-800 text-white font-semibold text-sm py-2.5 px-4 rounded-xl shadow-sm transition inline-flex items-center justify-center gap-2">
              <i data-lucide="sparkles" class="w-4 h-4"></i>
              Calculate Risk Estimate
            </button>
            <button type="button" id="btn-reset" class="px-4 py-2.5 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 font-medium text-sm transition inline-flex items-center gap-1.5">
              <i data-lucide="rotate-ccw" class="w-4 h-4"></i>
              Reset
            </button>
          </div>
        </form>

        <!-- Right Column: Live Assessment Output -->
        <div class="lg:col-span-6 space-y-5">

          <!-- Primary Result Card -->
          <div id="result-card" class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm print-card space-y-4">
            <div class="flex items-start justify-between gap-3">
              <div>
                <p class="text-xs font-semibold uppercase tracking-wider text-slate-500">Estimated Risk Level</p>
                <div class="flex items-center gap-2.5 mt-1.5">
                  <span id="risk-badge" class="risk-badge-low px-3.5 py-1 rounded-full text-sm font-bold inline-flex items-center gap-1.5">
                    <i id="risk-icon" data-lucide="check-circle-2" class="w-4 h-4"></i>
                    <span id="risk-label">Low Risk</span>
                  </span>
                  <span id="risk-prob-text" class="text-2xl font-bold text-slate-900 tabular-nums">18%</span>
                </div>
              </div>
              <div class="text-right">
                <p class="text-[11px] text-slate-500">Model</p>
                <p class="text-xs font-semibold text-slate-700">Logistic Regression</p>
                <p class="text-[11px] text-slate-400">Threshold: <span id="result-cutoff-note" class="tabular-nums">30%</span></p>
              </div>
            </div>

            <!-- Risk Meter Bar -->
            <div>
              <div class="relative h-3 w-full rounded-full bg-slate-100 overflow-hidden">
                <div id="risk-bar" class="h-full rounded-full bg-emerald-500 transition-all duration-300" style="width: 18%;"></div>
                <div id="risk-threshold-marker" class="absolute top-0 bottom-0 w-0.5 bg-slate-800" style="left: 30%;" title="High-risk screening cutoff"></div>
              </div>
              <div class="relative flex justify-between text-[10px] text-slate-500 mt-1 tabular-nums">
                <span>0%</span>
                <span id="marker-label-wrap" class="absolute -translate-x-1/2 font-medium text-slate-700 whitespace-nowrap" style="left: 30%;">Cutoff (<span id="marker-label">30%</span>)</span>
                <span>100%</span>
              </div>
            </div>

            <!-- Plain-English Explanation (Bonus Tip) -->
            <div class="rounded-xl bg-slate-50 border border-slate-200 p-3.5">
              <div class="flex items-center gap-1.5 text-xs font-semibold text-slate-800 mb-1">
                <i data-lucide="message-square-text" class="w-3.5 h-3.5 text-teal-700"></i>
                Why this estimate? (Simple Explanation)
              </div>
              <p id="explanation-text" class="text-sm text-slate-700 leading-relaxed">
                Your estimated risk is low because your sugar level (112 mg/dL), blood pressure (72 mm Hg), and age (32) are currently within typical ranges.
              </p>
            </div>

            <!-- Actionable Doctor Guidance -->
            <div id="doctor-card" class="rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 space-y-1.5">
              <div class="flex items-center gap-2">
                <i id="doctor-icon" data-lucide="calendar-check" class="w-4 h-4 text-emerald-700 shrink-0"></i>
                <p id="doctor-title" class="text-sm font-bold text-emerald-950">Routine Monitoring Recommended</p>
              </div>
              <p id="doctor-advice" class="text-xs sm:text-sm text-emerald-900 leading-relaxed">
                No urgent warning flags detected from these inputs. Continue regular annual checkups, a balanced diet, and physical activity. Remember, this tool is a risk estimate—not a medical diagnosis.
              </p>
            </div>

            <!-- Action Buttons -->
            <div class="flex flex-wrap gap-2 pt-1 no-print">
              <button type="button" id="btn-save-check" class="px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition">
                <i data-lucide="bookmark-plus" class="w-3.5 h-3.5"></i>
                Save to Local Log
              </button>
              <button type="button" id="btn-print" class="px-3.5 py-2 rounded-xl border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 text-xs font-medium inline-flex items-center gap-1.5 transition">
                <i data-lucide="printer" class="w-3.5 h-3.5"></i>
                Print Summary
              </button>
              <button type="button" id="btn-open-symptom-guide" class="px-3.5 py-2 rounded-xl bg-teal-50 hover:bg-teal-100 text-teal-800 border border-teal-200 text-xs font-semibold inline-flex items-center gap-1.5 transition">
                <i data-lucide="stethoscope" class="w-3.5 h-3.5"></i>
                Ask Symptom Guide
              </button>
            </div>
          </div>

          <!-- Feature Contribution Chart Card -->
          <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm print-card">
            <div class="flex items-center justify-between mb-3">
              <div>
                <h3 class="text-sm font-semibold text-slate-900">What Drove This Estimate?</h3>
                <p class="text-xs text-slate-500">Contribution relative to dataset baseline (right = raises risk, left = lowers risk)</p>
              </div>
            </div>
            <div class="relative h-64">
              <canvas id="contribution-chart"></canvas>
            </div>
            <p class="text-[11px] text-slate-400 mt-2">
              Note: Directionally calibrated educational logistic regression scoring based on Pima Indians Diabetes feature relationships. Not clinically validated for medical diagnosis.
            </p>
          </div>
        </div>
      </div>
    </section>

    <!-- ================= TAB: PERSONALIZED SYMPTOM GUIDE ================= -->
    <section id="tab-symptoms" class="hidden space-y-6">
      <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
        <div class="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-3">
          <div>
            <h2 class="text-base sm:text-lg font-semibold text-slate-900">Personalized Symptom Care Assistant</h2>
            <p class="text-xs sm:text-sm text-slate-600 mt-1 max-w-3xl">
              Tell me what symptom you&rsquo;re experiencing. I&rsquo;ll organize possible causes, safe self-care steps, natural home remedies, common OTC and prescription-only medicine classes doctors discuss, and when to see a doctor &mdash; tailored with your vitals from <strong>Risk Checker</strong>.
            </p>
          </div>
          <div id="symptom-vitals-pill" class="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-teal-50 border border-teal-200 text-teal-900 text-xs font-medium shrink-0">
            <i data-lucide="activity" class="w-3.5 h-3.5 text-teal-700"></i>
            <span id="symptom-vitals-text">Using vitals: Age 32 &middot; Glucose 112 &middot; BP 72</span>
          </div>
        </div>

        <form id="symptom-form" class="mt-4 space-y-4">
          <div class="flex flex-col sm:flex-row gap-2.5">
            <div class="relative flex-1">
              <input id="symptom-query" type="text" placeholder="Type your symptom (e.g., headache, fever, excessive thirst, fatigue, cough, acidity...)" class="field-input pr-10" />
            </div>
            <button type="submit" id="btn-ask-symptom" class="bg-teal-700 hover:bg-teal-800 text-white font-semibold text-sm px-5 py-2.5 rounded-xl shadow-sm transition inline-flex items-center justify-center gap-2 shrink-0">
              <i data-lucide="sparkles" class="w-4 h-4"></i>
              Get Care Guide
            </button>
          </div>

          <div class="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label for="symptom-duration" class="block text-xs font-semibold text-slate-700 mb-1">How long have you had this?</label>
              <select id="symptom-duration" class="field-input text-sm">
                <option value="lt1">Less than 1 day</option>
                <option value="1to3" selected>1 – 3 days</option>
                <option value="4to7">4 – 7 days</option>
                <option value="gt7">More than 1 week</option>
              </select>
            </div>
            <div>
              <label for="symptom-severity" class="block text-xs font-semibold text-slate-700 mb-1">How severe does it feel?</label>
              <select id="symptom-severity" class="field-input text-sm">
                <option value="mild" selected>Mild (manageable, daily life okay)</option>
                <option value="moderate">Moderate (uncomfortable, disrupts routine)</option>
                <option value="severe">Severe (intense, sudden, or worsening fast)</option>
              </select>
            </div>
          </div>

          <div>
            <p class="text-[11px] font-semibold uppercase tracking-wide text-slate-500 mb-2">Common Symptoms (tap to ask)</p>
            <div class="flex flex-wrap gap-1.5" id="quick-symptom-chips">
              <button type="button" data-symptom="excessive thirst" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Excessive thirst</button>
              <button type="button" data-symptom="frequent urination" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Frequent urination</button>
              <button type="button" data-symptom="unexplained fatigue" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Fatigue</button>
              <button type="button" data-symptom="blurred vision" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Blurred vision</button>
              <button type="button" data-symptom="slow-healing cuts" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Slow-healing cuts</button>
              <button type="button" data-symptom="tingling hands or feet" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Tingling hands/feet</button>
              <button type="button" data-symptom="fever" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Fever</button>
              <button type="button" data-symptom="headache" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Headache</button>
              <button type="button" data-symptom="cough" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Cough &amp; cold</button>
              <button type="button" data-symptom="sore throat" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Sore throat</button>
              <button type="button" data-symptom="stomach pain" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Stomach pain / acidity</button>
              <button type="button" data-symptom="dizziness" class="quick-sym-btn px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-teal-50 hover:border-teal-300 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Dizziness</button>
            </div>
          </div>
        </form>
      </div>

      <!-- Structured Personalized Response -->
      <div id="symptom-response-wrap" class="space-y-4">
        <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
          <div class="flex flex-col sm:flex-row sm:items-start sm:justify-between gap-3 border-b border-slate-100 pb-3">
            <div>
              <p class="text-xs font-semibold uppercase tracking-wider text-slate-500">Personalized Care Overview</p>
              <h3 id="sym-res-title" class="text-lg font-bold text-slate-900 mt-0.5">Headache</h3>
              <p id="sym-res-subtitle" class="text-xs sm:text-sm text-slate-600 mt-1"></p>
            </div>
            <span id="sym-urgency-badge" class="risk-badge-low px-3 py-1 rounded-full text-xs font-bold inline-flex items-center gap-1.5 shrink-0">
              <i id="sym-urgency-icon" data-lucide="info" class="w-3.5 h-3.5"></i>
              <span id="sym-urgency-label">Monitor &amp; Self-Care</span>
            </span>
          </div>

          <!-- Dynamic Red Flag / Personalized Alert -->
          <div id="sym-personalized-note" class="rounded-xl border border-teal-200 bg-teal-50/70 p-3.5 text-xs sm:text-sm text-teal-950 flex items-start gap-2.5">
            <i data-lucide="user-check" class="w-4 h-4 text-teal-700 shrink-0 mt-0.5"></i>
            <p id="sym-personalized-text" class="leading-relaxed"></p>
          </div>

          <!-- 4-Card Core Breakdown -->
          <div class="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div class="rounded-xl border border-slate-200 bg-slate-50/60 p-4 space-y-2">
              <h4 class="text-sm font-bold text-slate-900 flex items-center gap-2">
                <i data-lucide="search" class="w-4 h-4 text-teal-700"></i>
                Why It Happens (Possible Causes)
              </h4>
              <ul id="sym-causes-list" class="list-disc pl-5 space-y-1 text-xs sm:text-sm text-slate-700 leading-relaxed"></ul>
            </div>

            <div class="rounded-xl border border-slate-200 bg-slate-50/60 p-4 space-y-2">
              <h4 class="text-sm font-bold text-slate-900 flex items-center gap-2">
                <i data-lucide="check-square" class="w-4 h-4 text-teal-700"></i>
                How to Take Care (What to Do Now)
              </h4>
              <ul id="sym-care-list" class="list-disc pl-5 space-y-1 text-xs sm:text-sm text-slate-700 leading-relaxed"></ul>
            </div>

            <div class="rounded-xl border border-emerald-200 bg-emerald-50/50 p-4 space-y-2">
              <h4 class="text-sm font-bold text-emerald-950 flex items-center gap-2">
                <i data-lucide="leaf" class="w-4 h-4 text-emerald-700"></i>
                Natural &amp; Home Remedies
              </h4>
              <ul id="sym-remedies-list" class="list-disc pl-5 space-y-1 text-xs sm:text-sm text-emerald-900 leading-relaxed"></ul>
            </div>

            <div class="rounded-xl border border-sky-200 bg-sky-50/50 p-4 space-y-2">
              <h4 class="text-sm font-bold text-sky-950 flex items-center gap-2">
                <i data-lucide="pill" class="w-4 h-4 text-sky-700"></i>
                Medicines Overview (Educational Only)
              </h4>
              <div class="space-y-2 text-xs sm:text-sm text-sky-950 leading-relaxed">
                <div>
                  <p class="font-semibold text-[11px] uppercase tracking-wide text-sky-800">Common OTC Options (ask a pharmacist)</p>
                  <p id="sym-otc-text" class="mt-0.5 text-slate-700"></p>
                </div>
                <div class="pt-1.5 border-t border-sky-200/70">
                  <p class="font-semibold text-[11px] uppercase tracking-wide text-rose-800">Prescription-Only Classes (doctor required)</p>
                  <p id="sym-rx-text" class="mt-0.5 text-slate-700"></p>
                </div>
              </div>
            </div>
          </div>

          <!-- When to Consult a Doctor -->
          <div class="rounded-xl border border-rose-200 bg-rose-50/70 p-4 space-y-2">
            <h4 class="text-sm font-bold text-rose-950 flex items-center gap-2">
              <i data-lucide="alert-octagon" class="w-4 h-4 text-rose-700"></i>
              When to Consult a Doctor Immediately
            </h4>
            <ul id="sym-doctor-list" class="list-disc pl-5 space-y-1 text-xs sm:text-sm text-rose-900 leading-relaxed"></ul>
          </div>

          <!-- Interactive Follow-up Questions -->
          <div class="pt-2 border-t border-slate-100 space-y-2.5">
            <p class="text-xs font-semibold text-slate-600">Follow-up questions:</p>
            <div class="flex flex-wrap gap-2">
              <button type="button" data-followup="sugar" class="followup-btn px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-teal-50 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Should I check my blood sugar?</button>
              <button type="button" data-followup="duration" class="followup-btn px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-teal-50 hover:text-teal-800 text-xs font-medium text-slate-700 transition">What if it lasts longer than 3 days?</button>
              <button type="button" data-followup="safety" class="followup-btn px-3 py-1.5 rounded-lg bg-slate-100 hover:bg-teal-50 hover:text-teal-800 text-xs font-medium text-slate-700 transition">Medicine safety tips?</button>
            </div>
            <div id="followup-answer" class="hidden rounded-xl bg-slate-50 border border-slate-200 p-3 text-xs sm:text-sm text-slate-700 leading-relaxed"></div>
          </div>

          <p class="text-[11px] text-slate-500 pt-1">
            Important: CareLens AI cannot diagnose conditions or issue prescriptions. Never start prescription medicines without a licensed doctor&rsquo;s evaluation, and check allergies or drug interactions with your pharmacist or physician.
          </p>
        </div>
      </div>
    </section>

    <!-- ================= TAB 2: MODEL & RECALL ================= -->
    <section id="tab-metrics" class="hidden space-y-6">
      <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
        <h2 class="text-base sm:text-lg font-semibold text-slate-900">Why Precision &amp; Recall Matter More Than Accuracy</h2>
        <p class="text-sm text-slate-600 mt-1 max-w-3xl leading-relaxed">
          In the public Pima Indians Diabetes dataset (768 records), <strong>65.1%</strong> are non-diabetic and only <strong>34.9%</strong> are diabetic. A naive model that predicts &ldquo;No Diabetes&rdquo; for everyone achieves <strong>64.9% test accuracy</strong> while catching <strong>0%</strong> of sick patients. In healthcare, <strong>missing a sick person (False Negative) is worse than a false alarm (False Positive)</strong>—so screening systems prioritize <strong>Recall</strong>.
        </p>
      </div>

      <!-- KPI Row -->
      <div class="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
          <p class="text-xs font-medium text-slate-500">Public Dataset Size</p>
          <p class="text-2xl font-bold text-slate-900 mt-1 tabular-nums">768</p>
          <p class="text-[11px] text-slate-500 mt-0.5">Pima Indians (NIDDK)</p>
        </div>
        <div class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
          <p class="text-xs font-medium text-slate-500">Positive Class Share</p>
          <p class="text-2xl font-bold text-amber-600 mt-1 tabular-nums">34.9%</p>
          <p class="text-[11px] text-slate-500 mt-0.5">268 diabetic &middot; 500 non-diabetic</p>
        </div>
        <div class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
          <p class="text-xs font-medium text-slate-500">LR Recall @ 0.30 Cutoff</p>
          <p class="text-2xl font-bold text-teal-700 mt-1 tabular-nums">79.6%</p>
          <p class="text-[11px] text-slate-500 mt-0.5">vs 59.7% precision (test set)</p>
        </div>
        <div class="bg-white border border-slate-200 rounded-2xl p-4 shadow-sm">
          <p class="text-xs font-medium text-slate-500">Dummy Baseline Recall</p>
          <p class="text-2xl font-bold text-rose-600 mt-1 tabular-nums">0.0%</p>
          <p class="text-[11px] text-slate-500 mt-0.5">Despite 64.9% accuracy</p>
        </div>
      </div>

      <!-- Charts Grid -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
          <h3 class="text-sm font-semibold text-slate-900">Class Imbalance (768 Total Records)</h3>
          <p class="text-xs text-slate-500 mb-3">Shows why raw accuracy can hide missed diagnoses</p>
          <div class="relative h-64">
            <canvas id="imbalance-chart"></canvas>
          </div>
        </div>

        <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm">
          <h3 class="text-sm font-semibold text-slate-900">Published Model Benchmarks</h3>
          <p class="text-xs text-slate-500 mb-3">Comparing published Pima dataset evaluations</p>
          <div class="relative h-64">
            <canvas id="benchmark-chart"></canvas>
          </div>
        </div>
      </div>

      <!-- Threshold Trade-off & Confusion Matrix Explainer -->
      <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
        <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h3 class="text-sm sm:text-base font-semibold text-slate-900">Screening Threshold Trade-off (Published Test Split: 154 Records)</h3>
            <p class="text-xs text-slate-500">Same Logistic Regression model—only the decision cutoff changed (Source: Pima Diabetes Threshold Study)</p>
          </div>
          <span class="text-[11px] font-semibold px-2.5 py-1 rounded-full bg-teal-50 text-teal-800 border border-teal-200">54 positive test records</span>
        </div>

        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs sm:text-sm border-collapse">
            <thead>
              <tr class="border-b border-slate-200 text-slate-600">
                <th class="py-2.5 pr-4 font-semibold">Decision Rule</th>
                <th class="py-2.5 pr-4 font-semibold">Recall (Caught Sick)</th>
                <th class="py-2.5 pr-4 font-semibold">Precision (True Alarms)</th>
                <th class="py-2.5 font-semibold">Impact on 154 Test Patients</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-100 text-slate-800">
              <tr>
                <td class="py-3 pr-4 font-medium">Always Negative Baseline</td>
                <td class="py-3 pr-4 text-rose-700 font-semibold tabular-nums">0.0%</td>
                <td class="py-3 pr-4 text-slate-500">N/A</td>
                <td class="py-3 text-slate-600">64.9% accuracy, but misses every single diabetic case.</td>
              </tr>
              <tr>
                <td class="py-3 pr-4 font-medium">Default LR Threshold (0.50)</td>
                <td class="py-3 pr-4 tabular-nums">50.0% (27 / 54)</td>
                <td class="py-3 pr-4 tabular-nums">60.0%</td>
                <td class="py-3 text-slate-600">Baseline screening cutoff; misses more positive cases.</td>
              </tr>
              <tr class="bg-teal-50/60">
                <td class="py-3 pr-4 font-semibold text-teal-900">Screening LR Threshold (0.30)</td>
                <td class="py-3 pr-4 text-teal-800 font-bold tabular-nums">79.6% (43 / 54)</td>
                <td class="py-3 pr-4 tabular-nums">59.7%</td>
                <td class="py-3 text-teal-900">Catches <strong>16 more positive cases</strong> with 11 extra false positives.</td>
              </tr>
            </tbody>
          </table>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
          <div class="rounded-xl bg-rose-50 border border-rose-100 p-3.5 text-xs text-rose-900">
            <p class="font-bold mb-1">False Negative (Missed Illness) &mdash; Higher Danger</p>
            <p>The system says &ldquo;Low Risk,&rdquo; but the person actually has diabetes. This delays medical testing and treatment.</p>
          </div>
          <div class="rounded-xl bg-amber-50 border border-amber-100 p-3.5 text-xs text-amber-900">
            <p class="font-bold mb-1">False Positive (False Alarm) &mdash; Lower Danger</p>
            <p>The system says &ldquo;High Risk,&rdquo; so the person visits a doctor for a confirmatory blood test and gets peace of mind.</p>
          </div>
        </div>
      </div>
    </section>

    <!-- ================= TAB 3: SAVED CHECKS ================= -->
    <section id="tab-history" class="hidden space-y-5">
      <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <h2 class="text-base sm:text-lg font-semibold text-slate-900">Saved Local Checks</h2>
          <p class="text-xs sm:text-sm text-slate-500">Stored strictly inside your browser for testing/demo purposes. Nothing is ever sent to a server.</p>
        </div>
        <div class="flex flex-wrap gap-2">
          <button type="button" id="btn-export-csv" class="px-3.5 py-2 rounded-xl bg-teal-700 hover:bg-teal-800 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition">
            <i data-lucide="download" class="w-3.5 h-3.5"></i> Export CSV
          </button>
          <button type="button" id="btn-clear-history" class="px-3.5 py-2 rounded-xl border border-rose-200 bg-rose-50 hover:bg-rose-100 text-rose-800 text-xs font-semibold inline-flex items-center gap-1.5 transition">
            <i data-lucide="trash-2" class="w-3.5 h-3.5"></i> Clear Log
          </button>
        </div>
      </div>

      <div class="bg-white border border-slate-200 rounded-2xl shadow-sm overflow-hidden">
        <div id="history-empty" class="p-10 text-center text-slate-500 text-sm">
          <i data-lucide="clipboard-x" class="w-8 h-8 mx-auto text-slate-300 mb-2"></i>
          <p class="font-medium text-slate-700">No checks saved yet</p>
          <p class="text-xs mt-1">Run an assessment in <strong>Risk Checker</strong> and click <strong>Save to Local Log</strong>.</p>
        </div>
        <div id="history-table-wrap" class="hidden overflow-x-auto">
          <table class="w-full text-left text-xs sm:text-sm border-collapse">
            <thead class="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th class="py-3 px-4 font-semibold">Timestamp</th>
                <th class="py-3 px-4 font-semibold">Age</th>
                <th class="py-3 px-4 font-semibold">Glucose</th>
                <th class="py-3 px-4 font-semibold">BP</th>
                <th class="py-3 px-4 font-semibold">BMI</th>
                <th class="py-3 px-4 font-semibold">Risk Estimate</th>
                <th class="py-3 px-4 font-semibold text-right">Action</th>
              </tr>
            </thead>
            <tbody id="history-tbody" class="divide-y divide-slate-100"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- ================= TAB 4: DATA & DEPLOY ================= -->
    <section id="tab-data" class="hidden space-y-6">
      <!-- Dataset Transparency Table -->
      <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
        <div>
          <h2 class="text-base sm:text-lg font-semibold text-slate-900">Public Dataset Reference: Pima Indians Diabetes (NIDDK)</h2>
          <p class="text-xs sm:text-sm text-slate-600 mt-1">
            Only public benchmark statistics are used (Limitation 02 — zero real patient data). Note: In the original 768-row CSV, physiological measurements like Glucose, Blood Pressure, Skin Thickness, Insulin (374 rows), and BMI contain zero-coded missing entries that require imputation before model training.
          </p>
        </div>

        <div class="overflow-x-auto">
          <table class="w-full text-left text-xs sm:text-sm border-collapse">
            <thead>
              <tr class="border-b border-slate-200 text-slate-600">
                <th class="py-2.5 pr-4 font-semibold">Feature</th>
                <th class="py-2.5 pr-4 font-semibold">Min</th>
                <th class="py-2.5 pr-4 font-semibold">Median</th>
                <th class="py-2.5 pr-4 font-semibold">Mean</th>
                <th class="py-2.5 pr-4 font-semibold">Max</th>
                <th class="py-2.5 font-semibold">Notes</th>
              </tr>
            </thead>
            <tbody class="divide-y divide-slate-100 tabular-nums text-slate-800">
              <tr><td class="py-2.5 pr-4 font-medium">Pregnancies</td><td class="pr-4">0</td><td class="pr-4">3.0</td><td class="pr-4">3.85</td><td class="pr-4">17</td><td class="text-slate-500">0 is valid</td></tr>
              <tr><td class="py-2.5 pr-4 font-medium">Glucose (mg/dL)</td><td class="pr-4">0*</td><td class="pr-4">117.0</td><td class="pr-4">120.90</td><td class="pr-4">199</td><td class="text-slate-500">2h oral glucose tolerance test</td></tr>
              <tr><td class="py-2.5 pr-4 font-medium">Blood Pressure (mm Hg)</td><td class="pr-4">0*</td><td class="pr-4">72.0</td><td class="pr-4">69.11</td><td class="pr-4">122</td><td class="text-slate-500">Diastolic BP</td></tr>
              <tr><td class="py-2.5 pr-4 font-medium">Skin Thickness (mm)</td><td class="pr-4">0*</td><td class="pr-4">23.0</td><td class="pr-4">20.54</td><td class="pr-4">99</td><td class="text-slate-500">Triceps skinfold</td></tr>
              <tr><td class="py-2.5 pr-4 font-medium">Insulin (&micro;U/mL)</td><td class="pr-4">0*</td><td class="pr-4">30.5</td><td class="pr-4">79.80</td><td class="pr-4">846</td><td class="text-slate-500">374 zero-coded missing rows</td></tr>
              <tr><td class="py-2.5 pr-4 font-medium">BMI (kg/m&sup2;)</td><td class="pr-4">0*</td><td class="pr-4">32.0</td><td class="pr-4">31.99</td><td class="pr-4">67.1</td><td class="text-slate-500">Weight / height&sup2;</td></tr>
              <tr><td class="py-2.5 pr-4 font-medium">Diabetes Pedigree (DPF)</td><td class="pr-4">0.078</td><td class="pr-4">0.373</td><td class="pr-4">0.472</td><td class="pr-4">2.42</td><td class="text-slate-500">Family history risk score</td></tr>
              <tr><td class="py-2.5 pr-4 font-medium">Age (years)</td><td class="pr-4">21</td><td class="pr-4">29.0</td><td class="pr-4">33.24</td><td class="pr-4">81</td><td class="text-slate-500">Adult women of Pima heritage</td></tr>
            </tbody>
          </table>
        </div>
        <p class="text-[11px] text-slate-500">*Zero values in physiological columns represent missing data in the original NIDDK dataset, not true readings.</p>

        <div class="rounded-xl bg-amber-50 border border-amber-200 p-3.5 text-xs text-amber-950">
          <strong>Population Limitation:</strong> The Pima Indians Diabetes dataset contains only adult women (aged 21–81) of Pima Indian heritage. Performance on other demographics, genders, or age groups is unknown and may differ substantially.
        </div>
      </div>

      <!-- Deployment Readiness Cards -->
      <div class="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
        <div>
          <h3 class="text-base font-semibold text-slate-900">Ready to Deploy Anywhere (Zero Backend Required)</h3>
          <p class="text-xs sm:text-sm text-slate-600 mt-0.5">This application is packaged as a single self-contained HTML file. Rename it to <code class="bg-slate-100 px-1.5 py-0.5 rounded text-xs">index.html</code> and deploy in under 2 minutes:</p>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div class="rounded-xl border border-slate-200 p-4 bg-slate-50/70">
            <div class="flex items-center gap-2 font-semibold text-sm text-slate-900 mb-1.5">
              <i data-lucide="globe" class="w-4 h-4 text-teal-700"></i> GitHub Pages
            </div>
            <p class="text-xs text-slate-600 leading-relaxed">Push <code class="bg-white px-1 rounded border">index.html</code> to a repository, open <strong>Settings &rarr; Pages</strong>, select the <code class="bg-white px-1 rounded border">main</code> branch, and save.</p>
          </div>
          <div class="rounded-xl border border-slate-200 p-4 bg-slate-50/70">
            <div class="flex items-center gap-2 font-semibold text-sm text-slate-900 mb-1.5">
              <i data-lucide="upload-cloud" class="w-4 h-4 text-teal-700"></i> Netlify Drop
            </div>
            <p class="text-xs text-slate-600 leading-relaxed">Drag and drop the folder containing <code class="bg-white px-1 rounded border">index.html</code> directly onto Netlify Drop for an instant HTTPS link.</p>
          </div>
          <div class="rounded-xl border border-slate-200 p-4 bg-slate-50/70">
            <div class="flex items-center gap-2 font-semibold text-sm text-slate-900 mb-1.5">
              <i data-lucide="terminal" class="w-4 h-4 text-teal-700"></i> Vercel Static
            </div>
            <p class="text-xs text-slate-600 leading-relaxed">Import the repo in Vercel with Framework Preset <strong>Other</strong> and zero build command. Deploys globally on CDN.</p>
          </div>
        </div>
      </div>
    </section>

  </main>

  <!-- Registration / Sign-In / Profile Modal (Local Demo Only) -->
  <div id="auth-modal" class="hidden fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4" role="dialog" aria-modal="true" aria-labelledby="auth-modal-title">
    <div class="bg-white rounded-2xl max-w-md w-full p-5 sm:p-6 shadow-xl space-y-4 max-h-[92vh] overflow-y-auto">
      <div class="flex items-start justify-between gap-2">
        <div>
          <h3 id="auth-modal-title" class="text-base font-bold text-slate-900">Create Demo Account</h3>
          <p class="text-[11px] text-slate-500 mt-0.5">Stored locally in this browser only &mdash; use test details, never real patient records.</p>
        </div>
        <button type="button" id="close-auth-modal" class="text-slate-400 hover:text-slate-700 p-1 rounded-lg">
          <i data-lucide="x" class="w-5 h-5"></i>
        </button>
      </div>

      <!-- Auth Mode Switch -->
      <div id="auth-mode-tabs" class="grid grid-cols-2 rounded-lg bg-slate-100 p-0.5 border border-slate-200 text-xs font-semibold">
        <button type="button" id="auth-tab-register" class="py-1.5 rounded-md bg-white text-slate-900 shadow-sm">Register</button>
        <button type="button" id="auth-tab-login" class="py-1.5 rounded-md text-slate-600 hover:text-slate-900">Sign In</button>
      </div>

      <div id="auth-error-box" class="hidden rounded-xl bg-rose-50 border border-rose-200 p-2.5 text-xs text-rose-700 font-medium"></div>

      <!-- Register Form -->
      <form id="register-form" class="space-y-3" novalidate>
        <div>
          <label for="reg-name" class="block text-xs font-semibold text-slate-700 mb-1">Full Name (demo)</label>
          <input id="reg-name" type="text" placeholder="e.g., Asha Demo" class="field-input text-sm" />
        </div>
        <div>
          <label for="reg-email" class="block text-xs font-semibold text-slate-700 mb-1">Email</label>
          <input id="reg-email" type="email" placeholder="e.g., asha@example.com" class="field-input text-sm" />
        </div>
        <div>
          <label for="reg-password" class="block text-xs font-semibold text-slate-700 mb-1">Password</label>
          <input id="reg-password" type="password" placeholder="At least 6 characters" class="field-input text-sm" />
        </div>
        <div class="grid grid-cols-3 gap-2">
          <div>
            <label for="reg-age" class="block text-xs font-semibold text-slate-700 mb-1">Age</label>
            <input id="reg-age" type="number" step="1" placeholder="18–120" class="field-input text-sm tabular-nums" />
          </div>
          <div>
            <label for="reg-height" class="block text-xs font-semibold text-slate-700 mb-1">Height (cm)</label>
            <input id="reg-height" type="number" step="0.5" placeholder="165" class="field-input text-sm tabular-nums" />
          </div>
          <div>
            <label for="reg-weight" class="block text-xs font-semibold text-slate-700 mb-1">Weight (kg)</label>
            <input id="reg-weight" type="number" step="0.5" placeholder="68" class="field-input text-sm tabular-nums" />
          </div>
        </div>
        <label class="flex items-center gap-2 text-xs text-slate-700 cursor-pointer pt-0.5">
          <input id="reg-family" type="checkbox" class="rounded border-slate-300 text-teal-700" />
          Family history of diabetes (auto-adjusts baseline DPF)
        </label>
        <button type="submit" class="w-full bg-teal-700 hover:bg-teal-800 text-white text-sm font-semibold py-2.5 rounded-xl shadow-sm transition">
          Register &amp; Pre-Fill Health Profile
        </button>
      </form>

      <!-- Login Form -->
      <form id="login-form" class="hidden space-y-3" novalidate>
        <div>
          <label for="login-email" class="block text-xs font-semibold text-slate-700 mb-1">Email</label>
          <input id="login-email" type="email" placeholder="Registered demo email" class="field-input text-sm" />
        </div>
        <div>
          <label for="login-password" class="block text-xs font-semibold text-slate-700 mb-1">Password</label>
          <input id="login-password" type="password" placeholder="Your password" class="field-input text-sm" />
        </div>
        <button type="submit" class="w-full bg-slate-900 hover:bg-slate-800 text-white text-sm font-semibold py-2.5 rounded-xl shadow-sm transition">
          Sign In
        </button>
      </form>

      <!-- Signed-in Profile View -->
      <div id="auth-profile-view" class="hidden space-y-3">
        <div class="rounded-xl bg-teal-50 border border-teal-200 p-3.5 text-xs space-y-1">
          <p class="font-bold text-teal-950 text-sm" id="prof-name">User</p>
          <p class="text-teal-800" id="prof-email">email@example.com</p>
          <p class="text-teal-900 pt-1" id="prof-vitals">Age: -- &middot; BMI: --</p>
        </div>
        <div class="flex gap-2">
          <button type="button" id="btn-apply-profile" class="flex-1 bg-teal-700 hover:bg-teal-800 text-white text-xs font-semibold py-2.5 rounded-xl transition">Apply Profile to Risk Checker</button>
          <button type="button" id="btn-sign-out" class="px-4 py-2.5 rounded-xl border border-rose-200 bg-rose-50 hover:bg-rose-100 text-rose-800 text-xs font-semibold transition">Sign Out</button>
        </div>
      </div>
    </div>
  </div>

  <!-- BMI Calculator Modal (No browser prompt/alert) -->
  <div id="bmi-modal" class="hidden fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4" role="dialog" aria-modal="true" aria-labelledby="bmi-modal-title">
    <div class="bg-white rounded-2xl max-w-sm w-full p-5 shadow-xl space-y-4">
      <div class="flex items-center justify-between">
        <h3 id="bmi-modal-title" class="text-base font-bold text-slate-900">Quick BMI Calculator</h3>
        <button type="button" id="close-bmi-modal" class="text-slate-400 hover:text-slate-700 p-1 rounded-lg">
          <i data-lucide="x" class="w-5 h-5"></i>
        </button>
      </div>
      <div class="space-y-3">
        <div>
          <label for="calc-height" class="block text-xs font-semibold text-slate-700 mb-1">Height (cm)</label>
          <input id="calc-height" type="number" step="0.5" value="170" class="field-input tabular-nums" />
        </div>
        <div>
          <label for="calc-weight" class="block text-xs font-semibold text-slate-700 mb-1">Weight (kg)</label>
          <input id="calc-weight" type="number" step="0.5" value="73" class="field-input tabular-nums" />
        </div>
        <div class="rounded-xl bg-teal-50 border border-teal-100 p-3 flex items-center justify-between">
          <span class="text-xs font-medium text-teal-800">Calculated BMI:</span>
          <span id="calc-bmi-preview" class="text-lg font-bold text-teal-900 tabular-nums">25.3</span>
        </div>
        <p id="calc-bmi-err" class="hidden text-xs text-rose-600 font-medium"></p>
      </div>
      <div class="flex gap-2">
        <button type="button" id="apply-bmi-btn" class="flex-1 bg-teal-700 hover:bg-teal-800 text-white text-sm font-semibold py-2 rounded-xl transition">Use This BMI</button>
        <button type="button" id="cancel-bmi-btn" class="px-4 py-2 rounded-xl border border-slate-300 text-slate-700 text-sm font-medium hover:bg-slate-50 transition">Cancel</button>
      </div>
    </div>
  </div>

  <!-- Clear History Confirm Modal -->
  <div id="clear-modal" class="hidden fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4" role="dialog" aria-modal="true" aria-labelledby="clear-modal-title">
    <div class="bg-white rounded-2xl max-w-sm w-full p-5 shadow-xl space-y-4">
      <div class="flex items-start gap-3">
        <div class="w-9 h-9 rounded-full bg-rose-100 text-rose-700 flex items-center justify-center shrink-0">
          <i data-lucide="alert-triangle" class="w-5 h-5"></i>
        </div>
        <div>
          <h3 id="clear-modal-title" class="text-base font-bold text-slate-900">Clear saved checks?</h3>
          <p class="text-xs text-slate-600 mt-1">This removes all locally saved demo assessments from this browser.</p>
        </div>
      </div>
      <div class="flex justify-end gap-2">
        <button type="button" id="cancel-clear-btn" class="px-4 py-2 rounded-xl border border-slate-300 text-slate-700 text-xs font-semibold hover:bg-slate-50">Cancel</button>
        <button type="button" id="confirm-clear-btn" class="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-semibold">Yes, Clear All</button>
      </div>
    </div>
  </div>

  <!-- In-page Toast Notification -->
  <div id="toast" class="hidden fixed bottom-5 right-5 z-50 bg-slate-900 text-white text-xs sm:text-sm font-medium px-4 py-2.5 rounded-xl shadow-lg flex items-center gap-2 no-print">
    <i data-lucide="check" class="w-4 h-4 text-teal-400"></i>
    <span id="toast-msg">Saved</span>
  </div>

  <footer class="border-t border-slate-200 bg-white mt-auto py-4 px-4 text-center text-[11px] text-slate-500">
    CareLens AI &middot; Built for IGNITE 2026 Problem Statement (AI-Based Healthcare Assistance &amp; Risk Prediction) &middot; Educational risk estimator, not a medical device.
  </footer>

  <script>
    (function () {
      'use strict';

      // ---------- Grounded Feature Metadata (Pima Indians Diabetes 768 rows) ----------
      const FEATURE_META = {
        pregnancies: { label: 'Pregnancies', mean: 3.845, sd: 3.37, coef: 0.123, min: 0, max: 20, unit: '' },
        glucose:     { label: 'Sugar / Glucose', mean: 120.9, sd: 30.5, coef: 1.07, min: 40, max: 450, unit: 'mg/dL' },
        bp:          { label: 'Blood Pressure', mean: 69.11, sd: 12.1, coef: -0.05, min: 35, max: 160, unit: 'mm Hg' },
        skin:        { label: 'Skin Thickness', mean: 20.54, sd: 10.5, coef: 0.04, min: 0, max: 99, unit: 'mm' },
        insulin:     { label: 'Insulin', mean: 79.8, sd: 85.0, coef: -0.06, min: 0, max: 900, unit: 'µU/mL' },
        bmi:         { label: 'BMI', mean: 31.99, sd: 6.9, coef: 0.65, min: 10, max: 70, unit: 'kg/m²' },
        dpf:         { label: 'Family History (DPF)', mean: 0.4719, sd: 0.33, coef: 0.31, min: 0.05, max: 2.50, unit: '' },
        age:         { label: 'Age', mean: 33.24, sd: 11.76, coef: 0.38, min: 18, max: 120, unit: 'yrs' }
      };

      const INTERCEPT = -0.82; // Aligns baseline probability with ~34.9% positive share at dataset mean

      let isFullMode = false;
      let latestAssessment = null;
      let contributionChart = null;
      let imbalanceChart = null;
      let benchmarkChart = null;
      let metricsRendered = false;

      // Safe localStorage helpers
      const STORAGE_KEY = 'carelens_ai_saved_checks_v1';
      function loadSavedChecks() {
        try {
          const raw = localStorage.getItem(STORAGE_KEY);
          return raw ? JSON.parse(raw) : [];
        } catch (e) {
          return [];
        }
      }
      function persistSavedChecks(list) {
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
        } catch (e) {
          // Ignore storage quota/privacy restrictions
        }
      }

      let savedChecks = loadSavedChecks();

      // Toast helper
      let toastTimer = null;
      function showToast(msg) {
        const el = document.getElementById('toast');
        document.getElementById('toast-msg').textContent = msg;
        el.classList.remove('hidden');
        if (toastTimer) clearTimeout(toastTimer);
        toastTimer = setTimeout(() => el.classList.add('hidden'), 2600);
      }

      // ---------- Tab Navigation ----------
      const tabs = ['home', 'checker', 'symptoms', 'metrics', 'history', 'data'];
      function switchTab(target) {
        tabs.forEach(t => {
          document.getElementById('tab-' + t).classList.toggle('hidden', t !== target);
        });
        document.querySelectorAll('.nav-tab').forEach(btn => {
          btn.classList.toggle('active', btn.dataset.tab === target);
        });
        if (target === 'metrics' && !metricsRendered) {
          renderMetricsCharts();
          metricsRendered = true;
        }
        if (target === 'history') {
          renderHistoryTable();
        }
        if (target === 'symptoms') {
          updateSymptomVitalsPill();
        }
      }

      document.querySelectorAll('.nav-tab').forEach(btn => {
        btn.addEventListener('click', () => switchTab(btn.dataset.tab));
      });
      document.querySelectorAll('[data-go-tab]').forEach(btn => {
        btn.addEventListener('click', () => {
          switchTab(btn.dataset.goTab);
          window.scrollTo({ top: 0, behavior: 'smooth' });
        });
      });

      // ---------- Mode Toggle (Simple vs Full Clinical) ----------
      const modeSimpleBtn = document.getElementById('mode-simple');
      const modeFullBtn = document.getElementById('mode-full');
      const fullFields = document.getElementById('full-clinical-fields');

      function setMode(full) {
        isFullMode = full;
        fullFields.classList.toggle('hidden', !full);
        if (full) {
          modeFullBtn.className = 'px-2.5 py-1 rounded-md bg-white text-slate-900 shadow-sm';
          modeSimpleBtn.className = 'px-2.5 py-1 rounded-md text-slate-600 hover:text-slate-900';
        } else {
          modeSimpleBtn.className = 'px-2.5 py-1 rounded-md bg-white text-slate-900 shadow-sm';
          modeFullBtn.className = 'px-2.5 py-1 rounded-md text-slate-600 hover:text-slate-900';
        }
        evaluateAndRender(false);
      }
      modeSimpleBtn.addEventListener('click', () => setMode(false));
      modeFullBtn.addEventListener('click', () => setMode(true));

      // ---------- Validation Helpers (Limitation 04) ----------
      function getNumericInput(id) {
        const val = document.getElementById(id).value.trim();
        if (val === '') return NaN;
        return Number(val);
      }

      function setFieldError(inputId, errId, msg) {
        const input = document.getElementById(inputId);
        const err = document.getElementById(errId);
        if (msg) {
          input.classList.add('invalid');
          err.textContent = msg;
          err.classList.remove('hidden');
        } else {
          input.classList.remove('invalid');
          err.textContent = '';
          err.classList.add('hidden');
        }
      }

      function validateInputs() {
        const errors = [];
        const checks = [
          { key: 'age', id: 'input-age', err: 'err-age', label: 'Age' },
          { key: 'glucose', id: 'input-glucose', err: 'err-glucose', label: 'Sugar Level / Glucose' },
          { key: 'bp', id: 'input-bp', err: 'err-bp', label: 'Blood Pressure' },
          { key: 'bmi', id: 'input-bmi', err: 'err-bmi', label: 'BMI' }
        ];
        if (isFullMode) {
          checks.push(
            { key: 'pregnancies', id: 'input-pregnancies', err: 'err-pregnancies', label: 'Pregnancies' },
            { key: 'dpf', id: 'input-dpf', err: 'err-dpf', label: 'Family History Score (DPF)' },
            { key: 'insulin', id: 'input-insulin', err: 'err-insulin', label: 'Insulin' },
            { key: 'skin', id: 'input-skin', err: 'err-skin', label: 'Skin Thickness' }
          );
        }

        const values = {};
        checks.forEach(c => {
          const meta = FEATURE_META[c.key];
          const num = getNumericInput(c.id);
          if (Number.isNaN(num) || !Number.isFinite(num)) {
            const m = `Enter a valid number between ${meta.min} and ${meta.max}.`;
            setFieldError(c.id, c.err, m);
            errors.push(`${c.label} is required`);
          } else if (num < meta.min || num > meta.max) {
            const m = `Out of range (${num}). Please enter between ${meta.min} and ${meta.max}${meta.unit ? ' ' + meta.unit : ''}.`;
            setFieldError(c.id, c.err, m);
            errors.push(`${c.label} cannot be ${num} (must be ${meta.min}–${meta.max})`);
          } else {
            setFieldError(c.id, c.err, '');
            values[c.key] = num;
          }
        });

        // Validate Systolic BP alongside Diastolic BP
        const sbpNum = getNumericInput('input-sbp');
        const bpNum = values.bp;
        if (Number.isNaN(sbpNum) || !Number.isFinite(sbpNum)) {
          setFieldError('input-sbp', 'err-bp', 'Enter valid Systolic BP (70–260 mm Hg).');
          errors.push('Systolic BP is required');
        } else if (sbpNum < 70 || sbpNum > 260) {
          setFieldError('input-sbp', 'err-bp', `Systolic BP (${sbpNum}) must be between 70 and 260 mm Hg.`);
          errors.push(`Systolic BP cannot be ${sbpNum}`);
        } else if (!Number.isNaN(bpNum) && sbpNum <= bpNum) {
          setFieldError('input-sbp', 'err-bp', `Systolic BP (${sbpNum}) must be higher than Diastolic BP (${bpNum}).`);
          errors.push('Systolic BP must be greater than Diastolic BP');
        } else {
          document.getElementById('input-sbp').classList.remove('invalid');
          values.sbp = sbpNum;
        }
        values.glucoseType = document.getElementById('input-glucose-type').value;

        // Fill defaults for hidden fields when in simple mode
        if (!isFullMode) {
          values.pregnancies = 0;
          values.dpf = 0.37; // dataset median
          values.insulin = 80;
          values.skin = 23;  // dataset median
        }

        const summary = document.getElementById('validation-summary');
        const summaryText = document.getElementById('validation-summary-text');
        if (errors.length > 0) {
          summary.classList.remove('hidden');
          summaryText.textContent = errors.join(' • ');
          return { valid: false, values: null };
        }
        summary.classList.add('hidden');
        summaryText.textContent = '';
        return { valid: true, values };
      }

      // ---------- Logistic Regression Computation ----------
      function sigmoid(z) {
        return 1 / (1 + Math.exp(-z));
      }

      function getSelectedSymptoms() {
        return Array.from(document.querySelectorAll('.symptom-cb:checked')).map(el => ({
          value: el.value,
          label: el.dataset.label
        }));
      }

      function updateGlucoseAdaBadge(val, type) {
        const b = document.getElementById('glucose-ada-badge');
        if (!b || Number.isNaN(val)) return;
        if (val < 70) {
          b.className = 'text-[10px] font-semibold px-1.5 py-0.5 rounded bg-rose-50 text-rose-700 border border-rose-200';
          b.textContent = 'Low (<70)';
        } else if (type === 'fasting') {
          if (val >= 126) {
            b.className = 'text-[10px] font-semibold px-1.5 py-0.5 rounded bg-rose-50 text-rose-700 border border-rose-200';
            b.textContent = 'High (Fasting)';
          } else if (val >= 100) {
            b.className = 'text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200';
            b.textContent = 'Prediabetes Range';
          } else {
            b.className = 'text-[10px] font-semibold px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200';
            b.textContent = 'Normal (Fasting)';
          }
        } else {
          if (val >= 200) {
            b.className = 'text-[10px] font-semibold px-1.5 py-0.5 rounded bg-rose-50 text-rose-700 border border-rose-200';
            b.textContent = 'Very High (2h)';
          } else if (val >= 140) {
            b.className = 'text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200';
            b.textContent = 'Prediabetes Range';
          } else {
            b.className = 'text-[10px] font-semibold px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-200';
            b.textContent = 'Normal (2h)';
          }
        }
      }

      function computeRisk(values, threshold, symptoms) {
        let z = INTERCEPT;
        const contributions = [];
        const gType = values.glucoseType || 'ogtt';
        updateGlucoseAdaBadge(values.glucose, gType);

        // Adjust fasting glucose onto comparable 2h OGTT scale for more accurate Pima-calibrated estimation
        const modelGlucose = gType === 'fasting'
          ? Math.min(450, Math.max(40, values.glucose * 1.38))
          : values.glucose;

        const activeKeys = isFullMode
          ? ['glucose', 'bmi', 'age', 'dpf', 'pregnancies', 'bp', 'insulin', 'skin']
          : ['glucose', 'bmi', 'age', 'bp'];

        ['pregnancies', 'glucose', 'bp', 'skin', 'insulin', 'bmi', 'dpf', 'age'].forEach(k => {
          const meta = FEATURE_META[k];
          const usedVal = k === 'glucose' ? modelGlucose : values[k];
          const zScore = (usedVal - meta.mean) / meta.sd;
          const contrib = meta.coef * zScore;
          z += contrib;
          if (activeKeys.includes(k)) {
            contributions.push({
              key: k,
              label: meta.label,
              value: values[k],
              unit: meta.unit,
              contrib: Number(contrib.toFixed(3))
            });
          }
        });

        // Modest symptom adjustment for triage awareness (transparent & bounded)
        const symptomBoost = Math.min(symptoms.length * 0.14, 0.56);
        z += symptomBoost;
        if (symptoms.length > 0) {
          contributions.push({
            key: 'symptoms',
            label: `Symptoms (${symptoms.length})`,
            value: symptoms.length,
            unit: 'reported',
            contrib: Number(symptomBoost.toFixed(3))
          });
        }

        const prob = sigmoid(z);
        const pct = Math.round(prob * 100);

        // Risk tier based on user-selected screening cutoff
        const mediumCutoff = Math.max(0.15, threshold - 0.14);
        let tier = 'low';
        if (prob >= threshold) {
          tier = 'high';
        } else if (prob >= mediumCutoff) {
          tier = 'medium';
        }

        // Clinical safety override: high 2h/random (>=200), high fasting (>=126), or hypoglycemia (<70)
        const isHighFast = (values.glucoseType === 'fasting' && values.glucose >= 126);
        const isLowGlucose = values.glucose < 70;
        if ((values.glucose >= 200 || isHighFast || isLowGlucose) && tier !== 'high') {
          tier = 'high';
        }

        return { prob, pct, tier, contributions, threshold, mediumCutoff };
      }

      // ---------- Plain-English Explanation Generator (Bonus Tip) ----------
      function buildExplanation(values, result, symptoms) {
        const sortedPos = result.contributions
          .filter(c => c.contrib > 0.08 && c.key !== 'symptoms')
          .sort((a, b) => b.contrib - a.contrib);

        const driverPhrases = sortedPos.slice(0, 3).map(c => {
          if (c.key === 'glucose') return `sugar level (${c.value} mg/dL)`;
          if (c.key === 'bmi') return `BMI (${c.value})`;
          if (c.key === 'age') return `age (${c.value} years)`;
          if (c.key === 'dpf') return `family history score (${c.value})`;
          if (c.key === 'pregnancies') return `pregnancy count (${c.value})`;
          if (c.key === 'bp') return `blood pressure (${c.value} mm Hg)`;
          return `${c.label.toLowerCase()} (${c.value})`;
        });

        const symText = symptoms.length > 0
          ? ` You also reported ${symptoms.slice(0, 3).map(s => s.label).join(', ')}.`
          : '';

        if (result.tier === 'high') {
          if (values.glucose >= 200) {
            return `Your risk is high primarily because your sugar level (${values.glucose} mg/dL) is very elevated.${symText} High risk — please see a doctor for a confirmatory blood test.`;
          }
          const reasons = driverPhrases.length > 0
            ? driverPhrases.join(', ')
            : 'your combined health readings';
          return `Your risk is high because your ${reasons} ${driverPhrases.length === 1 ? 'is' : 'are'} above typical healthy ranges.${symText} High risk — please see a doctor.`;
        }

        if (result.tier === 'medium') {
          const reasons = driverPhrases.length > 0
            ? `moderately elevated ${driverPhrases.join(' and ')}`
            : 'your readings sit near the screening threshold';
          return `Your risk is medium because of ${reasons}.${symText} Consider scheduling a routine glucose screening with a doctor.`;
        }

        return `Your risk is low because your sugar level (${values.glucose} mg/dL), BMI (${values.bmi}), and age (${values.age}) are within lower-risk ranges relative to the screening cutoff.${symText}`;
      }

      // ---------- Render Results & Chart ----------
      function renderContributionChart(contributions) {
        const sorted = [...contributions].sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
        const labels = sorted.map(c => c.label);
        const data = sorted.map(c => c.contrib);
        const bgColors = data.map(v => v >= 0 ? 'rgba(220, 38, 38, 0.78)' : 'rgba(15, 118, 110, 0.78)');

        const ctx = document.getElementById('contribution-chart').getContext('2d');
        if (contributionChart) {
          contributionChart.data.labels = labels;
          contributionChart.data.datasets[0].data = data;
          contributionChart.data.datasets[0].backgroundColor = bgColors;
          contributionChart.update();
          return;
        }

        contributionChart = new Chart(ctx, {
          type: 'bar',
          data: {
            labels,
            datasets: [{
              label: 'Log-odds impact',
              data,
              backgroundColor: bgColors,
              borderRadius: 6,
              barThickness: 18
            }]
          },
          options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
              legend: { display: false },
              tooltip: {
                callbacks: {
                  label: ctx => {
                    const v = ctx.parsed.x;
                    return v >= 0 ? `Raises risk score (+${v.toFixed(2)})` : `Lowers risk score (${v.toFixed(2)})`;
                  }
                }
              }
            },
            scales: {
              x: {
                grid: { color: '#e2e8f0' },
                title: { display: true, text: 'Lower Risk  ←  Baseline  →  Higher Risk', font: { size: 11 }, color: '#64748b' }
              },
              y: {
                grid: { display: false },
                ticks: { font: { size: 11 }, color: '#334155' }
              }
            }
          }
        });
      }

      function evaluateAndRender(scrollOnMobile) {
        const threshold = Number(document.getElementById('input-threshold').value);
        const tMode = threshold <= 0.35 ? 'Screening' : (threshold <= 0.50 ? 'Balanced' : 'Strict');
        document.getElementById('threshold-display').textContent = `${threshold.toFixed(2)} (${tMode})`;
        document.getElementById('result-cutoff-note').textContent = `${Math.round(threshold * 100)}%`;
        document.getElementById('marker-label').textContent = `${Math.round(threshold * 100)}%`;
        document.getElementById('risk-threshold-marker').style.left = `${Math.round(threshold * 100)}%`;
        document.getElementById('marker-label-wrap').style.left = `${Math.round(threshold * 100)}%`;

        const { valid, values } = validateInputs();
        if (!valid) {
          return false;
        }

        const symptoms = getSelectedSymptoms();
        const result = computeRisk(values, threshold, symptoms);
        const explanation = buildExplanation(values, result, symptoms);

        latestAssessment = {
          timestamp: new Date().toLocaleString(),
          age: values.age,
          glucose: values.glucose,
          bp: values.bp,
          bmi: values.bmi,
          pct: result.pct,
          tier: result.tier,
          symptoms: symptoms.length,
          threshold: threshold.toFixed(2)
        };

        // Update Badge, Bar, Prob
        const badge = document.getElementById('risk-badge');
        const label = document.getElementById('risk-label');
        const icon = document.getElementById('risk-icon');
        const bar = document.getElementById('risk-bar');
        const docCard = document.getElementById('doctor-card');
        const docIcon = document.getElementById('doctor-icon');
        const docTitle = document.getElementById('doctor-title');
        const docAdvice = document.getElementById('doctor-advice');

        document.getElementById('risk-prob-text').textContent = `${result.pct}%`;
        bar.style.width = `${Math.max(4, result.pct)}%`;

        if (result.tier === 'high') {
          badge.className = 'risk-badge-high px-3.5 py-1 rounded-full text-sm font-bold inline-flex items-center gap-1.5';
          label.textContent = 'High Risk';
          icon.setAttribute('data-lucide', 'alert-octagon');
          bar.className = 'h-full rounded-full bg-rose-600 transition-all duration-300';
          docCard.className = 'rounded-xl border border-rose-200 bg-rose-50/80 p-3.5 space-y-1.5';
          docIcon.setAttribute('data-lucide', 'stethoscope');
          docIcon.className = 'w-4 h-4 text-rose-700 shrink-0';
          docTitle.className = 'text-sm font-bold text-rose-950';
          docTitle.textContent = 'High risk, please see a doctor';
          docAdvice.className = 'text-xs sm:text-sm text-rose-900 leading-relaxed';
          docAdvice.textContent = 'Please book an appointment with a doctor soon for proper blood testing (such as fasting glucose or HbA1c). Seek urgent medical care if you experience severe symptoms like confusion, vomiting, chest pain, or extreme thirst.';
        } else if (result.tier === 'medium') {
          badge.className = 'risk-badge-medium px-3.5 py-1 rounded-full text-sm font-bold inline-flex items-center gap-1.5';
          label.textContent = 'Medium Risk';
          icon.setAttribute('data-lucide', 'alert-triangle');
          bar.className = 'h-full rounded-full bg-amber-500 transition-all duration-300';
          docCard.className = 'rounded-xl border border-amber-200 bg-amber-50/80 p-3.5 space-y-1.5';
          docIcon.setAttribute('data-lucide', 'calendar-clock');
          docIcon.className = 'w-4 h-4 text-amber-700 shrink-0';
          docTitle.className = 'text-sm font-bold text-amber-950';
          docTitle.textContent = 'Schedule a Routine Checkup';
          docAdvice.className = 'text-xs sm:text-sm text-amber-900 leading-relaxed';
          docAdvice.textContent = 'Your numbers fall in an elevated screening range. Consider discussing these readings and getting a standard lab blood sugar check during your next doctor visit. Remember, this is a risk estimate, not a diagnosis.';
        } else {
          badge.className = 'risk-badge-low px-3.5 py-1 rounded-full text-sm font-bold inline-flex items-center gap-1.5';
          label.textContent = 'Low Risk';
          icon.setAttribute('data-lucide', 'check-circle-2');
          bar.className = 'h-full rounded-full bg-emerald-500 transition-all duration-300';
          docCard.className = 'rounded-xl border border-emerald-200 bg-emerald-50/70 p-3.5 space-y-1.5';
          docIcon.setAttribute('data-lucide', 'calendar-check');
          docIcon.className = 'w-4 h-4 text-emerald-700 shrink-0';
          docTitle.className = 'text-sm font-bold text-emerald-950';
          docTitle.textContent = 'Routine Monitoring Recommended';
          docAdvice.className = 'text-xs sm:text-sm text-emerald-900 leading-relaxed';
          docAdvice.textContent = 'No urgent warning flags detected from these inputs. Continue regular annual checkups, a balanced diet, and physical activity. Remember, this tool is a risk estimate—not a medical diagnosis.';
        }

        document.getElementById('explanation-text').textContent = explanation;
        lucide.createIcons();
        renderContributionChart(result.contributions);

        if (scrollOnMobile && window.innerWidth < 1024) {
          document.getElementById('result-card').scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
        return true;
      }

      // ---------- Events ----------
      document.getElementById('risk-form').addEventListener('submit', e => {
        e.preventDefault();
        if (evaluateAndRender(true)) {
          showToast('Risk estimate updated');
        }
      });

      document.getElementById('input-threshold').addEventListener('input', () => evaluateAndRender(false));
      document.querySelectorAll('.symptom-cb').forEach(cb => {
        cb.addEventListener('change', () => evaluateAndRender(false));
      });

      document.getElementById('btn-reset').addEventListener('click', () => {
        document.getElementById('input-age').value = 32;
        document.getElementById('input-glucose').value = 112;
        document.getElementById('input-bp').value = 72;
        document.getElementById('input-bmi').value = 25.4;
        document.getElementById('input-pregnancies').value = 1;
        document.getElementById('input-dpf').value = 0.37;
        document.getElementById('input-insulin').value = 80;
        document.getElementById('input-skin').value = 23;
        document.getElementById('input-threshold').value = 0.30;
        document.querySelectorAll('.symptom-cb').forEach(cb => { cb.checked = false; });
        evaluateAndRender(false);
        showToast('Inputs reset to baseline');
      });

      // Demo Presets
      const PRESETS = {
        low:    { age: 26, glucose: 94,  bp: 68, bmi: 22.8, pregnancies: 0, dpf: 0.22, insulin: 65,  skin: 18, symptoms: [] },
        medium: { age: 41, glucose: 128, bp: 76, bmi: 29.5, pregnancies: 2, dpf: 0.45, insulin: 110, skin: 26, symptoms: ['fatigue'] },
        high:   { age: 54, glucose: 178, bp: 84, bmi: 34.2, pregnancies: 4, dpf: 0.78, insulin: 190, skin: 34, symptoms: ['thirst', 'urination'] },
        invalid:{ age: 500, glucose: 112, bp: 72, bmi: 25.4, pregnancies: 0, dpf: 0.37, insulin: 80, skin: 23, symptoms: [] }
      };

      document.querySelectorAll('.preset-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const p = PRESETS[btn.dataset.preset];
          document.getElementById('input-age').value = p.age;
          document.getElementById('input-glucose').value = p.glucose;
          document.getElementById('input-bp').value = p.bp;
          document.getElementById('input-bmi').value = p.bmi;
          document.getElementById('input-pregnancies').value = p.pregnancies;
          document.getElementById('input-dpf').value = p.dpf;
          document.getElementById('input-insulin').value = p.insulin;
          document.getElementById('input-skin').value = p.skin;
          document.querySelectorAll('.symptom-cb').forEach(cb => {
            cb.checked = p.symptoms.includes(cb.value);
          });
          const ok = evaluateAndRender(false);
          if (!ok) {
            showToast('Validation caught invalid input (Age 500)');
          } else {
            showToast(`Loaded "${btn.textContent}" preset`);
          }
        });
      });

      document.getElementById('btn-print').addEventListener('click', () => window.print());

      // ---------- BMI Modal ----------
      const bmiModal = document.getElementById('bmi-modal');
      function updateBmiPreview() {
        const h = Number(document.getElementById('calc-height').value);
        const w = Number(document.getElementById('calc-weight').value);
        const err = document.getElementById('calc-bmi-err');
        if (!h || !w || h < 100 || h > 250 || w < 20 || w > 300) {
          err.textContent = 'Enter height (100–250 cm) and weight (20–300 kg).';
          err.classList.remove('hidden');
          document.getElementById('calc-bmi-preview').textContent = '--';
          return null;
        }
        err.classList.add('hidden');
        const bmi = w / ((h / 100) * (h / 100));
        document.getElementById('calc-bmi-preview').textContent = bmi.toFixed(1);
        return bmi;
      }

      document.getElementById('open-bmi-calc').addEventListener('click', () => {
        bmiModal.classList.remove('hidden');
        updateBmiPreview();
      });
      document.getElementById('close-bmi-modal').addEventListener('click', () => bmiModal.classList.add('hidden'));
      document.getElementById('cancel-bmi-btn').addEventListener('click', () => bmiModal.classList.add('hidden'));
      document.getElementById('calc-height').addEventListener('input', updateBmiPreview);
      document.getElementById('calc-weight').addEventListener('input', updateBmiPreview);
      document.getElementById('apply-bmi-btn').addEventListener('click', () => {
        const bmi = updateBmiPreview();
        if (bmi !== null) {
          document.getElementById('input-bmi').value = bmi.toFixed(1);
          bmiModal.classList.add('hidden');
          evaluateAndRender(false);
          showToast(`Applied BMI: ${bmi.toFixed(1)}`);
        }
      });

      // ---------- History / Saved Checks ----------
      function updateHistoryBadge() {
        document.getElementById('history-count-badge').textContent = String(savedChecks.length);
      }

      function renderHistoryTable() {
        const empty = document.getElementById('history-empty');
        const wrap = document.getElementById('history-table-wrap');
        const tbody = document.getElementById('history-tbody');
        updateHistoryBadge();

        if (savedChecks.length === 0) {
          empty.classList.remove('hidden');
          wrap.classList.add('hidden');
          return;
        }
        empty.classList.add('hidden');
        wrap.classList.remove('hidden');
        tbody.innerHTML = savedChecks.map((item, idx) => {
          const badgeCls = item.tier === 'high' ? 'risk-badge-high' : (item.tier === 'medium' ? 'risk-badge-medium' : 'risk-badge-low');
          const tierName = item.tier.charAt(0).toUpperCase() + item.tier.slice(1);
          return `
            <tr class="hover:bg-slate-50">
              <td class="py-3 px-4 text-slate-600 whitespace-nowrap">${item.timestamp}</td>
              <td class="py-3 px-4 tabular-nums">${item.age}</td>
              <td class="py-3 px-4 tabular-nums">${item.glucose} mg/dL</td>
              <td class="py-3 px-4 tabular-nums">${item.bp} mm Hg</td>
              <td class="py-3 px-4 tabular-nums">${item.bmi}</td>
              <td class="py-3 px-4"><span class="${badgeCls} px-2 py-0.5 rounded-full text-xs font-semibold tabular-nums">${tierName} (${item.pct}%)</span></td>
              <td class="py-3 px-4 text-right">
                <button type="button" data-del-idx="${idx}" class="text-slate-400 hover:text-rose-600 p-1 rounded" title="Delete entry">
                  <i data-lucide="x" class="w-4 h-4"></i>
                </button>
              </td>
            </tr>`;
        }).join('');

        tbody.querySelectorAll('[data-del-idx]').forEach(btn => {
          btn.addEventListener('click', () => {
            const idx = Number(btn.dataset.delIdx);
            savedChecks.splice(idx, 1);
            persistSavedChecks(savedChecks);
            renderHistoryTable();
            showToast('Entry deleted');
          });
        });
        lucide.createIcons();
      }

      document.getElementById('btn-save-check').addEventListener('click', () => {
        if (!evaluateAndRender(false) || !latestAssessment) return;
        savedChecks.unshift({ ...latestAssessment });
        persistSavedChecks(savedChecks);
        updateHistoryBadge();
        showToast('Saved to local browser log');
      });

      const clearModal = document.getElementById('clear-modal');
      document.getElementById('btn-clear-history').addEventListener('click', () => {
        if (savedChecks.length === 0) {
          showToast('Log is already empty');
          return;
        }
        clearModal.classList.remove('hidden');
      });
      document.getElementById('cancel-clear-btn').addEventListener('click', () => clearModal.classList.add('hidden'));
      document.getElementById('confirm-clear-btn').addEventListener('click', () => {
        savedChecks = [];
        persistSavedChecks(savedChecks);
        renderHistoryTable();
        clearModal.classList.add('hidden');
        showToast('Local log cleared');
      });

      document.getElementById('btn-export-csv').addEventListener('click', () => {
        if (savedChecks.length === 0) {
          showToast('Save at least one check before exporting');
          return;
        }
        const header = 'Timestamp,Age,Glucose_mg_dL,BP_mmHg,BMI,Risk_Tier,Probability_Pct,Symptoms_Count,Threshold\\n';
        const rows = savedChecks.map(r =>
          `"${r.timestamp}",${r.age},${r.glucose},${r.bp},${r.bmi},${r.tier},${r.pct},${r.symptoms},${r.threshold}`
        ).join('\\n');
        const blob = new Blob([header + rows], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'carelens_demo_checks.csv';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        showToast('CSV downloaded');
      });

      // ---------- Tab 2: Grounded Metrics Charts ----------
      function renderMetricsCharts() {
        const imbCtx = document.getElementById('imbalance-chart').getContext('2d');
        imbalanceChart = new Chart(imbCtx, {
          type: 'doughnut',
          data: {
            labels: ['Non-Diabetic (500 rows)', 'Diabetic (268 rows)'],
            datasets: [{
              data: [500, 268],
              backgroundColor: ['#0f766e', '#f59e0b'],
              borderWidth: 2,
              borderColor: '#ffffff'
            }]
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '62%',
            plugins: {
              legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 12 } } },
              tooltip: {
                callbacks: {
                  label: ctx => `${ctx.label} (${((ctx.parsed / 768) * 100).toFixed(1)}%)`
                }
              }
            }
          }
        });

        const bmCtx = document.getElementById('benchmark-chart').getContext('2d');
        benchmarkChart = new Chart(bmCtx, {
          type: 'bar',
          data: {
            labels: ['Dummy Baseline', 'Logistic Reg. (PharmaSUG)', 'Random Forest (PharmaSUG)', 'Logistic Reg. (Comet)'],
            datasets: [
              {
                label: 'Accuracy (%)',
                data: [64.9, 69.5, 74.7, 78.0],
                backgroundColor: '#0f766e',
                borderRadius: 6
              },
              {
                label: 'AUC × 100 (where reported)',
                data: [50.0, 81.2, 80.9, null],
                backgroundColor: '#38bdf8',
                borderRadius: 6
              }
            ]
          },
          options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
              legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 11 } } }
            },
            scales: {
              y: { beginAtZero: true, max: 100, grid: { color: '#e2e8f0' } },
              x: { grid: { display: false }, ticks: { font: { size: 10 } } }
            }
          }
        });
      }

      // ---------- Personalized Symptom Guide Knowledge Base ----------
      const SYMPTOM_DB = [
        {
          id: 'thirst',
          title: 'Excessive Thirst (Polydipsia)',
          keywords: ['thirst', 'thirsty', 'dry mouth', 'polydipsia', 'drinking water'],
          diabetesRelated: true,
          urgency: 'medium',
          causes: [
            'Elevated blood sugar (the kidneys work harder to flush extra glucose, causing fluid loss).',
            'Dehydration from hot weather, sweating, fever, or low water intake.',
            'High-salt or very spicy meals, or side effects of certain medicines (such as diuretics).'
          ],
          care: [
            'Sip plain water or unsweetened fluids steadily instead of sugary juices or sodas.',
            'Check your blood glucose reading if you have a home glucometer.',
            'Track how often you are urinating and whether thirst wakes you at night.'
          ],
          remedies: [
            'Drink plain cool water or lemon water without sugar.',
            'Include hydrating low-sugar foods like cucumber, celery, or clear broth.',
            'Reduce excess salt and caffeine until symptoms settle.'
          ],
          otc: 'Oral Rehydration Solution (ORS) if thirst is due to heat, diarrhea, or heavy sweating — use low-sugar formulas cautiously if blood sugar is elevated.',
          rx: 'If caused by diabetes or high blood sugar, a doctor may evaluate lab tests (fasting glucose, HbA1c) and prescribe glucose-lowering therapy such as metformin or other diabetes medicines. No medicine should be started without a diagnosis.',
          doctor: [
            'Thirst persists for more than 2–3 days even when drinking enough water.',
            'Paired with frequent urination, unexplained weight loss, or extreme fatigue.',
            'Seek urgent care for nausea, vomiting, fruity-smelling breath, abdominal pain, or confusion.'
          ]
        },
        {
          id: 'urination',
          title: 'Frequent Urination',
          keywords: ['urination', 'urine', 'pee', 'peeing', 'polyuria', 'bathroom', 'bladder'],
          diabetesRelated: true,
          urgency: 'medium',
          causes: [
            'High blood sugar pulling excess water into the urine.',
            'Urinary tract infection (UTI) or bladder irritation.',
            'High caffeine, alcohol, or fluid intake, or certain blood pressure medicines (diuretics).'
          ],
          care: [
            'Keep a simple 24-hour log of how often you pass urine and any burning sensation.',
            'Do not restrict water severely to avoid dehydration.',
            'Ask a clinic for a simple urine test and blood sugar check if it continues.'
          ],
          remedies: [
            'Cut back on tea, coffee, soft drinks, and alcohol, which irritate the bladder.',
            'Maintain good personal hygiene and wear breathable cotton clothing.',
            'Practice calm, regular bathroom timing without holding urine for long stretches.'
          ],
          otc: 'Urinary alkalinizers or pain relievers are sometimes discussed by pharmacists for mild discomfort, though they do not treat infections or high blood sugar.',
          rx: 'For confirmed bacterial UTIs, doctors prescribe targeted antibiotics. If driven by diabetes, physicians manage blood glucose with appropriate prescription therapy.',
          doctor: [
            'Burning or pain while urinating, cloudy/foul-smelling urine, or blood in urine.',
            'Fever, chills, or lower back/flank pain.',
            'Waking up multiple times at night with heavy thirst or rapid weight loss.'
          ]
        },
        {
          id: 'fatigue',
          title: 'Unexplained Fatigue & Low Energy',
          keywords: ['fatigue', 'tired', 'weakness', 'weak', 'exhausted', 'sleepy', 'low energy', 'lethargy'],
          diabetesRelated: true,
          urgency: 'low',
          causes: [
            'Blood sugar swings (when cells cannot absorb glucose efficiently for energy).',
            'Poor sleep quality, dehydration, high stress, or skipping balanced meals.',
            'Iron deficiency anemia, low vitamin B12 or vitamin D, or thyroid imbalance.'
          ],
          care: [
            'Aim for 7–8 hours of regular sleep and drink enough water through the day.',
            'Eat balanced meals combining protein, fiber, and slow-digesting carbs.',
            'Take short light walks and pause heavy exertion until energy improves.'
          ],
          remedies: [
            'Warm ginger or tulsi tea (unsweetened) and steady hydration.',
            'Short morning sunlight exposure for natural circadian rhythm support.',
            'Simple breathing exercises or a 15–20 minute midday rest.'
          ],
          otc: 'Basic multivitamins, vitamin D, or iron supplements should only be taken after confirming need with a pharmacist or blood test (too much iron can be harmful).',
          rx: 'If fatigue stems from anemia, thyroid conditions, or diabetes, doctors prescribe targeted treatment (such as thyroid hormone, high-dose vitamin B12, or diabetes medication) after lab work.',
          doctor: [
            'Fatigue lasts more than 1–2 weeks without a clear sleep or stress reason.',
            'Accompanied by dizziness, shortness of breath, chest discomfort, or fainting.',
            'Combined with excessive thirst, blurred vision, or unexplained weight loss.'
          ]
        },
        {
          id: 'vision',
          title: 'Blurred Vision',
          keywords: ['blur', 'blurred', 'vision', 'eyesight', 'eye', 'fuzzy', 'sight'],
          diabetesRelated: true,
          urgency: 'medium',
          causes: [
            'Blood sugar fluctuations causing temporary fluid shifts inside the eye lens.',
            'Digital eye strain, dry eyes, or outdated glasses prescription.',
            'High blood pressure, migraine aura, or underlying eye conditions (cataract, retinal issues).'
          ],
          care: [
            'Rest your eyes using the 20-20-20 rule (every 20 minutes, look 20 feet away for 20 seconds).',
            'Check your blood glucose and blood pressure if you have monitors at home.',
            'Avoid driving if your vision is unclear.'
          ],
          remedies: [
            'Blink regularly and apply a clean cool compress over closed eyes to ease strain.',
            'Adjust screen brightness and maintain good room lighting.',
            'Stay well hydrated and reduce prolonged late-night screen use.'
          ],
          otc: 'Preservative-free lubricating artificial tear drops may help if blurriness is caused by dryness or eye strain (ask a pharmacist).',
          rx: 'If due to blood sugar or blood pressure issues, a doctor or ophthalmologist manages the underlying condition and may prescribe medicated eye drops or vision correction.',
          doctor: [
            'Sudden blurriness, double vision, dark spots/floaters, or flashes of light.',
            'Eye pain, redness, or severe headache with vision changes.',
            'Any persistent blurriness lasting more than a day or two — seek urgent eye care if sudden.'
          ]
        },
        {
          id: 'healing',
          title: 'Slow-Healing Cuts or Wounds',
          keywords: ['slow', 'heal', 'healing', 'cut', 'wound', 'sore', 'ulcer', 'bruise'],
          diabetesRelated: true,
          urgency: 'medium',
          causes: [
            'High blood sugar slowing circulation and weakening immune repair.',
            'Poor blood flow in the legs or feet, or local bacterial infection.',
            'Nutritional gaps (low protein, vitamin C, or zinc) or smoking.'
          ],
          care: [
            'Keep the wound clean with mild soap and clean running water, and gently pat dry.',
            'Cover with a clean, sterile dressing and change it daily.',
            'Check the area daily for expanding redness, swelling, warmth, or pus.'
          ],
          remedies: [
            'Protect the wound from friction and pressure; avoid soaking feet in hot water.',
            'Support healing with protein-rich foods, leafy greens, and vitamin C-rich fruits.',
            'Keep blood sugar steady and stop smoking if applicable.'
          ],
          otc: 'Plain sterile saline wash, basic antiseptic wipes, and sterile adhesive bandages (avoid harsh undiluted hydrogen peroxide directly on healing tissue).',
          rx: 'If a wound becomes infected or shows no improvement, a doctor may prescribe topical or oral antibiotics and perform a blood sugar / circulation evaluation.',
          doctor: [
            'Spreading redness, warmth, throbbing pain, pus, or foul odor.',
            'A foot wound or cut that is not starting to close after 5–7 days.',
            'Fever, chills, or red streaks moving up the limb.'
          ]
        },
        {
          id: 'tingling',
          title: 'Tingling or Numbness in Hands / Feet',
          keywords: ['tingle', 'tingling', 'numb', 'numbness', 'pins', 'needles', 'neuropathy', 'foot', 'feet', 'hands'],
          diabetesRelated: true,
          urgency: 'medium',
          causes: [
            'Elevated blood sugar irritating small nerve endings over time (peripheral neuropathy).',
            'Vitamin B12 deficiency or pinched nerve (carpal tunnel or neck/back strain).',
            'Temporary reduced circulation from sitting or sleeping in one position.'
          ],
          care: [
            'Change posture gently and inspect feet/hands daily for unnoticed cuts or blisters.',
            'Wear comfortable, well-fitted footwear to protect numb areas.',
            'Ask a doctor about blood sugar and vitamin B12 testing if tingling keeps returning.'
          ],
          remedies: [
            'Gentle stretching and light walking to support blood circulation.',
            'Warm (never hot) soak or gentle massage if no open sores exist.',
            'Balanced nutrition with B-vitamin sources (eggs, dairy, fortified grains, legumes).'
          ],
          otc: 'Vitamin B12 or B-complex supplements are sometimes recommended after a lab check confirms deficiency.',
          rx: 'For persistent nerve discomfort, physicians may prescribe specific nerve-pain medicines or targeted vitamin B12 therapy alongside blood sugar control.',
          doctor: [
            'Sudden numbness or weakness on ONE side of the face, arm, or leg (emergency warning sign!).',
            'Tingling that spreads upward or interferes with balance and walking.',
            'Numbness accompanied by a foot sore, infection, or loss of bladder control.'
          ]
        },
        {
          id: 'fever',
          title: 'Fever',
          keywords: ['fever', 'temperature', 'hot', 'chills', 'pyrexia', 'shivering'],
          diabetesRelated: false,
          urgency: 'low',
          causes: [
            'Common viral infections (cold, flu, seasonal viral fever) or bacterial infections.',
            'Heat exhaustion, mild dehydration, or recent vaccination reaction.',
            'Inflammatory conditions or urinary/respiratory infections.'
          ],
          care: [
            'Rest comfortably and drink plenty of fluids (water, ORS, clear soups).',
            'Wear light, breathable clothing and monitor your temperature every 4–6 hours.',
            'If you have diabetes, check blood sugar more often since illness can raise glucose.'
          ],
          remedies: [
            'Lukewarm sponge bath (avoid ice-cold water) to stay comfortable.',
            'Warm herbal tea with ginger or tulsi and plenty of clear broth.',
            'Keep room ventilated and rest without forcing heavy physical work.'
          ],
          otc: 'Paracetamol (acetaminophen) or ibuprofen are commonly used OTC options for fever comfort — check dosing, allergies, liver/kidney history, and stomach safety with a pharmacist first.',
          rx: 'Viral fevers usually do not need antibiotics. If a doctor suspects a bacterial infection (like typhoid, UTI, or pneumonia), they may prescribe targeted antibiotics or antimalarial/antiviral medicines after testing.',
          doctor: [
            'Fever stays above 102°F (38.9°C) or lasts more than 3 days.',
            'Stiff neck, severe headache, confusion, rash, or difficulty breathing.',
            'Persistent vomiting, inability to keep fluids down, or chest pain.'
          ]
        },
        {
          id: 'headache',
          title: 'Headache',
          keywords: ['headache', 'head ache', 'head pain', 'migraine', 'throbbing head'],
          diabetesRelated: false,
          urgency: 'low',
          causes: [
            'Tension, eye strain from screens, poor sleep, or emotional stress.',
            'Dehydration, skipped meals, or sudden caffeine withdrawal.',
            'Blood sugar swings, elevated blood pressure, sinus congestion, or migraine.'
          ],
          care: [
            'Drink 1–2 glasses of water and rest in a quiet, dimly lit room.',
            'Take a break from phone/computer screens and gently relax neck/shoulder muscles.',
            'Eat a light balanced snack if you skipped a meal.'
          ],
          remedies: [
            'Cool wet cloth on the forehead (or warm compress on neck muscles for tension).',
            'Gentle temple massage or peppermint oil diluted on the temples (avoid eyes).',
            'Slow deep breathing and steady hydration.'
          ],
          otc: 'Paracetamol (acetaminophen) or ibuprofen may be discussed with a pharmacist for occasional mild-to-moderate headaches, avoiding overuse.',
          rx: 'For frequent migraines or cluster headaches, doctors may prescribe specific treatments (such as triptans or preventive medicines) after diagnosing the headache type.',
          doctor: [
            'Sudden, worst-ever "thunderclap" headache.',
            'Headache with fever, stiff neck, confusion, blurred vision, weakness, or after a head injury.',
            'Headaches that keep waking you up or happen several times a week.'
          ]
        },
        {
          id: 'cough',
          title: 'Cough & Cold',
          keywords: ['cough', 'cold', 'sneezing', 'runny nose', 'congestion', 'phlegm', 'mucus', 'flu'],
          diabetesRelated: false,
          urgency: 'low',
          causes: [
            'Common viral upper respiratory infection (rhinovirus, flu, seasonal viruses).',
            'Allergies, dust, smoke, or polluted air irritating the airways.',
            'Post-nasal drip, acid reflux, or chest infection.'
          ],
          care: [
            'Drink warm liquids regularly to soothe the throat and thin mucus.',
            'Rest well and avoid cold air, smoke, or strong chemical sprays.',
            'Wash hands often and cover coughs to protect family members.'
          ],
          remedies: [
            'Warm water with honey and ginger (avoid honey in children under 1 year; limit honey if blood sugar is high).',
            'Steam inhalation with plain warm water for nasal congestion.',
            'Warm saltwater gargle twice a day.'
          ],
          otc: 'Saline nasal spray, simple lozenges, or age-appropriate cough/cold syrups from a pharmacist (be cautious with decongestants if you have high blood pressure or diabetes).',
          rx: 'If a doctor detects asthma, bacterial sinusitis, or pneumonia, they may prescribe inhalers, antibiotics, or targeted allergy/respiratory medications.',
          doctor: [
            'Shortness of breath, wheezing, chest tightness, or bluish lips.',
            'Cough lasting more than 2–3 weeks, or coughing up blood.',
            'High fever or worsening symptoms after 5–7 days.'
          ]
        },
        {
          id: 'sore_throat',
          title: 'Sore Throat',
          keywords: ['sore throat', 'throat', 'throat pain', 'swallow', 'tonsils', 'scratchy throat'],
          diabetesRelated: false,
          urgency: 'low',
          causes: [
            'Viral cold or flu (most common cause).',
            'Dry indoor air, mouth breathing, voice strain, or acid reflux.',
            'Bacterial throat infection (such as strep throat).'
          ],
          care: [
            'Sip warm fluids and speak softly to rest your vocal cords.',
            'Keep indoor air comfortable and stay away from cigarette smoke.',
            'Use soft, soothing foods like warm soup or khichdi.'
          ],
          remedies: [
            'Gargle with half a teaspoon of salt in a glass of warm water 2–3 times daily.',
            'Warm chamomile, ginger, or turmeric milk/water (unsweetened if watching glucose).',
            'Plain warm water steam to relieve throat dryness.'
          ],
          otc: 'Throat lozenges, soothing sprays, or paracetamol/ibuprofen for pain relief after checking with a pharmacist.',
          rx: 'Only a confirmed bacterial infection (like strep throat) requires antibiotics prescribed by a doctor.',
          doctor: [
            'Difficulty swallowing fluids, drooling, or trouble breathing.',
            'High fever, swollen neck glands, or white patches on the tonsils.',
            'Pain lasting longer than 5–7 days.'
          ]
        },
        {
          id: 'stomach',
          title: 'Stomach Pain / Acidity',
          keywords: ['stomach', 'acidity', 'gas', 'indigestion', 'heartburn', 'gastric', 'abdomen', 'belly', 'nausea'],
          diabetesRelated: false,
          urgency: 'low',
          causes: [
            'Acid reflux, gas, spicy/oily meals, or eating too quickly.',
            'Mild stomach infection (gastroenteritis) or food intolerance.',
            'Medication irritation (such as NSAID painkillers on an empty stomach), ulcers, or gallbladder issues.'
          ],
          care: [
            'Eat smaller, bland meals (banana, rice, toast, yogurt) and avoid lying down for 2–3 hours after eating.',
            'Avoid spicy, fried, very sour foods, and excess caffeine temporarily.',
            'Sip clean water steadily in small amounts.'
          ],
          remedies: [
            'Warm water or mild ginger / fennel (saunf) tea after meals.',
            'Short gentle walk after eating to aid digestion.',
            'Elevate your head slightly while sleeping if nighttime acid reflux occurs.'
          ],
          otc: 'Antacids (for fast heartburn relief) or basic acid-reducing tablets can be discussed with a pharmacist.',
          rx: 'For recurring ulcers, GERD, or persistent abdominal infections, doctors may prescribe PPIs (like omeprazole/pantoprazole), antiemetics, or targeted antimicrobials.',
          doctor: [
            'Severe, sharp, or worsening pain (especially lower right abdomen).',
            'Blood in vomit or black/tarry stools, or persistent high fever.',
            'Unable to keep liquids down for over 24 hours, or pain with chest pressure.'
          ]
        },
        {
          id: 'dizziness',
          title: 'Dizziness or Lightheadedness',
          keywords: ['dizzy', 'dizziness', 'lightheaded', 'vertigo', 'spinning', 'faint', 'giddy'],
          diabetesRelated: true,
          urgency: 'medium',
          causes: [
            'Low blood sugar (hypoglycemia) or sudden blood pressure drop when standing up.',
            'Dehydration, overheating, or skipped meals.',
            'Inner ear imbalance (vertigo), anemia, or medication side effects.'
          ],
          care: [
            'Sit or lie down immediately so you do not fall or hit your head.',
            'Drink water slowly and rise gradually from bed or chairs.',
            'Check your blood sugar and blood pressure right away if monitors are available.'
          ],
          remedies: [
            'Hydrate with cool water or low-sugar ORS if dehydrated.',
            'Keep eyes fixed on a still point if experiencing mild spinning.',
            'Avoid driving, climbing stairs, or operating machinery until steady.'
          ],
          otc: 'There is no single safe OTC fix without knowing the cause; ask a pharmacist before taking motion-sickness or allergy medicines.',
          rx: 'Doctors treat the exact trigger — such as vestibular suppressants for diagnosed vertigo, adjusting blood pressure meds, or managing blood sugar / anemia.',
          doctor: [
            'Fainting, chest pain, shortness of breath, slurred speech, or sudden weakness (seek emergency care!).',
            'Severe headache, double vision, or inability to walk straight.',
            'Repeated dizzy episodes over several days.'
          ]
        }
      ];

      function buildFallbackSymptom(query) {
        const clean = query.trim() || 'your symptom';
        return {
          id: 'general',
          title: `General Guidance for "${clean}"`,
          keywords: [],
          diabetesRelated: false,
          urgency: 'low',
          causes: [
            'Common viral illnesses, mild strain, dehydration, stress, or sleep loss.',
            'Underlying metabolic factors (such as blood sugar swings, blood pressure changes, or nutrient deficiencies).',
            'Possible medication side effects, allergies, or a localized infection that needs a doctor&rsquo;s exam.'
          ],
          care: [
            'Rest comfortably, stay hydrated, and avoid pushing through severe discomfort.',
            'Note when the symptom started, what makes it better or worse, and any other symptoms (fever, pain, thirst).',
            'Check basic vitals (temperature, blood pressure, or blood sugar) if you have home monitors.'
          ],
          remedies: [
            'Drink plenty of clean water and eat light, balanced, home-cooked meals.',
            'Get adequate sleep and avoid alcohol, tobacco, and excess caffeine until you feel better.',
            'Use gentle comfort measures (warm or cool compress as appropriate for the area).'
          ],
          otc: 'Ask a licensed pharmacist before choosing any OTC medicine so it safely matches your symptoms, age, and health conditions.',
          rx: 'Specific prescription medicines depend on a confirmed diagnosis from a doctor. Never self-medicate with leftover antibiotics or someone else&rsquo;s prescription.',
          doctor: [
            'The symptom worsens quickly, feels severe, or persists beyond 3–5 days.',
            'New warning signs appear such as high fever, trouble breathing, chest pain, fainting, confusion, or severe bleeding.',
            'You already live with diabetes, heart disease, pregnancy, or high blood pressure and notice unusual changes.'
          ]
        };
      }

      function matchSymptomEntry(query) {
        const q = (query || '').toLowerCase().trim();
        if (!q) return SYMPTOM_DB.find(e => e.id === 'headache');
        for (const entry of SYMPTOM_DB) {
          if (entry.title.toLowerCase().includes(q)) return entry;
          if (entry.keywords.some(kw => q.includes(kw))) return entry;
        }
        return buildFallbackSymptom(query);
      }

      function updateSymptomVitalsPill() {
        const age = document.getElementById('input-age').value || '--';
        const glu = document.getElementById('input-glucose').value || '--';
        const bp = document.getElementById('input-bp').value || '--';
        document.getElementById('symptom-vitals-text').textContent =
          `Using vitals: Age ${age} · Glucose ${glu} · BP ${bp}`;
      }

      function renderSymptomResponse() {
        updateSymptomVitalsPill();
        const query = document.getElementById('symptom-query').value.trim() || 'headache';
        const duration = document.getElementById('symptom-duration').value;
        const severity = document.getElementById('symptom-severity').value;
        const entry = matchSymptomEntry(query);

        const age = Number(document.getElementById('input-age').value) || 32;
        const glucose = Number(document.getElementById('input-glucose').value) || 112;
        const bp = Number(document.getElementById('input-bp').value) || 72;
        const bmi = Number(document.getElementById('input-bmi').value) || 25.4;

        const durLabels = { lt1: 'under 1 day', '1to3': '1–3 days', '4to7': '4–7 days', gt7: 'more than 1 week' };
        const sevLabels = { mild: 'mild', moderate: 'moderate', severe: 'severe' };

        // Compute personalized urgency
        let urgency = entry.urgency;
        if (severity === 'severe') urgency = 'high';
        else if ((duration === 'gt7' || duration === '4to7') && urgency === 'low') urgency = 'medium';
        if (entry.diabetesRelated && glucose >= 180) urgency = 'high';
        if (bp >= 95 && (entry.id === 'headache' || entry.id === 'dizziness' || entry.id === 'vision')) urgency = 'high';

        document.getElementById('sym-res-title').textContent = entry.title;
        document.getElementById('sym-res-subtitle').textContent =
          `Tailored for ${sevLabels[severity]} symptoms lasting ${durLabels[duration]} (Educational overview — not a medical diagnosis).`;

        const badge = document.getElementById('sym-urgency-badge');
        const uIcon = document.getElementById('sym-urgency-icon');
        const uLabel = document.getElementById('sym-urgency-label');
        if (urgency === 'high') {
          badge.className = 'risk-badge-high px-3 py-1 rounded-full text-xs font-bold inline-flex items-center gap-1.5 shrink-0';
          uIcon.setAttribute('data-lucide', 'alert-octagon');
          uLabel.textContent = 'See a Doctor Promptly';
        } else if (urgency === 'medium') {
          badge.className = 'risk-badge-medium px-3 py-1 rounded-full text-xs font-bold inline-flex items-center gap-1.5 shrink-0';
          uIcon.setAttribute('data-lucide', 'calendar-clock');
          uLabel.textContent = 'Book a Doctor Visit';
        } else {
          badge.className = 'risk-badge-low px-3 py-1 rounded-full text-xs font-bold inline-flex items-center gap-1.5 shrink-0';
          uIcon.setAttribute('data-lucide', 'info');
          uLabel.textContent = 'Monitor & Self-Care';
        }

        // Personalized vitals note
        const notes = [];
        if (glucose >= 140 && entry.diabetesRelated) {
          notes.push(`Your entered glucose (${glucose} mg/dL) is above typical ranges, so ${entry.title.toLowerCase()} could be linked to elevated blood sugar — please check with a doctor.`);
        } else if (glucose >= 180) {
          notes.push(`Your entered glucose (${glucose} mg/dL) is high — illnesses and symptoms can push blood sugar even higher, so monitor closely.`);
        }
        if (bp >= 90) {
          notes.push(`Your entered diastolic BP (${bp} mm Hg) is elevated; avoid self-medicating with decongestants or NSAIDs without asking a doctor or pharmacist.`);
        }
        if (age >= 60) {
          notes.push(`At age ${age}, persistent or worsening symptoms warrant checking in with a doctor earlier than usual.`);
        }
        if (bmi >= 30 && entry.diabetesRelated) {
          notes.push(`With a BMI of ${bmi}, routine diabetes screening (fasting glucose / HbA1c) is especially worthwhile.`);
        }
        if (severity === 'severe') {
          notes.push('Because you marked this symptom as severe, please prioritize seeing a doctor or urgent care rather than relying on home remedies alone.');
        } else if (duration === 'gt7') {
          notes.push('Because this has lasted more than a week, scheduling a proper checkup is recommended.');
        }
        if (notes.length === 0) {
          notes.push(`Based on your entered vitals (Age ${age}, Glucose ${glucose} mg/dL, BP ${bp} mm Hg, BMI ${bmi}), there are no immediate vital-sign red flags — still monitor carefully and consult a doctor if symptoms worsen.`);
        }

        const pBox = document.getElementById('sym-personalized-note');
        pBox.className = urgency === 'high'
          ? 'rounded-xl border border-rose-200 bg-rose-50/80 p-3.5 text-xs sm:text-sm text-rose-950 flex items-start gap-2.5'
          : 'rounded-xl border border-teal-200 bg-teal-50/70 p-3.5 text-xs sm:text-sm text-teal-950 flex items-start gap-2.5';
        document.getElementById('sym-personalized-text').textContent = notes.join(' ');

        const renderList = (id, items) => {
          document.getElementById(id).innerHTML = items.map(i => `<li>${i}</li>`).join('');
        };
        renderList('sym-causes-list', entry.causes);
        renderList('sym-care-list', entry.care);
        renderList('sym-remedies-list', entry.remedies);
        renderList('sym-doctor-list', entry.doctor);

        document.getElementById('sym-otc-text').textContent = entry.otc;
        document.getElementById('sym-rx-text').textContent = entry.rx;

        document.getElementById('followup-answer').classList.add('hidden');
        lucide.createIcons();
      }

      document.getElementById('symptom-form').addEventListener('submit', e => {
        e.preventDefault();
        renderSymptomResponse();
        showToast('Personalized symptom guide updated');
      });
      document.getElementById('symptom-duration').addEventListener('change', renderSymptomResponse);
      document.getElementById('symptom-severity').addEventListener('change', renderSymptomResponse);

      document.querySelectorAll('.quick-sym-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          document.getElementById('symptom-query').value = btn.dataset.symptom;
          renderSymptomResponse();
          showToast(`Showing care guide for ${btn.textContent}`);
        });
      });

      document.querySelectorAll('.followup-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const box = document.getElementById('followup-answer');
          const key = btn.dataset.followup;
          const glu = Number(document.getElementById('input-glucose').value) || 112;
          const curSym = document.getElementById('sym-res-title').textContent;
          if (key === 'sugar') {
            box.textContent = `Yes — if you have a glucometer or recent lab access, checking your blood sugar is very helpful, especially when your entered glucose is ${glu} mg/dL or you experience thirst, fatigue, blurred vision, or frequent urination.`;
          } else if (key === 'duration') {
            box.textContent = `If ${curSym.toLowerCase()} continues beyond 3 days without improving (or starts getting worse), book an appointment with a doctor for a physical checkup and basic tests rather than repeating home remedies.`;
          } else {
            box.textContent = 'Always read active-ingredient labels so you do not double up on the same medicine (like paracetamol). If you have diabetes, high blood pressure, kidney/liver issues, or are pregnant, ask a pharmacist or doctor before taking any OTC or herbal remedy.';
          }
          box.classList.remove('hidden');
        });
      });

      document.getElementById('btn-open-symptom-guide').addEventListener('click', () => {
        const selected = getSelectedSymptoms();
        if (selected.length > 0) {
          document.getElementById('symptom-query').value = selected[0].label;
        }
        switchTab('symptoms');
        renderSymptomResponse();
      });

      // ---------- Local Demo Registration & Profile Auth ----------
      const USERS_KEY = 'carelens_demo_users_v1';
      const SESSION_KEY = 'carelens_demo_session_v1';
      let currentUser = null;

      function readUsers() {
        try { return JSON.parse(localStorage.getItem(USERS_KEY) || '[]'); } catch (e) { return []; }
      }
      function writeUsers(list) {
        try { localStorage.setItem(USERS_KEY, JSON.stringify(list)); } catch (e) {}
      }
      function readSession() {
        try { return JSON.parse(localStorage.getItem(SESSION_KEY) || 'null'); } catch (e) { return null; }
      }
      function writeSession(user) {
        try {
          if (user) localStorage.setItem(SESSION_KEY, JSON.stringify(user));
          else localStorage.removeItem(SESSION_KEY);
        } catch (e) {}
      }
      function simpleHash(str) {
        let h = 5381;
        for (let i = 0; i < str.length; i++) h = ((h << 5) + h) + str.charCodeAt(i);
        return 'demo_' + Math.abs(h).toString(16);
      }

      const authModal = document.getElementById('auth-modal');
      const authErrBox = document.getElementById('auth-error-box');
      const regForm = document.getElementById('register-form');
      const loginForm = document.getElementById('login-form');
      const profView = document.getElementById('auth-profile-view');
      const authTabs = document.getElementById('auth-mode-tabs');

      function showAuthError(msg) {
        if (!msg) { authErrBox.classList.add('hidden'); authErrBox.textContent = ''; return; }
        authErrBox.textContent = msg;
        authErrBox.classList.remove('hidden');
      }

      function updateAuthUI() {
        const label = document.getElementById('auth-btn-label');
        if (currentUser) {
          const first = (currentUser.name || 'User').split(' ')[0];
          label.textContent = first;
          document.getElementById('auth-modal-title').textContent = 'Your Demo Profile';
          authTabs.classList.add('hidden');
          regForm.classList.add('hidden');
          loginForm.classList.add('hidden');
          profView.classList.remove('hidden');
          document.getElementById('prof-name').textContent = currentUser.name;
          document.getElementById('prof-email').textContent = currentUser.email;
          document.getElementById('prof-vitals').textContent =
            `Age: ${currentUser.age} · BMI: ${currentUser.bmi} · Family History: ${currentUser.familyHistory ? 'Yes' : 'No'}`;
        } else {
          label.textContent = 'Register';
          document.getElementById('auth-modal-title').textContent = 'Create Demo Account';
          authTabs.classList.remove('hidden');
          profView.classList.add('hidden');
        }
      }

      function applyUserProfileToChecker(user) {
        if (!user) return;
        document.getElementById('input-age').value = user.age;
        document.getElementById('input-bmi').value = user.bmi;
        document.getElementById('input-dpf').value = user.familyHistory ? 0.72 : 0.37;
        evaluateAndRender(false);
        updateSymptomVitalsPill();
      }

      function setAuthTab(mode) {
        showAuthError('');
        const isReg = mode === 'register';
        regForm.classList.toggle('hidden', !isReg);
        loginForm.classList.toggle('hidden', isReg);
        document.getElementById('auth-tab-register').className = isReg
          ? 'py-1.5 rounded-md bg-white text-slate-900 shadow-sm'
          : 'py-1.5 rounded-md text-slate-600 hover:text-slate-900';
        document.getElementById('auth-tab-login').className = !isReg
          ? 'py-1.5 rounded-md bg-white text-slate-900 shadow-sm'
          : 'py-1.5 rounded-md text-slate-600 hover:text-slate-900';
        document.getElementById('auth-modal-title').textContent = isReg ? 'Create Demo Account' : 'Sign In (Demo)';
      }

      document.getElementById('btn-auth-open').addEventListener('click', () => {
        showAuthError('');
        updateAuthUI();
        if (!currentUser) setAuthTab('register');
        authModal.classList.remove('hidden');
        lucide.createIcons();
      });
      document.getElementById('close-auth-modal').addEventListener('click', () => authModal.classList.add('hidden'));
      document.getElementById('auth-tab-register').addEventListener('click', () => setAuthTab('register'));
      document.getElementById('auth-tab-login').addEventListener('click', () => setAuthTab('login'));

      regForm.addEventListener('submit', e => {
        e.preventDefault();
        const name = document.getElementById('reg-name').value.trim();
        const email = document.getElementById('reg-email').value.trim().toLowerCase();
        const pass = document.getElementById('reg-password').value;
        const age = Number(document.getElementById('reg-age').value);
        const h = Number(document.getElementById('reg-height').value);
        const w = Number(document.getElementById('reg-weight').value);
        const familyHistory = document.getElementById('reg-family').checked;

        if (name.length < 2) return showAuthError('Please enter your name (at least 2 characters).');
        if (!/^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$/.test(email)) return showAuthError('Please enter a valid email address.');
        if (pass.length < 6) return showAuthError('Password must be at least 6 characters.');
        if (!age || age < 18 || age > 120) return showAuthError('Age must be between 18 and 120 years.');
        if (!h || h < 100 || h > 250 || !w || w < 20 || w > 300) return showAuthError('Enter valid height (100–250 cm) and weight (20–300 kg).');

        const users = readUsers();
        if (users.some(u => u.email === email)) return showAuthError('This email is already registered locally. Try Sign In.');

        const bmi = Number((w / ((h / 100) * (h / 100))).toFixed(1));
        const user = { name, email, passHash: simpleHash(pass), age, height: h, weight: w, bmi, familyHistory };
        users.push(user);
        writeUsers(users);
        currentUser = { name, email, age, bmi, familyHistory };
        writeSession(currentUser);
        updateAuthUI();
        applyUserProfileToChecker(currentUser);
        authModal.classList.add('hidden');
        showToast(`Welcome, ${name.split(' ')[0]}! Profile applied.`);
      });

      loginForm.addEventListener('submit', e => {
        e.preventDefault();
        const email = document.getElementById('login-email').value.trim().toLowerCase();
        const pass = document.getElementById('login-password').value;
        const users = readUsers();
        const found = users.find(u => u.email === email && u.passHash === simpleHash(pass));
        if (!found) return showAuthError('No matching demo account found in this browser.');
        currentUser = { name: found.name, email: found.email, age: found.age, bmi: found.bmi, familyHistory: found.familyHistory };
        writeSession(currentUser);
        updateAuthUI();
        applyUserProfileToChecker(currentUser);
        authModal.classList.add('hidden');
        showToast(`Signed in as ${found.name.split(' ')[0]}`);
      });

      document.getElementById('btn-apply-profile').addEventListener('click', () => {
        applyUserProfileToChecker(currentUser);
        authModal.classList.add('hidden');
        switchTab('checker');
        showToast('Profile vitals applied to Risk Checker');
      });

      document.getElementById('btn-sign-out').addEventListener('click', () => {
        currentUser = null;
        writeSession(null);
        updateAuthUI();
        setAuthTab('login');
        showToast('Signed out');
      });

      document.getElementById('input-glucose-type').addEventListener('change', () => evaluateAndRender(false));

      currentUser = readSession();
      updateAuthUI();

      // ---------- Initial Boot ----------
      updateHistoryBadge();
      evaluateAndRender(false);
      document.getElementById('symptom-query').value = 'headache';
      renderSymptomResponse();
      lucide.createIcons();
    })();
  </script>
</body>
</html>
"""

if __name__ == "__main__":
    print("Starting CareLens AI on http://127.0.0.1:5000 ...")
    app.run(debug=True, host="127.0.0.1", port=5000)
