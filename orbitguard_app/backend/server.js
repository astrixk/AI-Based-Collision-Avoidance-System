/**
 * OrbitGuard — Node.js Backend  (FIXED)
 * =======================================
 * Key changes vs original:
 *   1. /api/analyze/:noradId now starts a background job on the Python API
 *      and returns a job_id immediately — no blocking HTTP call
 *   2. /api/analyze/poll/:jobId proxies the Python poll endpoint
 *      so the frontend can check progress without touching Python directly
 *   3. Analysis cache still works — if the same satellite is requested again
 *      within 5 minutes, the cached result is returned immediately
 *   4. Node.js timeout on the START call is 10s (just to get a job_id)
 *      Polling calls are 5s each — lightweight, never timeout
 *
 * Start: node server.js
 * Dev:   npx nodemon server.js
 */

require("dotenv").config();

const express   = require("express");
const axios     = require("axios");
const cors      = require("cors");
const NodeCache = require("node-cache");
const path      = require("path");

const app  = express();
const PORT = process.env.PORT || 3000;
const ML_API = process.env.PYTHON_API_URL || "http://localhost:8000";

// ── Cache ────────────────────────────────────────────────────────────────────
const catalogCache  = new NodeCache({ stdTTL: parseInt(process.env.CATALOG_CACHE_TTL)  || 3600 });
const analysisCache = new NodeCache({ stdTTL: parseInt(process.env.ANALYSIS_CACHE_TTL) || 300  });

// ── Middleware ───────────────────────────────────────────────────────────────
app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, "../frontend/public")));

// ── Logging ──────────────────────────────────────────────────────────────────
function log(level, msg, data = "") {
  const ts = new Date().toISOString();
  console.log(`${ts} [${level.toUpperCase()}] ${msg}`, data);
}

// ── ML API health check ───────────────────────────────────────────────────────
async function checkMLAPI() {
  try {
    const r = await axios.get(`${ML_API}/`, { timeout: 3000 });
    return { online: true, ...r.data };
  } catch {
    return { online: false, models_loaded: [], using_fallback: true };
  }
}

// ── Routes ────────────────────────────────────────────────────────────────────

app.get("/api/status", async (req, res) => {
  const mlStatus = await checkMLAPI();
  res.json({
    node_server:    "online",
    python_api:     mlStatus.online ? "online" : "offline",
    models_loaded:  mlStatus.models_loaded || [],
    using_fallback: mlStatus.using_fallback ?? true,
    timestamp:      new Date().toISOString(),
  });
});

app.get("/api/config", (req, res) => {
  res.json({ cesiumToken: process.env.CESIUM_TOKEN || "" });
});

app.get("/api/satellites", async (req, res) => {
  const cached = catalogCache.get("satellites");
  if (cached) {
    log("info", "Serving satellites from cache");
    return res.json(cached);
  }

  try {
    log("info", "Fetching satellite catalog from Python API...");
    const r = await axios.get(`${ML_API}/satellites`, { timeout: 30000 });

    const satellites = r.data.map(sat => ({
      name:        sat.name,
      noradId:     sat.norad_id,
      orbitType:   sat.orbit_type,
      altitudeKm:  sat.altitude_km,
      inclination: sat.inclination,
      periodMin:   sat.period_min,
      tle1:        sat.tle1,
      tle2:        sat.tle2,
    }));

    catalogCache.set("satellites", satellites);
    log("info", `Cached ${satellites.length} satellites`);
    res.json(satellites);

  } catch (err) {
    log("error", "Failed to fetch satellites:", err.message);
    res.status(503).json({
      error:   "ML API unavailable",
      message: "Could not fetch satellite catalog. Is the Python server running?",
      hint:    "Start it with: uvicorn api.server:app --port 8000",
    });
  }
});

/**
 * GET /api/analyze/:noradId
 *
 * Checks the cache first — if a fresh result exists, returns it immediately.
 * Otherwise, starts a background job on the Python API and returns the job_id.
 * The frontend then polls /api/analyze/poll/:jobId until status === "done".
 *
 * Query params:
 *   hours  (default 24) — screening window
 */
app.get("/api/analyze/:noradId", async (req, res) => {
  const noradId = parseInt(req.params.noradId);
  const hours   = parseFloat(req.query.hours) || 24;

  if (isNaN(noradId)) {
    return res.status(400).json({ error: "Invalid NORAD ID" });
  }

  // Cache hit — return immediately, no Python call needed
  const cacheKey = `analysis_${noradId}_${hours}`;
  const cached   = analysisCache.get(cacheKey);
  if (cached) {
    log("info", `Serving analysis for NORAD ${noradId} from cache`);
    return res.json({ ...cached, cached: true });
  }

  // Cache miss — start a background job on Python
  try {
    log("info", `Starting analysis job for NORAD ${noradId} (${hours}h)...`);
    const r = await axios.get(`${ML_API}/analyze/${noradId}`, {
      params:  { hours },
      timeout: 10000,   // just to get the job_id — should be near-instant
    });

    const { job_id, status, message } = r.data;
    log("info", `Job started: ${job_id}`);

    // Store the cacheKey against the job_id so when polling completes
    // we can cache the result automatically
    res.json({
      job_id,
      status,
      noradId,
      hours,
      message,
      cacheKey,   // passed back so frontend can include it in the poll request
    });

  } catch (err) {
    if (err.response?.status === 404) {
      return res.status(404).json({
        error:   "Satellite not found",
        message: `NORAD ID ${noradId} not found in catalog`,
      });
    }
    log("error", `Failed to start analysis for NORAD ${noradId}:`, err.message);
    res.status(503).json({
      error:   "Analysis failed to start",
      message: err.message,
      hint:    "Ensure the Python ML API is running on port 8000",
    });
  }
});

/**
 * GET /api/analyze/poll/:jobId
 *
 * Proxies the Python /analyze/status/:jobId endpoint.
 * When status === "done", normalises the result and caches it.
 *
 * Query params:
 *   cacheKey  — the key to use when storing the completed result
 */
app.get("/api/analyze/poll/:jobId", async (req, res) => {
  const { jobId }   = req.params;
  const { cacheKey } = req.query;

  try {
    const r    = await axios.get(`${ML_API}/analyze/status/${jobId}`, { timeout: 5000 });
    const data = r.data;

    // If still running, just forward progress
    if (data.status === "pending" || data.status === "running") {
      return res.json({ status: data.status, progress: data.progress || 0 });
    }

    // Error from Python
    if (data.status === "error") {
      return res.status(500).json({
        status: "error",
        error:  data.error || "Unknown analysis error",
      });
    }

    // Done — normalise and cache
    if (data.status === "done" && data.result) {
      const raw    = data.result;
      const result = normaliseResult(raw);

      if (cacheKey) {
        analysisCache.set(cacheKey, result);
        log("info", `Cached result for key ${cacheKey}`);
      }

      return res.json({ status: "done", progress: 100, result });
    }

    // Unknown state
    res.json(data);

  } catch (err) {
    log("error", `Poll failed for job ${jobId}:`, err.message);
    res.status(503).json({
      status:  "error",
      error:   "Lost contact with ML API while polling",
      message: err.message,
    });
  }
});

/** Converts Python snake_case response to camelCase for the frontend. */
function normaliseResult(raw) {
  return {
    satellite: {
      name:        raw.satellite.name,
      noradId:     raw.satellite.norad_id,
      orbitType:   raw.satellite.orbit_type,
      altitudeKm:  raw.satellite.altitude_km,
      inclination: raw.satellite.inclination,
      periodMin:   raw.satellite.period_min,
    },
    modelUsed:        raw.model_used,
    screeningHours:   raw.screening_window_hours,
    conjunctionCount: raw.conjunction_count,
    maxPc:            raw.max_Pc,
    overallRisk:      raw.overall_risk,
    elapsedS:         raw.elapsed_s,
    conjunctions: (raw.conjunctions || []).map(c => ({
      name:           c.secondary_name,
      noradId:        c.secondary_norad,
      tca:            c.tca,
      missDistanceKm: c.miss_distance_km,
      relVelocityKms: c.rel_velocity_kms,
      timeToTcaHours: c.time_to_tca_hours,
      Pc:             c.Pc,
      riskLevel:      c.risk_level,
      modelUsed:      c.model_used,
    })),
    timestamp: new Date().toISOString(),
    cached:    false,
  };
}

app.post("/api/predict", async (req, res) => {
  try {
    const r = await axios.post(`${ML_API}/predict`, req.body, { timeout: 10000 });
    res.json({
      Pc:        r.data.Pc,
      riskLevel: r.data.risk_level,
      modelUsed: r.data.model_used,
    });
  } catch (err) {
    res.status(503).json({ error: "Prediction failed", message: err.message });
  }
});

app.delete("/api/cache", (req, res) => {
  catalogCache.flushAll();
  analysisCache.flushAll();
  log("info", "All caches cleared");
  res.json({ message: "Cache cleared" });
});

// Catch-all → serve frontend
app.get("*", (req, res) => {
  res.sendFile(path.join(__dirname, "../frontend/public/index.html"));
});

// ── Start ─────────────────────────────────────────────────────────────────────
app.listen(PORT, async () => {
  console.log(`\n${"=".repeat(55)}`);
  console.log(`  OrbitGuard Node.js Backend`);
  console.log(`${"=".repeat(55)}`);
  console.log(`  Server   → http://localhost:${PORT}`);
  console.log(`  ML API   → ${ML_API}`);
  console.log(`${"=".repeat(55)}\n`);

  const mlStatus = await checkMLAPI();
  if (mlStatus.online) {
    console.log(`  ✓ Python ML API is online`);
    console.log(`  ✓ Models: ${mlStatus.models_loaded?.join(", ") || "none (Chan fallback)"}`);
  } else {
    console.log(`  ✗ Python ML API is OFFLINE`);
    console.log(`    Start: uvicorn api.server:app --host 0.0.0.0 --port 8000`);
  }
  console.log();
});
