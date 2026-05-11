# OrbitGuard — Celestrak RF Prototype

Satellite collision avoidance using Celestrak TLE data + Random Forest.
No Space-Track account needed. Runs fully on CPU.

```
orbitguard/
├── utils/orbital.py          SGP4 propagation helpers
├── data/build_dataset.py     Fetch TLEs + screen pairs + build CSV
├── models/rf_model.py        Random Forest model
├── train.py                  Training entry point
├── api/server.py             FastAPI REST server
└── requirements.txt
```

---

## Step-by-step

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Build the training dataset
```bash
python data/build_dataset.py
```
This fetches TLEs from Celestrak, propagates all satellites over 24 hours,
finds close approaches, computes Chan Pc as labels, and saves `data/dataset.csv`.

Takes roughly 3–8 minutes depending on your machine.

Optional flags:
```bash
# Faster run with fewer pairs (good for testing the pipeline works)
python data/build_dataset.py --max-pairs 500 --hours 12

# More data (slower, better model)
python data/build_dataset.py --max-pairs 10000 --hours 48 --sources stations active oneweb
```

### 3. Train the models
```bash
python train.py
```
Trains one RF model per orbit type (LEO, MEO, GEO, POLAR) + a catch-all.
Saves to `models/saved/`. Takes 1–3 minutes on CPU.

### 4. Start the API
```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Test it
```bash
# Health check — shows which models are loaded
curl http://localhost:8000/

# List satellites
curl http://localhost:8000/satellites

# Analyze ISS (NORAD 25544)
curl http://localhost:8000/analyze/25544

# Direct prediction (no propagation)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"miss_distance_km": 2.5, "rel_velocity_kms": 7.8, "orbit_type": "LEO"}'
```

---

## How it works

```
Celestrak TLEs
     ↓
SGP4 Propagation (24–48h tracks)
     ↓
Pair Screening (miss distance < 50km)
     ↓
Feature Extraction (27 features per pair)
     ↓
Chan Pc → Training Label
     ↓
Random Forest (calibrated) → trained model
     ↓
FastAPI → Node.js → CesiumJS frontend
```

## Important notes

- The API **automatically falls back to Chan Pc** if models aren't trained yet,
  so the server works even before running `train.py`.

- Check `http://localhost:8000/` to see `"using_fallback": true/false`.

- The model improves significantly when you later add Space-Track CDM data.
  When ready, merge the CDM CSV with `data/dataset.csv` and retrain.

## Connecting to Node.js backend

In your Node.js backend, call the API like this:

```javascript
const response = await fetch(`http://localhost:8000/analyze/${noradId}`);
const data     = await response.json();

// data.overall_risk   → "NOMINAL" | "CAUTION" | "WARNING" | "CRITICAL"
// data.max_Pc         → collision probability
// data.conjunctions   → array of close approach events
```
