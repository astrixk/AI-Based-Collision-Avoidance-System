# OrbitGuard 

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

### 6. Start Node backend
```bash
cd backend
npm install
npm start

### 7. Open the app
```
http://localhost:3000
```

