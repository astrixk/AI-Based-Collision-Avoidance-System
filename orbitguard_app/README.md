# OrbitGuard — Full Stack

```
orbitguard_app/
├── backend/
│   ├── server.js       Node.js Express backend
│   ├── package.json
│   └── .env            Config (Cesium token, ports, Python API URL)
└── frontend/
    └── public/
        └── index.html  CesiumJS frontend (served by Node)

orbitguard2/            Python ML model (FastAPI) — run separately
```

## Architecture

```
Browser (CesiumJS)
      ↕  HTTP
Node.js backend :3000          ← serves frontend + proxies API calls
      ↕  HTTP
Python FastAPI  :8000          ← SGP4 propagation + RF model
      ↕  HTTP
Celestrak                      ← live TLE data
```

## Setup

### 1. Start the Python ML API
```bash
cd orbitguard2
pip install -r requirements.txt

# Build dataset (first time only — ~5 mins)
python data/build_dataset.py

# Train models (first time only — ~2 mins)
python train.py

# Start API
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Configure Node backend
Edit `backend/.env`:
```
PYTHON_API_URL=http://localhost:8000
PORT=3000
CESIUM_TOKEN=your_token_from_ion.cesium.com
```

### 3. Start Node backend
```bash
cd backend
npm install
npm start          # or: npm run dev  (auto-restarts on changes)
```

### 4. Open the app
```
http://localhost:3000
```

## API Endpoints (Node backend)

| Method | Endpoint                  | Description                        |
|--------|---------------------------|------------------------------------|
| GET    | /api/status               | System status + model info         |
| GET    | /api/config               | Frontend config (Cesium token)     |
| GET    | /api/satellites           | Full satellite catalog             |
| GET    | /api/analyze/:noradId     | ML conjunction analysis            |
| POST   | /api/predict              | Direct Pc prediction               |
| DELETE | /api/cache                | Clear cache                        |

## Notes

- The app works even if the Python API is offline — the status bar shows
  current system state and the Node backend returns clear error messages.
- Analysis results are cached for 5 minutes, satellite catalog for 1 hour.
- The frontend uses real SGP4 propagation via satellite.js for orbit rendering.
- All satellite positions update live every 15 seconds.
