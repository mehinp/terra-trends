# Terra Trends

```
frontend/   React + Vite web app
analysis/   Python models, data, and API
```

## Frontend

Requires Node 22.12+ (24 recommended).

```bash
cd frontend
npm install
GOOGLE_MAPS_API_KEY=your-key npm run dev
```

Open http://localhost:5173. No key? Use `VITE_DEBUG_DEMO_DATA=true npm run dev` for demo data.

## Analysis

Run everything from `analysis/`.

```bash
cd analysis
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --app-dir train_inference_scripts --port 8000
```

The last command starts a local API at http://localhost:8000 (`POST /analysis/predict`).
