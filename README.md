# FarmerSaathi — Vercel Production Deployment

This folder contains the compact, cloud-ready **FarmerSaathi** full-stack application (~10.2 MiB):
- `public/`: React + TypeScript + Vite + Tailwind CSS + Framer Motion + Recharts production bundle.
- `app.py`, `farm_tools.py`, `gemini_chat.py`: Serverless-ready Flask API requiring only `Flask`.
- `runtime_data/`: Precomputed Top-5 ML crop recommendations, 71-crop yield predictions, PySpark Big Data analytics (`analytics_summary.json`), and Model Performance reports (`model_performance_summary.json`).

## Local Verification

```powershell
$env:GEMINI_API_KEY = Read-Host "Enter Gemini API key"
$env:GEMINI_MODEL = "gemini-3.5-flash-lite"
python app.py
```

Open `http://127.0.0.1:5000`.

## Vercel Environment Variables

Configure in Vercel Project Settings -> Environment Variables:
- `GEMINI_API_KEY` (required for FarmerSaathi AI)
- `GEMINI_MODEL` (optional, defaults to `gemini-3.5-flash-lite`)
- `DEMO_ACCESS_CODE` (optional, if set, gates `/api/chat` with a passcode)
