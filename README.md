# AgriForecast — Vercel research deployment

This folder is a separate cloud-ready website generated from your existing trained
models. It does not contain your original model files, raw weather CSVs, Spark,
local virtual environment, or API key. Model outputs are calculated on your local
computer for each district / season / supported year / crop combination and stored
as compressed district files. The year range 2000–2100 follows the original API;
years after the archive use the final available prior-season feature window. Yield
values are rounded to six decimal places and rank scores to eight decimal places.
Area remains a live arithmetic input, as it never entered the trained model.
Model accuracy reports remain the original reports, not new validation results.

Live weather and the Gemini chatbot still use internet APIs. Fertilizer guidance
uses user-supplied soil-test status, and profit calculations use entered costs and
prices. Forecast signals are not official IMD warnings. Source yield outliers and
historical boundary limitations remain unresolved research limitations.

## Local test from the original virtual environment

Stop the original Flask server first (Ctrl+C), then open a terminal in this folder.

PowerShell (do not paste secrets into screenshots or source code):

    $env:GEMINI_API_KEY = Read-Host "Enter Gemini API key"
    $env:GEMINI_MODEL = "gemini-3.5-flash-lite"
    $env:DEMO_ACCESS_CODE = Read-Host "Choose a private demo access code (12+ characters)"
    python app.py

Use a model that your AI Studio project actually supports. To test Gemini separately,
run python gemini_chat.py --test. Open http://127.0.0.1:5000 and check
/api/health, /api/chat/status and crop predictions. Enter the private demo access
code in the chatbot field. If Gemini is unavailable, the other tools still work.

## Vercel deployment

Install Node.js LTS on your computer if it is not already installed. Then in this
folder (vercel_site), run:

    npx vercel@latest login
    npx vercel@latest link

Select your own Vercel account and create/link a project. Use the current folder
as the root, and allow Flask detection; no custom build command is required.

Configure the following variables for the production environment in the Vercel
project's Settings -> Environment Variables (or use commands below, which prompt
for values):

    npx vercel@latest env add GEMINI_API_KEY production
    npx vercel@latest env add GEMINI_MODEL production
    npx vercel@latest env add DEMO_ACCESS_CODE production

GEMINI_MODEL is optional, defaults to gemini-3.5-flash-lite. DEMO_ACCESS_CODE must
have at least 12 characters; choose a different secret from your actual API key.
Never commit either secret or .env files. Do not reuse your personal passwords.
Set the same variables for Preview if you intend to test preview deployments.

    npx vercel@latest deploy --prod

Open the URL printed by the CLI and navigate to / (or /dashboard). Test its
health and status routes, a district prediction, weather, profit calculator,
fertilizer planner and chatbot. For failures, check the project runtime logs.

The Flask function needs only Flask and standard Python libraries, not the
large local scikit-learn/Spark environment. No database is required. The chatbot
demo code protects against casual public quota abuse; it is not a full user
authentication system, and per-instance throttling is not distributed. Only
share the demo code with trusted project reviewers. Google quota/service and
Open-Meteo availability still apply. Check Vercel and Google usage limits;
billing is not automatically enabled by this export. Website deployment and the
live Gemini key must be verified in your own accounts.
