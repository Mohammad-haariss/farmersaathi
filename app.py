"""FarmerSaathi serverless-ready Flask deployment (precomputed ML + live weather/Gemini)."""
import gzip
import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException
from farm_tools import register_farm_tools

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "runtime_data"
PUBLIC = ROOT / "public"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 65536
NOTICE = (
    "FarmerSaathi decision-support platform. Crop recommendations rank historically "
    "dominant crop categories rather than guaranteed agronomic suitability; pre-plant yield "
    "estimates remain provisional pending source outlier review."
)
SEASONS = ["Kharif", "Rabi", "Summer"]
weather_cache = {}
weather_lock = Lock()


def error(message, status=400):
    return jsonify({"error": message}), status


@app.errorhandler(HTTPException)
def http_error(exc):
    if request.path.startswith("/api/"):
        return error(exc.description or "Request error.", exc.code or 500)
    return send_from_directory(str(PUBLIC), "index.html")


@app.errorhandler(Exception)
def unexpected_error(exc):
    app.logger.error("Request failed: %s on %s", type(exc).__name__, request.path)
    if request.path.startswith("/api/"):
        return error("The backend could not complete this request. Please try again.", 500)
    return "The page is temporarily unavailable. Please try again.", 500


@app.after_request
def security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"] = "DENY"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@lru_cache(maxsize=1)
def manifest():
    value = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if value.get("schema") != 1:
        raise ValueError("Invalid deployment data schema")
    return value


@lru_cache(maxsize=1)
def analytics_data():
    path = DATA / "analytics_summary.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return manifest().get("analytics", {})


@lru_cache(maxsize=1)
def models_data():
    path = DATA / "model_performance_summary.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


@lru_cache(maxsize=1)
def coord_index():
    return {int(r["district_code"]): r for r in manifest()["districts"]}


@lru_cache(maxsize=24)
def district_data(code):
    with gzip.open(DATA / "districts" / f"{code}.json.gz", "rt", encoding="utf-8") as handle:
        return json.load(handle)


def number(value):
    try:
        if isinstance(value, bool):
            return None
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def integer(value, label):
    v = number(value)
    if v is None or not v.is_integer():
        raise ValueError(f"{label} must be an integer.")
    return int(v)


def district_code():
    code = integer(request.args.get("district_code"), "district_code")
    if code not in coord_index():
        raise ValueError("Unknown district code.")
    return code


@app.get("/")
@app.get("/dashboard")
@app.get("/recommend")
@app.get("/yield")
@app.get("/fertilizer")
@app.get("/profit")
@app.get("/alerts")
@app.get("/chatbot")
@app.get("/analytics")
@app.get("/models")
@app.get("/about")
def spa():
    return send_from_directory(str(PUBLIC), "index.html")


@app.get("/assets/<path:filename>")
def spa_assets(filename):
    return send_from_directory(str(PUBLIC / "assets"), filename)


@app.get("/api/health")
def health():
    m = manifest()
    return jsonify({
        "status": "ok",
        "brand": "FarmerSaathi",
        "tagline": "Smart Farming, Better Harvests.",
        "district_count": len(m["districts"]),
        "states_and_uts": len({d["state_name"] for d in m["districts"]}),
        "yield_training_districts": sum(d["seen_in_yield_training"] for d in m["districts"]),
        "crop_recommendation_model": m["recommendation_model"],
        "yield_model": m["yield_model"],
        "yield_crop_categories": len(m["crops"]),
        "recommendation_crop_categories": m.get("recommendation_crop_categories", 47),
        "inference_mode": "Precomputed outputs of trained local ML pipelines",
        "notice": NOTICE,
    })


@app.get("/api/states")
def states():
    counts = defaultdict(int)
    for d in manifest()["districts"]:
        counts[d["state_name"]] += 1
    return jsonify({
        "states": [{"state_name": s, "district_count": n} for s, n in sorted(counts.items())]
    })


@app.get("/api/districts")
def districts():
    state = request.args.get("state")
    if not state:
        return error("Provide a state.")
    selected = [r for r in manifest()["districts"] if r["state_name"] == state]
    if not selected:
        return error("Unknown state.", 404)
    return jsonify({"districts": sorted(selected, key=lambda r: r["district_name"])})


@app.get("/api/crops")
def crops():
    return jsonify({"crops": manifest()["crops"], "seasons": SEASONS})


@app.get("/api/analytics")
def analytics():
    return jsonify(analytics_data())


@app.get("/api/models")
def model_performance():
    return jsonify(models_data())


@app.get("/api/history")
def history():
    try:
        code = district_code()
    except ValueError as exc:
        return error(str(exc))
    loc = coord_index()[code]
    rec = district_data(code)
    return jsonify({
        "district_code": code,
        "district_name": loc["district_name"],
        "state_name": loc["state_name"],
        "source": "NASA POWER (aggregated via PySpark)",
        "annual": rec["annual"],
        "top_historical_crops": rec.get("top_historical_crops", []),
        "soil": rec.get("soil", {}),
    })


@app.route("/api/predict", methods=["GET", "POST"])
def prediction():
    body = request.args if request.method == "GET" else request.get_json(silent=True)
    if not hasattr(body, "get"):
        return error("Send a JSON object containing district_code, season and year.")
    try:
        code = integer(body.get("district_code"), "district_code")
        year = integer(body.get("year"), "year")
        season = body.get("season")
        location = coord_index().get(code)
        if location is None:
            return error("Unknown district code.", 404)
        if season not in SEASONS:
            return error("Season must be Kharif, Rabi or Summer.")
        if not 2000 <= year <= 2100:
            return error("Agricultural start year must be between 2000 and 2100.")
        m = manifest()
        crop = body.get("crop")
        if crop == "":
            crop = None
        if crop is not None and (not isinstance(crop, str) or crop not in m["crops"]):
            return error("Crop is not supported by the trained yield model.")
        area = body.get("area_ha")
        if area == "":
            area = None
        if area is not None:
            area = number(area)
            if area is None or not 0 < area <= 1_000_000:
                return error("area_ha must be greater than zero and at most 1,000,000.")
        record = district_data(code)
        season_data = record["seasons"].get(season)
        if not season_data:
            return error("District-season climate history not found.", 404)
        row = season_data["years"].get(str(min(year, season_data["last_year"])))
        if not row or row.get("error"):
            return error(
                row.get("error", "Insufficient historical weather.")
                if row
                else "Insufficient historical weather."
            )
        seen = set(season_data["seen_crops"])
        ranked = [
            {
                "rank": i + 1,
                "crop_name": r[0],
                "model_score": r[1],
                "seen_in_local_yield_training": r[0] in seen,
            }
            for i, r in enumerate(row["ranked"])
        ]
        if crop is None:
            crop = next((r["crop_name"] for r in ranked if r["crop_name"] in m["crops"]), None)
        result = None
        if crop is not None:
            value = row["yields"][m["crops"].index(crop)]
            if value is not None:
                result = {
                    "crop_name": crop,
                    "estimated_yield_t_ha": round(value, 4),
                    "unit": "Tonnes/Hectare",
                    "prediction_type": "Pre-plant model estimate (not post-season observation)",
                    "seen_in_local_yield_training": crop in seen,
                }
                if area is not None:
                    result.update(
                        area_ha=area,
                        estimated_production_tonnes=round(value * area, 4),
                        estimated_production_quintals=round(value * area * 10.0, 2),
                    )
        historical_comparison = None
        if crop is not None:
            local_med = (season_data.get("crop_medians") or {}).get(crop)
            nat_stat = (analytics_data().get("crop_medians") or {}).get(crop)
            historical_comparison = {
                "crop_name": crop,
                "observation_type": "Post-season historical actuals (1997–2022 archive)",
                "district_season_observations": local_med.get("count", 0) if local_med else 0,
                "district_season_median_t_ha": local_med.get("median") if local_med else None,
                "district_season_mean_t_ha": local_med.get("mean") if local_med else None,
                "national_median_t_ha": nat_stat.get("median_t_ha") if nat_stat else None,
                "national_mean_t_ha": nat_stat.get("mean_t_ha") if nat_stat else None,
                "national_p25_t_ha": nat_stat.get("p25_t_ha") if nat_stat else None,
                "national_p75_t_ha": nat_stat.get("p75_t_ha") if nat_stat else None,
            }
        soil = record["soil"]
        years = row["reference_years"]
        warnings = []
        if max(years) < year - 1:
            warnings.append(
                "Climate archive ends before the requested crop year; using the latest available prior-season reference window."
            )
        if any(v is None for v in soil.values()):
            warnings.append("Some SoilGrids values are missing; handled by the saved training-time imputer.")
        if not location["seen_in_yield_training"]:
            warnings.append("This district was absent from yield training years (1997–2018).")
        if result and not result["seen_in_local_yield_training"]:
            warnings.append(
                "Selected crop was not observed in this district-season during yield training; extrapolation may be unreliable."
            )
        warnings.extend([
            "Classifier predicts historically dominant crop categories based on past planting area, not guaranteed agronomic suitability.",
            "Pre-plant yield estimates are distinct from post-season observations and remain provisional pending source unit/outlier review.",
        ])
        return jsonify({
            "district_code": code,
            "state_name": location["state_name"],
            "district_name": location["district_name"],
            "season": season,
            "agricultural_year": f"{year}-{year+1}",
            "climate_reference_years": years,
            "climate_features": row["climate"],
            "soil_features": soil,
            "recommendations": ranked,
            "yield_prediction": result,
            "historical_comparison": historical_comparison,
            "model_names": {
                "recommendation": m["recommendation_model"],
                "yield": m["yield_model"],
            },
            "inference_mode": "Precomputed model output",
            "warnings": warnings,
            "notice": NOTICE,
        })
    except ValueError as exc:
        return error(str(exc))


def current_weather(lat, lon):
    query = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,weather_code",
        "timezone": "Asia/Kolkata",
        "wind_speed_unit": "ms",
        "forecast_days": 7,
    }
    req = Request(
        "https://api.open-meteo.com/v1/forecast?" + urlencode(query),
        headers={"User-Agent": "FarmerSaathi/2.0"},
    )
    with urlopen(req, timeout=12) as response:
        data = json.load(response)
    if data.get("error") or "current" not in data or "daily" not in data:
        raise ValueError("Incomplete forecast")
    return {
        "source": "Open-Meteo",
        "source_url": "https://open-meteo.com/",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "timezone": data.get("timezone"),
        "current": data["current"],
        "current_units": data.get("current_units", {}),
        "daily": data["daily"],
        "daily_units": data.get("daily_units", {}),
        "usage": "Live short-term weather context only; not a trained ML model input.",
    }


@app.get("/api/weather")
def weather():
    try:
        code = district_code()
    except ValueError as exc:
        return error(str(exc))
    d = coord_index()[code]
    now = time.monotonic()
    with weather_lock:
        existing = weather_cache.get(code)
    if existing and now - existing[0] < 600:
        return jsonify(dict(existing[1], cached=True))
    try:
        result = current_weather(d["latitude"], d["longitude"])
        result.update(
            district_code=code,
            district_name=d["district_name"],
            state_name=d["state_name"],
        )
        with weather_lock:
            if len(weather_cache) >= 100:
                weather_cache.pop(next(iter(weather_cache)))
            weather_cache[code] = (now, result)
        return jsonify(dict(result, cached=False))
    except (OSError, ValueError, KeyError, TypeError):
        return error("Live weather is temporarily unavailable. Crop predictions remain usable.", 502)


register_farm_tools(app, weather, PUBLIC / "dashboard-assets")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
