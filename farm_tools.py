"""AgriForecast v2: transparent, local decision-support rules and calculations.

No LLM API, market-price feed, or additional Python dependencies.
The fertilizer planner never infers application rates from district soil maps.
Forecast screening rules are not official IMD warnings.
"""
import math
import hmac
import os
import time
from threading import Lock
import re

SOIL_CARD = "https://soilhealth.dac.gov.in/"
IMD = "https://mausam.imd.gov.in/responsive/districtWiseWarning.php"
NUTRIENTS = {
    "N": ("Nitrogen", "a nitrogen source such as urea"),
    "P": ("Phosphorus", "a phosphate source such as single superphosphate"),
    "K": ("Potassium", "a potash source such as muriate of potash"),
}


def number(value, label, minimum=0, maximum=1e9, optional=False):
    if value is None or value == "":
        if optional:
            return None
        raise ValueError(f"{label} is required.")
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric.")
    try:
        v = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"{label} must be numeric.") from None
    if not math.isfinite(v) or not minimum <= v <= maximum:
        raise ValueError(f"{label} must be between {minimum:g} and {maximum:g}.")
    return v


def fertilizer_plan(data):
    rows = []
    statuses = data.get("statuses", {})
    targets = data.get("targets", {})
    grades = data.get("grades", {})
    if not all(isinstance(x, dict) for x in (statuses, targets, grades)):
        raise ValueError("Supply nutrient status, target and grade objects.")
    for key, (label, source) in NUTRIENTS.items():
        status = statuses.get(key, "unknown")
        if status not in ("unknown", "low", "adequate", "high"):
            raise ValueError(f"Invalid {label.lower()} status.")
        target = number(targets.get(key), f"{label} advisory target", maximum=10000, optional=True)
        grade = number(grades.get(key), f"{label} product nutrient percentage", minimum=0.01, maximum=100, optional=True)
        if status == "low":
            priority, advice = "Review", f"Discuss {source} with the local agriculture officer using the crop-specific soil-test advice."
        elif status == "adequate":
            priority, advice = "Maintain", "Follow the crop-specific nutrient maintenance recommendation on the field soil-test report."
        elif status == "high":
            priority, advice = "Avoid excess", "Ask the local agriculture officer to review the need for additional nutrient application."
        else:
            priority, advice = "Test first", "Obtain a field Soil Health Card or laboratory test; district soil estimates do not establish deficiency."
        kg = target * 100 / grade if target is not None and grade is not None else None
        rows.append({"nutrient": key, "label": label, "status": status, "priority": priority,
                     "advice": advice, "product_kg_ha": round(kg, 2) if kg is not None else None,
                     "target_kg_ha": target, "grade_pct": grade})
    return {"nutrients": rows, "source": SOIL_CARD,
            "notice": "Educational planner, not a fertilizer prescription. Targets must come from a crop-specific field advisory; product grades must match the label. Calculations assume separate single-nutrient products and do not account for compound fertilizer contributions."}


def profit_estimate(data):
    area = number(data.get("area_ha"), "Area (ha)", minimum=0.000001, maximum=1e6)
    yield_t = number(data.get("yield_t_ha"), "Yield (t/ha)", maximum=10000)
    price = number(data.get("price_per_quintal"), "Sale price (INR/quintal)", maximum=1e8)
    cost = number(data.get("cost_per_ha"), "Growing cost (INR/ha)", maximum=1e9)
    extra = number(data.get("extra_cost", 0), "Other total costs (INR)", maximum=1e12)
    production = area * yield_t
    revenue = production * 10 * price  # 1 tonne = 10 quintals
    total_cost = area * cost + extra
    net = revenue - total_cost
    return {"production_tonnes": production, "production_quintals": production * 10,
            "revenue_inr": revenue, "cost_inr": total_cost, "profit_inr": net,
            "break_even_price": total_cost / (production * 10) if production > 0 else None,
            "profit_margin_pct": net / revenue * 100 if revenue > 0 else None,
            "notice": "Scenario estimate from your inputs; not a market-price forecast. Actual yield, sale price and expenses can differ."}


def forecast_alerts(weather):
    daily = weather.get("daily", {})
    if not isinstance(daily, dict):
        raise ValueError("Forecast unavailable.")
    dates = daily.get("time", [])
    if not isinstance(dates, list) or not dates:
        raise ValueError("Forecast unavailable.")
    alerts = []
    checked, missing = 0, 0

    def value(key, i):
        x = daily.get(key, [])
        if not isinstance(x, list) or i >= len(x) or isinstance(x[i], bool):
            return None
        try:
            v = float(x[i])
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    for i, date in enumerate(dates[:7]):
        high, low, rain, code = (value(k, i) for k in ("temperature_2m_max", "temperature_2m_min", "precipitation_sum", "weather_code"))
        if not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            missing += 1
            continue
        checked += 1
        if any(v is None for v in (high, low, rain, code)):
            missing += 1
        if code in (95, 96, 99):
            alerts.append({"date": date, "type": "Thunderstorm signal", "level": "high", "detail": "Forecast weather code indicates thunderstorms. Check the current IMD warning and local advisory."})
        if rain is not None and rain >= 50:
            alerts.append({"date": date, "type": "High rainfall signal", "level": "high", "detail": f"Forecast total: {rain:g} mm. Review drainage and harvest scheduling with the local advisory."})
        if high is not None and high >= 40:
            alerts.append({"date": date, "type": "High temperature signal", "level": "watch", "detail": f"Forecast maximum: {high:g}°C. Check local heat and crop advisories."})
        if low is not None and low <= 5:
            alerts.append({"date": date, "type": "Low temperature signal", "level": "watch", "detail": f"Forecast minimum: {low:g}°C. Check local crop advisories for cold-sensitive crops."})
    return {"district_name": weather.get("district_name", ""), "alerts": alerts,
            "days_checked": checked, "days_incomplete": missing, "source": "Open-Meteo",
            "official_warning_url": IMD,
            "notice": "Project screening thresholds (50 mm/day, 40°C max, 5°C min, thunderstorm codes). Not official IMD warnings; no signal does not mean conditions are safe."}


def assistant_reply(message, context):
    """Intent-based local chatbot. Context is supplied by the dashboard."""
    q = message.strip().lower()
    if not q or len(q) > 500:
        raise ValueError("Please enter a question of 1–500 characters.")
    if not isinstance(context, dict):
        context = {}
    location = str(context.get("district") or "your selected district")[:100]
    prediction = str(context.get("prediction") or "")[:500]
    weather = str(context.get("weather") or "")[:500]
    profit = str(context.get("profit") or "")[:300]
    fertilizer = str(context.get("fertilizer") or "")[:300]
    if re.search(r"fertili[sz]|\bnpk\b|urea|potash|phosph|nitrogen|soil test", q):
        return (fertilizer + "\n" if fertilizer else "") + "Open Fertilizer Planner and enter field-test nutrient status (N, P, K). If your crop advisory includes nutrient targets, enter them and the product label percentages for the calculator. District soil maps cannot prescribe field fertilizer doses. See soilhealth.dac.gov.in."
    if re.search(r"profit|price|income|revenue|cost|market|money|mandi|break.even", q):
        return (profit + "\n" if profit else "") + "Profit = (yield in tonnes × 10 × sale price per quintal) − total cultivation and other costs. Use Profit Estimator with your own local sale price and cost figures; estimates are not guaranteed."
    if re.search(r"alert|warning|storm|rain|temperature|weather|forecast|heat|cold|irrigat", q):
        return (weather + "\n" if weather else f"Select {location} and wait for live weather. ") + "The Weather Alerts section screens the seven-day forecast for selected thresholds. It is not an official weather warning. Check IMD district warnings for actual decisions."
    if re.search(r"yield|harvest|production|tonne|hectare", q):
        return (prediction + "\n" if prediction else "Run Crop Prediction first, choosing a district, season and crop. ") + "The yield model estimates tonnes per hectare from historical climate and soil patterns; multiply by hectares for estimated production. Source yield outliers remain under review."
    if re.search(r"crop|plant|grow|sow|season|recommend|rice|wheat|maize|cotton", q):
        return (prediction + "\n" if prediction else f"Run Crop Prediction for {location} with the planned season and year. ") + "The top crops are model rankings of historical dominant planting, not guaranteed suitability. Check local agronomic advice and market conditions."
    if re.search(r"soil|\bph\b|clay|sand|carbon|silt", q):
        return "The Soil Characteristics panel displays district-scale SoilGrids values at 5–15 cm depth. They are map estimates, not a field-test report. Use a Soil Health Card or laboratory sample for nutrient decisions."
    if re.search(r"model|accuracy|spark|dataset|data|source|big data|project", q):
        return "This project combines historical crop records, NASA POWER weather, SoilGrids and Apache Spark. Random Forest models estimate historical crop categories and yield. The Analytics panel compares held-out model results against baselines."
    if re.fullmatch(r"(hi|hello|hey|namaste|good morning|good evening)[!. ]*", q):
        return f"Hello! I can help interpret your crop prediction, weather, fertilizer planner and profit scenario for {location}. What would you like to know?"
    return "I am a local rule-based farming assistant, not a general-purpose AI. Ask about crop predictions, yield, weather alerts, soil testing, fertilizer planning, profit, or project analytics."


def register_farm_tools(app, weather_lookup, assets_path):
    from flask import jsonify, request, send_from_directory

    def body():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError("Send a JSON object.")
        return data

    def respond(operation):
        try:
            return jsonify(operation())
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/dashboard-assets/<path:filename>")
    def farm_assets(filename):
        return send_from_directory(str(assets_path), filename)

    @app.post("/api/fertilizer")
    def farm_fertilizer():
        return respond(lambda: fertilizer_plan(body()))

    @app.post("/api/profit")
    def farm_profit():
        return respond(lambda: profit_estimate(body()))

    @app.get("/api/alerts")
    def farm_alerts():
        # Re-use the existing weather route/cache with the same district_code.
        response = app.make_response(weather_lookup())
        if response.status_code != 200:
            return response
        return respond(lambda: forecast_alerts(response.get_json()))

    # AGRIFORECAST_GOOGLE_GEMINI_V1
    try:
        from .gemini_chat import gemini_reply, chat_status, GeminiAPIError
    except ImportError:
        from gemini_chat import gemini_reply, chat_status, GeminiAPIError

    chat_lock = Lock()
    recent_chats = []

    @app.get("/api/chat/status")
    def farm_chat_status():
        try:
            status = chat_status()
            status["access_code_configured"] = len(os.environ.get("DEMO_ACCESS_CODE", "")) >= 12
            status["access_required"] = True
            return jsonify(status)
        except GeminiAPIError as exc:
            return jsonify({"error": str(exc)}), exc.status

    @app.post("/api/chat")
    def farm_chat():
        try:
            data = body()
            secret = os.environ.get("DEMO_ACCESS_CODE", "")
            if len(secret) < 12:
                return jsonify({"error": "Chatbot is disabled until a deployment demo access code is configured."}), 503
            supplied = data.get("access_code", "")
            if not isinstance(supplied, str) or len(supplied) > 256 or not hmac.compare_digest(supplied.encode("utf-8"), secret.encode("utf-8")):
                return jsonify({"error": "Enter the correct chatbot demo access code."}), 403
            # Best-effort, per-instance rate protection only; serverless instances
            # do not share counters. The provider quota remains the hard ceiling.
            with chat_lock:
                now = time.monotonic()
                recent_chats[:] = [t for t in recent_chats if now - t < 60]
                if len(recent_chats) >= 8:
                    return jsonify({"error": "Too many chatbot requests. Wait a minute and try again."}), 429
                recent_chats.append(now)
            data.pop("access_code", None)
            return jsonify(gemini_reply(data))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except GeminiAPIError as exc:
            return jsonify({"error": str(exc)}), exc.status
