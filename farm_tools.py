"""FarmerSaathi decision-support rules, calculators, alerts, and AI chat routes.

Design guarantees:
- Fertilizer planner never invents Phosphorus (P) or Potassium (K) from SoilGrids.
- Profit estimator clearly separates user-entered assumptions from live mandi feeds.
- Weather alerts clearly distinguish application-level forecast screening from official IMD warnings.
"""
import hmac
import math
import os
import re
import time
from threading import Lock

SOIL_CARD_URL = "https://soilhealth.dac.gov.in/"
IMD_WARNING_URL = "https://mausam.imd.gov.in/responsive/districtWiseWarning.php"

NUTRIENTS = {
    "N": {
        "label": "Nitrogen (N)",
        "unit": "kg/ha",
        "source": "a nitrogen source such as Urea (46% N) or Neem-coated Urea",
        "low_max": 280.0,
        "high_min": 560.0,
        "default_grade": 46.0,
    },
    "P": {
        "label": "Phosphorus (P₂O₅)",
        "unit": "kg/ha",
        "source": "a phosphate source such as Single Superphosphate (16% P₂O₅) or DAP (46% P₂O₅)",
        "low_max": 10.0,
        "high_min": 25.0,
        "default_grade": 16.0,
    },
    "K": {
        "label": "Potassium (K₂O)",
        "unit": "kg/ha",
        "source": "a potash source such as Muriate of Potash (60% K₂O)",
        "low_max": 108.0,
        "high_min": 280.0,
        "default_grade": 60.0,
    },
}

# General documented Indian agronomic reference bands (ICAR / Soil Health Card orientation).
# Always labeled as general reference requiring local KVK / Soil Health Card validation.
CROP_GUIDANCE = {
    "Rice": {
        "ph_range": (5.5, 7.0),
        "general_npk_kg_ha": {"N": 100, "P": 50, "K": 50},
        "note": "Split nitrogen across basal, active tillering, and panicle initiation stages; apply P and K as basal dose.",
    },
    "Wheat": {
        "ph_range": (6.0, 7.5),
        "general_npk_kg_ha": {"N": 120, "P": 60, "K": 40},
        "note": "Apply half N plus full P and K at sowing; top-dress remaining N at Crown Root Initiation (CRI) irrigation.",
    },
    "Maize": {
        "ph_range": (5.5, 7.5),
        "general_npk_kg_ha": {"N": 120, "P": 60, "K": 40},
        "note": "Split N at sowing, knee-high, and tasseling stages; sensitive to waterlogging and zinc deficiency.",
    },
    "Cotton(Lint)": {
        "ph_range": (6.0, 8.0),
        "general_npk_kg_ha": {"N": 100, "P": 50, "K": 50},
        "note": "Avoid excessive vegetative N; split N around squaring and boll formation.",
    },
    "Sugarcane": {
        "ph_range": (6.0, 7.5),
        "general_npk_kg_ha": {"N": 250, "P": 115, "K": 115},
        "note": "Long-duration heavy feeder; split N across early tillering and grand growth phases.",
    },
    "Groundnut": {
        "ph_range": (6.0, 7.0),
        "general_npk_kg_ha": {"N": 25, "P": 50, "K": 45},
        "note": "Legume crop fixes atmospheric N; moderate starter N plus adequate P, K, and gypsum at pegging.",
    },
    "Soyabean": {
        "ph_range": (6.0, 7.5),
        "general_npk_kg_ha": {"N": 25, "P": 60, "K": 40},
        "note": "Seed inoculation with Rhizobium reduces N requirement; phosphorus and sulfur support pod filling.",
    },
    "Gram": {
        "ph_range": (6.0, 7.5),
        "general_npk_kg_ha": {"N": 20, "P": 40, "K": 20},
        "note": "Pulse crop needing low starter N; phosphorus supports nodulation and root establishment.",
    },
    "Arhar/Tur": {
        "ph_range": (6.0, 7.5),
        "general_npk_kg_ha": {"N": 25, "P": 50, "K": 25},
        "note": "Apply starter N and full P at sowing; avoid poorly drained alkaline soils.",
    },
    "Bajra": {
        "ph_range": (6.0, 8.0),
        "general_npk_kg_ha": {"N": 60, "P": 30, "K": 30},
        "note": "Adjust nitrogen rate to seasonal rainfall or supplemental irrigation availability.",
    },
    "Jowar": {
        "ph_range": (6.0, 8.0),
        "general_npk_kg_ha": {"N": 80, "P": 40, "K": 40},
        "note": "Split N in irrigated conditions; apply full P and K as basal.",
    },
    "Rapeseed &Mustard": {
        "ph_range": (6.0, 7.5),
        "general_npk_kg_ha": {"N": 80, "P": 40, "K": 40},
        "note": "Responds well to sulfur along with balanced N and P.",
    },
    "Potato": {
        "ph_range": (5.2, 6.8),
        "general_npk_kg_ha": {"N": 150, "P": 80, "K": 100},
        "note": "High potassium demand for tuber bulking and quality; avoid fresh liming right before planting.",
    },
    "Onion": {
        "ph_range": (6.0, 7.5),
        "general_npk_kg_ha": {"N": 100, "P": 50, "K": 50},
        "note": "Apply split N up to 45 days after transplanting; avoid late N during bulb maturity.",
    },
}


def number(value, label, minimum=0.0, maximum=1e9, optional=False):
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


def classify_soil_test(key, val):
    meta = NUTRIENTS[key]
    if val < meta["low_max"]:
        return "low"
    if val > meta["high_min"]:
        return "high"
    return "adequate"


def analyze_ph(ph_val, crop=None):
    if ph_val is None:
        return {
            "value": None,
            "category": "Not provided",
            "guidance": "Provide a field Soil Health Card pH measurement (0–14 scale) for soil reaction check.",
        }
    if ph_val < 5.5:
        cat = "Strongly acidic (< 5.5)"
        base = "Acidic soils can limit P availability and cause Al/Mn toxicity; consult local officer regarding agricultural lime."
    elif ph_val < 6.5:
        cat = "Slightly acidic (5.5–6.4)"
        base = "Suitable for most rainfed and upland crops; verify crop tolerance."
    elif ph_val <= 7.5:
        cat = "Neutral (6.5–7.5)"
        base = "Optimal nutrient availability window for most field crops."
    elif ph_val <= 8.5:
        cat = "Slightly alkaline (7.6–8.5)"
        base = "Watch for zinc and iron micronutrient unavailability; organic matter helps buffering."
    else:
        cat = "Strongly alkaline (> 8.5)"
        base = "Sodic/alkaline stress risk; consult local KVK regarding gypsum and drainage reclamation."

    crop_fit = None
    if crop and crop in CROP_GUIDANCE:
        lo, hi = CROP_GUIDANCE[crop]["ph_range"]
        if lo <= ph_val <= hi:
            crop_fit = f"Within general reference pH range ({lo}–{hi}) for {crop}."
        else:
            crop_fit = f"Outside general reference pH range ({lo}–{hi}) for {crop}; validate locally."
    return {"value": round(ph_val, 2), "category": cat, "guidance": base, "crop_fit": crop_fit}


def fertilizer_plan(data):
    if not isinstance(data, dict):
        raise ValueError("Send a JSON object.")

    crop = data.get("crop")
    if crop is not None:
        if not isinstance(crop, str):
            raise ValueError("crop must be a string.")
        crop = crop.strip() or None

    area_ha = number(data.get("area_ha"), "Farm area (ha)", minimum=0.001, maximum=1e6, optional=True)
    soil_ph = number(data.get("soil_ph"), "Soil pH", minimum=0.0, maximum=14.0, optional=True)

    statuses = data.get("statuses") if isinstance(data.get("statuses"), dict) else {}
    targets = data.get("targets") if isinstance(data.get("targets"), dict) else {}
    grades = data.get("grades") if isinstance(data.get("grades"), dict) else {}
    test_values_obj = data.get("test_values") if isinstance(data.get("test_values"), dict) else {}

    # Support flat fields too (nitrogen, phosphorus, potassium in kg/ha)
    flat_map = {
        "N": data.get("nitrogen_kg_ha", test_values_obj.get("N")),
        "P": data.get("phosphorus_kg_ha", test_values_obj.get("P")),
        "K": data.get("potassium_kg_ha", test_values_obj.get("K")),
    }

    crop_ref = CROP_GUIDANCE.get(crop) if crop else None
    missing_tests = []
    rows = []

    for key, meta in NUTRIENTS.items():
        label = meta["label"]
        test_val = number(flat_map.get(key), f"Soil test {label} (kg/ha)", minimum=0.0, maximum=5000.0, optional=True)
        explicit_status = statuses.get(key)
        if explicit_status is not None and explicit_status not in ("unknown", "low", "adequate", "high"):
            raise ValueError(f"Invalid {label.lower()} status.")

        if test_val is not None:
            status = classify_soil_test(key, test_val)
            basis = f"Soil test: {test_val:g} {meta['unit']} ({status.title()} per ICAR/SHC scale)"
        elif explicit_status and explicit_status != "unknown":
            status = explicit_status
            basis = f"User-reported Soil Health Card rating: {status.title()}"
        else:
            status = "unknown"
            basis = f"Missing field soil-test value ({meta['unit']})"
            missing_tests.append(f"{label} ({meta['unit']})")

        target = number(targets.get(key), f"{label} advisory target (kg/ha)", minimum=0.0, maximum=10000.0, optional=True)
        grade = number(grades.get(key), f"{label} product grade (%)", minimum=0.01, maximum=100.0, optional=True)

        # If crop general guidance exists and user didn't supply a custom target, show reference separately
        ref_target = crop_ref["general_npk_kg_ha"][key] if crop_ref else None

        if status == "low":
            priority = "Supplement (Low)"
            advice = f"Soil test indicates low {label.lower()}. Discuss {meta['source']} with your local agriculture officer."
        elif status == "adequate":
            priority = "Maintain (Adequate)"
            advice = "Maintain soil fertility using balanced crop-removal rates from your field Soil Health Card."
        elif status == "high":
            priority = "Reduce / Avoid Excess"
            advice = "Soil test is high; avoid over-application and verify reduced maintenance dose locally."
        else:
            priority = "Soil Test Required"
            advice = (
                f"Enter your Soil Health Card {label} value ({meta['unit']}) or rating. "
                "District SoilGrids maps do not provide available P or K."
            )

        effective_target = target
        product_kg_ha = (effective_target * 100.0 / grade) if (effective_target is not None and grade is not None) else None
        total_kg = (product_kg_ha * area_ha) if (product_kg_ha is not None and area_ha is not None) else None

        rows.append({
            "nutrient": key,
            "label": label,
            "unit": meta["unit"],
            "test_value_kg_ha": test_val,
            "status": status,
            "basis": basis,
            "priority": priority,
            "advice": advice,
            "general_crop_reference_kg_ha": ref_target,
            "target_kg_ha": effective_target,
            "grade_pct": grade,
            "product_kg_ha": round(product_kg_ha, 2) if product_kg_ha is not None else None,
            "product_total_kg": round(total_kg, 2) if total_kg is not None else None,
        })

    return {
        "crop": crop,
        "area_ha": area_ha,
        "ph_assessment": analyze_ph(soil_ph, crop),
        "crop_guidance": {
            "crop": crop,
            "has_specific_reference": bool(crop_ref),
            "general_ph_range": list(crop_ref["ph_range"]) if crop_ref else None,
            "general_npk_kg_ha": crop_ref["general_npk_kg_ha"] if crop_ref else None,
            "agronomic_note": crop_ref["note"] if crop_ref else (
                "No crop-specific reference profile matched; consult your state agricultural university or KVK package of practices."
            ),
            "label": "General ICAR/SHC reference guidance — validate with local Soil Health Card & agriculture officer.",
        },
        "missing_soil_tests": missing_tests,
        "nutrients": rows,
        "source": SOIL_CARD_URL,
        "notice": (
            "Educational nutrient planning aid, not a field fertilizer prescription. "
            "ISRIC SoilGrids does not provide Phosphorus (P) or Potassium (K) measurements; "
            "missing soil-test values are never invented. Validate final doses with your Soil Health Card "
            "and local agricultural extension officer."
        ),
    }


def profit_estimate(data):
    if not isinstance(data, dict):
        raise ValueError("Send a JSON object.")

    crop = data.get("crop")
    if crop is not None:
        if not isinstance(crop, str):
            raise ValueError("crop must be a string.")
        crop = crop.strip() or None

    area = number(data.get("area_ha"), "Farm area (ha)", minimum=0.0001, maximum=1e6)
    yield_t = number(data.get("yield_t_ha"), "Expected yield (t/ha)", minimum=0.0, maximum=10000.0)
    price = number(data.get("price_per_quintal"), "Selling price (INR/quintal)", minimum=0.0, maximum=1e8)

    cost_basis = data.get("cost_basis", "total")
    if cost_basis not in ("total", "per_ha"):
        raise ValueError("cost_basis must be 'total' or 'per_ha'.")

    has_itemized = any(
        k in data and data.get(k) not in (None, "")
        for k in ("seeds_cost", "fertilizer_cost", "labor_cost", "irrigation_cost", "other_expenses")
    )

    if has_itemized:
        seeds = number(data.get("seeds_cost", 0), "Seeds cost (INR)", minimum=0.0, maximum=1e11)
        fertilizer = number(data.get("fertilizer_cost", 0), "Fertilizer cost (INR)", minimum=0.0, maximum=1e11)
        labor = number(data.get("labor_cost", 0), "Labor cost (INR)", minimum=0.0, maximum=1e11)
        irrigation = number(data.get("irrigation_cost", 0), "Irrigation cost (INR)", minimum=0.0, maximum=1e11)
        other = number(data.get("other_expenses", 0), "Other expenses (INR)", minimum=0.0, maximum=1e12)
        mult = area if cost_basis == "per_ha" else 1.0
        breakdown = {
            "seeds_inr": round(seeds * mult, 2),
            "fertilizer_inr": round(fertilizer * mult, 2),
            "labor_inr": round(labor * mult, 2),
            "irrigation_inr": round(irrigation * mult, 2),
            "other_inr": round(other * mult, 2),
        }
        total_cost = sum(breakdown.values())
    else:
        cost_per_ha = number(data.get("cost_per_ha"), "Growing cost (INR/ha)", minimum=0.0, maximum=1e9)
        extra = number(data.get("extra_cost", 0), "Other total costs (INR)", minimum=0.0, maximum=1e12)
        total_cost = area * cost_per_ha + extra
        breakdown = {
            "seeds_inr": 0.0,
            "fertilizer_inr": 0.0,
            "labor_inr": 0.0,
            "irrigation_inr": 0.0,
            "other_inr": round(total_cost, 2),
        }

    production_t = area * yield_t
    production_q = production_t * 10.0  # 1 tonne = 10 quintals
    revenue = production_q * price
    net_profit = revenue - total_cost
    break_even = (total_cost / production_q) if production_q > 0 else None
    margin_pct = (net_profit / revenue * 100.0) if revenue > 0 else None
    roi_pct = (net_profit / total_cost * 100.0) if total_cost > 0 else None

    return {
        "crop": crop,
        "area_ha": area,
        "yield_t_ha": yield_t,
        "price_per_quintal": price,
        "cost_basis": cost_basis,
        "production_tonnes": round(production_t, 4),
        "production_quintals": round(production_q, 2),
        "revenue_inr": round(revenue, 2),
        "cost_inr": round(total_cost, 2),
        "cost_per_ha_inr": round(total_cost / area, 2),
        "revenue_per_ha_inr": round(revenue / area, 2),
        "profit_inr": round(net_profit, 2),
        "break_even_price": round(break_even, 2) if break_even is not None else None,
        "profit_margin_pct": round(margin_pct, 2) if margin_pct is not None else None,
        "roi_pct": round(roi_pct, 2) if roi_pct is not None else None,
        "cost_breakdown": breakdown,
        "assumptions": [
            "1 tonne = 10 quintals (1,000 kg).",
            "Selling price and all input expenses are user-entered scenario assumptions (no live mandi API feed).",
            "Excludes post-harvest storage loss, transport variation, or interest unless added under Other expenses.",
        ],
        "notice": (
            "Scenario estimate computed from your inputs; not a guaranteed financial return or mandi price forecast."
        ),
    }


def forecast_alerts(weather):
    daily = weather.get("daily", {}) if isinstance(weather, dict) else {}
    if not isinstance(daily, dict):
        raise ValueError("Forecast unavailable.")
    dates = daily.get("time", [])
    if not isinstance(dates, list) or not dates:
        raise ValueError("Forecast unavailable.")

    alerts = []
    checked = 0
    missing = 0
    dry_streak = 0
    dry_dates = []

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
        high = value("temperature_2m_max", i)
        low = value("temperature_2m_min", i)
        rain = value("precipitation_sum", i)
        wind = value("wind_speed_10m_max", i)
        code = value("weather_code", i)

        if not isinstance(date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            missing += 1
            continue
        checked += 1
        if any(v is None for v in (high, low, rain, code)):
            missing += 1

        if code in (95, 96, 99):
            alerts.append({
                "date": date,
                "category": "thunderstorm",
                "type": "Thunderstorm risk",
                "level": "high",
                "detail": "Forecast indicates thunderstorm activity (WMO code). Avoid open fields and check IMD district advisories.",
            })
        if rain is not None and rain >= 50:
            alerts.append({
                "date": date,
                "category": "heavy_rain",
                "type": "Heavy rainfall alert",
                "level": "high",
                "detail": f"Forecast rainfall {rain:g} mm/day. Check field drainage, delay fertilizer spraying, and protect harvested produce.",
            })
        elif rain is not None and rain >= 25:
            alerts.append({
                "date": date,
                "category": "moderate_rain",
                "type": "Moderate-to-heavy rain watch",
                "level": "watch",
                "detail": f"Forecast rainfall {rain:g} mm/day. Plan irrigation deferral and pesticide spray windows accordingly.",
            })
        if high is not None and high >= 40:
            alerts.append({
                "date": date,
                "category": "heat",
                "type": "Heat stress alert",
                "level": "high",
                "detail": f"Forecast maximum {high:g}°C (≥40°C). Schedule evening/morning irrigation and protect heat-sensitive crops.",
            })
        elif high is not None and high >= 37:
            alerts.append({
                "date": date,
                "category": "heat",
                "type": "High temperature watch",
                "level": "watch",
                "detail": f"Forecast maximum {high:g}°C (37–39.9°C). Monitor soil moisture and evapotranspiration.",
            })
        if low is not None and low <= 4:
            alerts.append({
                "date": date,
                "category": "frost",
                "type": "Frost / severe cold alert",
                "level": "high",
                "detail": f"Forecast minimum {low:g}°C (≤4°C). Sensitive vegetables/seedlings face frost risk; consider light irrigation or mulching.",
            })
        elif low is not None and low <= 8:
            alerts.append({
                "date": date,
                "category": "frost",
                "type": "Low temperature watch",
                "level": "watch",
                "detail": f"Forecast minimum {low:g}°C (≤8°C). Monitor cold-sensitive crops.",
            })
        if wind is not None and wind >= 14:
            alerts.append({
                "date": date,
                "category": "wind",
                "type": "Strong wind alert",
                "level": "high",
                "detail": f"Forecast max wind {wind:g} m/s ({wind * 3.6:.0f} km/h). High lodging and spray-drift risk; secure nurseries/polyhouses.",
            })
        elif wind is not None and wind >= 10:
            alerts.append({
                "date": date,
                "category": "wind",
                "type": "Breezy / spray-drift watch",
                "level": "watch",
                "detail": f"Forecast max wind {wind:g} m/s ({wind * 3.6:.0f} km/h). Avoid foliar spraying during peak wind hours.",
            })

        if rain is not None and rain < 1.0 and high is not None and high >= 32.0:
            dry_streak += 1
            dry_dates.append(date)
        else:
            if dry_streak >= 4:
                alerts.append({
                    "date": f"{dry_dates[0]} to {dry_dates[-1]}",
                    "category": "dry",
                    "type": "Warm dry spell watch",
                    "level": "watch",
                    "detail": f"{dry_streak} consecutive warm dry days (<1 mm rain, ≥32°C max). Check crop moisture status.",
                })
            dry_streak = 0
            dry_dates = []

    if dry_streak >= 4:
        alerts.append({
            "date": f"{dry_dates[0]} to {dry_dates[-1]}",
            "category": "dry",
            "type": "Warm dry spell watch",
            "level": "watch",
            "detail": f"{dry_streak} consecutive warm dry days (<1 mm rain, ≥32°C max). Check crop moisture status.",
        })

    return {
        "district_code": weather.get("district_code"),
        "district_name": weather.get("district_name", ""),
        "state_name": weather.get("state_name", ""),
        "alerts": alerts,
        "days_checked": checked,
        "days_incomplete": missing,
        "source": weather.get("source", "Open-Meteo"),
        "source_url": weather.get("source_url", "https://open-meteo.com/"),
        "retrieved_at_utc": weather.get("retrieved_at_utc"),
        "alert_origin": "Application-generated forecast screening (NOT an official government or IMD warning)",
        "official_warning_url": IMD_WARNING_URL,
        "thresholds": {
            "heavy_rain_mm_day": "≥50 mm (high), ≥25 mm (watch)",
            "heat_c": "≥40°C (high), ≥37°C (watch)",
            "frost_cold_c": "≤4°C (high), ≤8°C (watch)",
            "strong_wind_ms": "≥14 m/s (high), ≥10 m/s (watch)",
            "dry_spell": "≥4 consecutive days <1 mm rain & ≥32°C max",
        },
        "notice": (
            "Application-level threshold screening on Open-Meteo 7-day forecast data. "
            "Not an official IMD warning; absence of signals does not guarantee safe field conditions."
        ),
    }


def register_farm_tools(app, weather_lookup, assets_path=None):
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

    if assets_path is not None:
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
        response = app.make_response(weather_lookup())
        if response.status_code != 200:
            return response
        return respond(lambda: forecast_alerts(response.get_json()))

    try:
        from .gemini_chat import GeminiAPIError, chat_status, gemini_reply
    except ImportError:
        from gemini_chat import GeminiAPIError, chat_status, gemini_reply

    chat_lock = Lock()
    recent_chats = []

    @app.get("/api/chat/status")
    def farm_chat_status():
        try:
            status = chat_status()
            secret = os.environ.get("DEMO_ACCESS_CODE", "").strip()
            status["access_required"] = bool(secret)
            status["access_code_configured"] = bool(secret)
            return jsonify(status)
        except GeminiAPIError as exc:
            return jsonify({"error": str(exc)}), exc.status

    @app.post("/api/chat")
    def farm_chat():
        try:
            data = body()
            secret = os.environ.get("DEMO_ACCESS_CODE", "").strip()
            if secret:
                supplied = data.get("access_code", "")
                if (
                    not isinstance(supplied, str)
                    or len(supplied) > 256
                    or not hmac.compare_digest(supplied.encode("utf-8"), secret.encode("utf-8"))
                ):
                    return jsonify({"error": "Invalid chatbot demo access code."}), 403
            with chat_lock:
                now = time.monotonic()
                recent_chats[:] = [t for t in recent_chats if now - t < 60]
                if len(recent_chats) >= 12:
                    return jsonify({"error": "Too many chatbot requests. Please wait a minute and retry."}), 429
                recent_chats.append(now)
            data.pop("access_code", None)
            return jsonify(gemini_reply(data))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except GeminiAPIError as exc:
            return jsonify({"error": str(exc)}), exc.status
