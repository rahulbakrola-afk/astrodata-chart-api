"""
Astrodata Chart API
===================
Flask REST wrapper around chart_engine.py.
Runs locally or on Render / Railway free tier.

Endpoints:
  GET  /health    -> {"status": "ok"}
  POST /compute   -> full chart JSON + SVG
  POST /svg       -> {"svg": "..."} only
  GET  /transits  -> today's planet positions
"""

import os
import hashlib
import traceback
from datetime import datetime, timezone
from flask import Flask, request, jsonify
from flask_cors import CORS

import chart_engine as ce

app  = Flask(__name__)
CORS(app, origins=os.getenv("WP_ORIGIN", "*"))

API_KEY = os.getenv("API_KEY", "")

# ── In-memory cache (up to 500 charts) ────────────────────────
_cache   = {}
MAX_CACHE = 500

def _key(dob, tob, lat, lon, tz):
    return hashlib.md5(f"{dob}|{tob}|{lat}|{lon}|{tz}".encode()).hexdigest()

def cache_get(k):      return _cache.get(k)
def cache_set(k, v):
    if len(_cache) >= MAX_CACHE:
        del _cache[next(iter(_cache))]
    _cache[k] = v

# ── Auth ───────────────────────────────────────────────────────
def ok_auth():
    return (not API_KEY) or request.headers.get("X-Api-Key") == API_KEY

# ── Validate ───────────────────────────────────────────────────
def validate(data):
    for f in ["dob", "tob", "lat", "lon", "tz"]:
        if f not in data:
            return None, f"Missing field: {f}"
    try:
        dob = str(data["dob"])
        tob = str(data["tob"])
        lat = float(data["lat"])
        lon = float(data["lon"])
        tz  = float(data["tz"])
    except Exception as e:
        return None, str(e)

    if not (-90 <= lat <= 90):   return None, f"lat out of range: {lat}"
    if not (-180 <= lon <= 180): return None, f"lon out of range: {lon}"

    try:
        datetime.strptime(dob, "%Y-%m-%d")
    except ValueError:
        return None, f"dob must be YYYY-MM-DD, got: {dob}"

    try:
        datetime.strptime(tob, "%H:%M")
    except ValueError:
        try:
            tob = datetime.strptime(tob, "%H:%M:%S").strftime("%H:%M")
        except ValueError:
            return None, f"tob must be HH:MM, got: {tob}"

    return {"dob": dob, "tob": tob, "lat": lat, "lon": lon, "tz": tz}, ""


# ── Routes ─────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "Astrodata Chart Engine",
                    "ephemeris": "JPL DE421", "ayanamsa": "Lahiri",
                    "time": datetime.now(timezone.utc).isoformat()})


@app.route("/compute", methods=["POST"])
def compute():
    """Full chart: planets + SVG + dasha + yogas."""
    if not ok_auth():
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    params, err = validate(data)
    if err:
        return jsonify({"error": err}), 400

    k      = _key(**params)
    cached = cache_get(k)

    if cached:
        return jsonify({**cached, "from_cache": True})

    try:
        chart       = ce.compute_chart(**params)
        chart["svg"] = ce.generate_chart_svg(chart)
        cache_set(k, chart)
        return jsonify({**chart, "from_cache": False})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/svg", methods=["POST"])
def svg_only():
    """Return only the chart SVG — faster, skips dasha."""
    if not ok_auth():
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    params, err = validate(data)
    if err:
        return jsonify({"error": err}), 400

    k      = _key(**params) + "_svg"
    cached = cache_get(k)
    if cached:
        return jsonify({"svg": cached, "from_cache": True})

    try:
        chart = ce.compute_chart(**params)
        svg   = ce.generate_chart_svg(chart)
        cache_set(k, svg)
        return jsonify({"svg": svg, "from_cache": False})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/transits")
def transits():
    """Today's planet transits (sidereal, Lahiri)."""
    if not ok_auth():
        return jsonify({"error": "Unauthorized"}), 401
    try:
        data = ce.compute_current_transits()
        return jsonify({"transits": data,
                        "date": datetime.now(timezone.utc).date().isoformat()})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/normalize", methods=["POST"])
def normalize():
    """Compute + normalize_for_engines() — for analysis modules."""
    if not ok_auth():
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json(silent=True) or {}
    params, err = validate(data)
    if err:
        return jsonify({"error": err}), 400

    try:
        chart = ce.compute_chart(**params)
        return jsonify(ce.normalize_for_engines(chart))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port  = int(os.getenv("PORT", 5001))
    debug = os.getenv("DEBUG", "false").lower() == "true"
    print(f"Astrodata Chart API on port {port} | debug={debug}")
    app.run(host="0.0.0.0", port=port, debug=debug)
