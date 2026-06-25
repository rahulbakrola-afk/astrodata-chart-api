"""
Astrodata Chart API v3 — with /batch endpoint for fast bulk pre-generation
"""
import os, hashlib, traceback
from datetime import datetime, timezone
from flask import Flask, request, jsonify
from flask_cors import CORS
import chart_engine as ce

app = Flask(__name__)
CORS(app, origins=os.getenv("WP_ORIGIN", "*"))
API_KEY = os.getenv("API_KEY", "")

_cache, MAX_CACHE = {}, 1000

def _key(dob, tob, lat, lon, tz):
    return hashlib.md5(f"{dob}|{tob}|{lat}|{lon}|{tz}".encode()).hexdigest()

def cache_get(k): return _cache.get(k)
def cache_set(k, v):
    if len(_cache) >= MAX_CACHE: del _cache[next(iter(_cache))]
    _cache[k] = v

def ok_auth():
    return (not API_KEY) or request.headers.get("X-Api-Key") == API_KEY

def validate(data):
    for f in ["dob","tob","lat","lon","tz"]:
        if f not in data: return None, f"Missing: {f}"
    try:
        dob=str(data["dob"]); tob=str(data["tob"])
        lat=float(data["lat"]); lon=float(data["lon"]); tz=float(data["tz"])
    except Exception as e: return None, str(e)
    if not (-90<=lat<=90):   return None, f"lat out of range"
    if not (-180<=lon<=180): return None, f"lon out of range"
    try:
        y = datetime.strptime(dob, "%Y-%m-%d").year
        if y < -1900 or y > 2100: return None, "Date outside DE422 range"
    except ValueError: return None, f"dob must be YYYY-MM-DD"
    try: datetime.strptime(tob, "%H:%M")
    except ValueError:
        try: tob = datetime.strptime(tob, "%H:%M:%S").strftime("%H:%M")
        except ValueError: return None, f"tob must be HH:MM"
    return {"dob":dob,"tob":tob,"lat":lat,"lon":lon,"tz":tz}, ""

@app.route("/health")
def health():
    return jsonify({"status":"ok","service":"Astrodata Chart Engine v3",
                    "ephemeris":"JPL DE422","ayanamsa":"Lahiri","cache_size":len(_cache),
                    "time":datetime.now(timezone.utc).isoformat()})

@app.route("/compute", methods=["POST"])
def compute():
    if not ok_auth(): return jsonify({"error":"Unauthorized"}),401
    data = request.get_json(silent=True) or {}
    params,err = validate(data)
    if err: return jsonify({"error":err}),400
    k = _key(**params)
    cached = cache_get(k)
    if cached: return jsonify({**cached,"from_cache":True})
    try:
        chart=ce.compute_chart(**params); chart["svg"]=ce.generate_chart_svg(chart)
        cache_set(k,chart); return jsonify({**chart,"from_cache":False})
    except Exception as e:
        traceback.print_exc(); return jsonify({"error":str(e)}),500

@app.route("/svg", methods=["POST"])
def svg_only():
    if not ok_auth(): return jsonify({"error":"Unauthorized"}),401
    data = request.get_json(silent=True) or {}
    params,err = validate(data)
    if err: return jsonify({"error":err}),400
    k=_key(**params)+"_svg"
    cached=cache_get(k)
    if cached: return jsonify({"svg":cached,"from_cache":True})
    try:
        chart=ce.compute_chart(**params); svg=ce.generate_chart_svg(chart)
        cache_set(k,svg); return jsonify({"svg":svg,"from_cache":False})
    except Exception as e:
        traceback.print_exc(); return jsonify({"error":str(e)}),500

@app.route("/batch", methods=["POST"])
def batch():
    """
    Batch endpoint: compute SVGs for up to 50 charts in one HTTP call.
    This is the key to fast bulk pre-generation.
    
    Request:  {"charts": [{"id":123,"dob":"...","tob":"...","lat":...,"lon":...,"tz":...}, ...]}
    Response: {"results": [{"id":123,"svg":"...","lagna":"...","moon_sign":"...","error":null}, ...]}
    """
    if not ok_auth(): return jsonify({"error":"Unauthorized"}),401
    data   = request.get_json(silent=True) or {}
    charts = data.get("charts", [])
    if not charts: return jsonify({"error":"No charts provided"}),400
    if len(charts) > 50: return jsonify({"error":"Max 50 per batch"}),400

    results, errors = [], 0
    for item in charts:
        item_id = item.get("id")
        params, err = validate(item)
        if err:
            results.append({"id":item_id,"svg":None,"error":err}); errors+=1; continue
        # Serve from cache if available
        svg_key = _key(**params)+"_svg"
        full_key = _key(**params)
        cached_svg = cache_get(svg_key)
        if cached_svg:
            results.append({"id":item_id,"svg":cached_svg,"from_cache":True,"error":None}); continue
        try:
            chart = ce.compute_chart(**params)
            svg   = ce.generate_chart_svg(chart)
            cache_set(svg_key, svg)
            cache_set(full_key, {**chart,"svg":svg})
            results.append({
                "id":item_id, "svg":svg, "from_cache":False, "error":None,
                "lagna":     chart.get("lagna",""),
                "moon_sign": chart.get("moon_sign",""),
                "nakshatra": chart.get("lagna_nakshatra",""),
                "strongest": chart.get("strongest_planet",""),
            })
        except Exception as e:
            traceback.print_exc()
            results.append({"id":item_id,"svg":None,"error":str(e)}); errors+=1

    return jsonify({"results":results,"processed":len(results),"errors":errors})

if __name__ == "__main__":
    port=int(os.getenv("PORT",5001))
    print(f"Astrodata Chart API v3 on port {port}")
    app.run(host="0.0.0.0",port=port,debug=os.getenv("DEBUG","false").lower()=="true")
