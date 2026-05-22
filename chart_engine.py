"""
Chart Engine — Local Vedic Chart Computation
=============================================
Uses skyfield (JPL DE421 Ephemeris) for planetary positions.
Pure Python — no C compilation required.

Provides:
  compute_chart()          → full Vedic chart dict
  normalize_for_engines()  → bridge to analysis engine format

CHANGES:
  - Added past_vimshottari_dasha: last 2-3 completed dasha periods
    stored alongside vimshottari_dasha (future periods).
    This lets the LLM answer questions like "when did I get married"
    or "what happened in 2020" using actual past dasha data.
"""

import os
import math
import json
from datetime import datetime, timedelta, timezone
from skyfield.api import Loader


def _sanitize(obj):
    """Recursively convert numpy/non-native types to JSON-safe Python types."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if hasattr(obj, '__bool__') and type(obj).__name__ in ('bool_', 'bool'):
        if not isinstance(obj, bool):
            return bool(obj)
    if hasattr(obj, 'item'):
        return obj.item()
    return obj


# ─────────────────────────────────────────────
# Skyfield Initialization
# ─────────────────────────────────────────────

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(_DATA_DIR, exist_ok=True)

_loader = Loader(_DATA_DIR)
_ts = _loader.timescale()

# de421.bsp covers 1900–2053, ~17 MB, downloaded once on first run
_eph = _loader("de421.bsp")

# Skyfield body keys for DE421
_SKYFIELD_BODIES = {
    "Sun":     "sun",
    "Moon":    "moon",
    "Mercury": "mercury",
    "Venus":   "venus",
    "Mars":    "mars",
    "Jupiter": "jupiter barycenter",
    "Saturn":  "saturn barycenter",
}


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
    "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"
]

NAKSHATRAS = [
    ("Ashwini", "Ketu", 1), ("Bharani", "Venus", 2), ("Krittika", "Sun", 3),
    ("Rohini", "Moon", 4), ("Mrigashira", "Mars", 5), ("Ardra", "Rahu", 6),
    ("Punarvasu", "Jupiter", 7), ("Pushya", "Saturn", 8), ("Ashlesha", "Mercury", 9),
    ("Magha", "Ketu", 10), ("Purva Phalguni", "Venus", 11), ("Uttara Phalguni", "Sun", 12),
    ("Hasta", "Moon", 13), ("Chitra", "Mars", 14), ("Swati", "Rahu", 15),
    ("Vishakha", "Jupiter", 16), ("Anuradha", "Saturn", 17), ("Jyestha", "Mercury", 18),
    ("Mula", "Ketu", 19), ("Purva Ashadha", "Venus", 20), ("Uttara Ashadha", "Sun", 21),
    ("Shravana", "Moon", 22), ("Dhanishtha", "Mars", 23), ("Shatabhisha", "Rahu", 24),
    ("Purva Bhadrapada", "Jupiter", 25), ("Uttara Bhadrapada", "Saturn", 26),
    ("Revati", "Mercury", 27)
]

DASHA_YEARS = {
    "Ketu": 7, "Venus": 20, "Sun": 6, "Moon": 10, "Mars": 7,
    "Rahu": 18, "Jupiter": 16, "Saturn": 19, "Mercury": 17
}

DASHA_SEQUENCE = [
    "Ketu", "Venus", "Sun", "Moon", "Mars", "Rahu", "Jupiter", "Saturn", "Mercury"
]

PLANET_ABBR = {
    "Sun": "Sun", "Moon": "Mon", "Mars": "Mar", "Mercury": "Mer",
    "Jupiter": "Jup", "Venus": "Ven", "Saturn": "Sat", "Rahu": "Rah", "Ketu": "Ket"
}

EXALTATION = {
    "Sun": "Aries", "Moon": "Taurus", "Mars": "Capricorn", "Mercury": "Virgo",
    "Jupiter": "Cancer", "Venus": "Pisces", "Saturn": "Libra"
}

DEBILITATION = {
    "Sun": "Libra", "Moon": "Scorpio", "Mars": "Cancer", "Mercury": "Pisces",
    "Jupiter": "Capricorn", "Venus": "Virgo", "Saturn": "Aries"
}

OWN_SIGNS = {
    "Sun": ["Leo"], "Moon": ["Cancer"], "Mars": ["Aries", "Scorpio"],
    "Mercury": ["Gemini", "Virgo"], "Jupiter": ["Sagittarius", "Pisces"],
    "Venus": ["Taurus", "Libra"], "Saturn": ["Capricorn", "Aquarius"]
}

COMBUST_ORBS = {
    "Moon": 12, "Mars": 17, "Mercury": 14, "Jupiter": 11, "Venus": 10, "Saturn": 15
}


# ─────────────────────────────────────────────
# Ayanamsa & Astronomical Helpers
# ─────────────────────────────────────────────

def lahiri_ayanamsa(jd: float) -> float:
    """
    Compute Lahiri (Chitrapaksha) ayanamsa for a given Julian Day.
    Reference: 23.853211 deg at J2000.0, rate ~50.2910 arcsec/year.
    Accurate to ~1 arcminute for 1900-2100.
    """
    years_from_j2000 = (jd - 2451545.0) / 365.25
    return 23.853211 + 0.013969722 * years_from_j2000


def mean_rahu_longitude(jd: float) -> float:
    """
    Compute mean longitude of Rahu (ascending lunar node) in tropical degrees.
    Standard IAU formula for the mean longitude of the ascending node.
    """
    T = (jd - 2451545.0) / 36525.0
    omega = 125.04452 - 1934.136261 * T + 0.0020708 * T**2 + T**3 / 450000.0
    return omega % 360


def compute_ascendant(ramc_deg: float, lat_deg: float,
                      obliquity_deg: float) -> float:
    """
    Compute tropical ecliptic longitude of the ascendant.
    Standard formula from Meeus, Astronomical Algorithms.
    """
    ramc = math.radians(ramc_deg)
    lat  = math.radians(lat_deg)
    eps  = math.radians(obliquity_deg)

    y = math.cos(ramc)
    x = -(math.sin(eps) * math.tan(lat) + math.cos(eps) * math.sin(ramc))

    asc = math.degrees(math.atan2(y, x))
    return asc % 360


# ─────────────────────────────────────────────
# Sidereal Conversion & Nakshatra
# ─────────────────────────────────────────────

def to_sidereal(tropical_lon: float, ayanamsa: float) -> dict:
    """Convert tropical longitude to Vedic sidereal."""
    sid = (tropical_lon - ayanamsa) % 360
    sign_idx = int(sid / 30)
    deg_in_sign = sid % 30
    deg_str = f"{int(deg_in_sign):02d}.{int((deg_in_sign % 1) * 60):02d}"
    return {
        "sign":     SIGNS[sign_idx],
        "degree":   deg_str,
        "lon":      sid,
        "sign_idx": sign_idx,
    }


def get_nakshatra(sidereal_lon: float) -> dict:
    """Return nakshatra name, lord, pada for a sidereal longitude."""
    nak_size = 360 / 27
    nak_idx  = int(sidereal_lon / nak_size) % 27
    within   = sidereal_lon % nak_size
    pada     = int(within / (nak_size / 4)) + 1
    name, lord, num = NAKSHATRAS[nak_idx]
    return {
        "nakshatra":      name,
        "nakshatra_lord": lord,
        "nakshatra_pada": pada,
        "nakshatra_num":  num,
    }


# ─────────────────────────────────────────────
# Dignity & Combust Checks
# ─────────────────────────────────────────────

def get_dignity(planet: str, sign: str) -> dict:
    """Check exaltation, debilitation, own-sign status."""
    return {
        "is_exalted":     sign == EXALTATION.get(planet),
        "is_debilitated": sign == DEBILITATION.get(planet),
        "is_own_sign":    sign in OWN_SIGNS.get(planet, []),
    }


def get_house(lagna_sign_idx: int, planet_sign_idx: int) -> int:
    """Whole-sign house number (1-12)."""
    return ((planet_sign_idx - lagna_sign_idx) % 12) + 1


def check_combust(planet: str, p_lon: float, sun_lon: float,
                  is_retro: bool) -> bool:
    """Check if planet is combust by the Sun."""
    if planet not in COMBUST_ORBS:
        return False
    orb = COMBUST_ORBS[planet]
    if planet in ("Mercury", "Venus") and is_retro:
        orb -= 2
    diff = abs((p_lon - sun_lon + 180) % 360 - 180)
    return diff <= orb


# ─────────────────────────────────────────────
# Vimshottari Dasha Computation
# ─────────────────────────────────────────────

def compute_vimshottari(moon_lon: float, birth_date: datetime) -> list:
    """
    Compute complete Vimshottari dasha periods from birth.

    Returns list of dicts:
    { dasha, start, end, mahadasha, antardasha }
    Dates formatted as DD/MM/YYYY strings.
    """
    nak_size = 360 / 27
    nak_idx  = int(moon_lon / nak_size) % 27
    _, birth_dasha_planet, _ = NAKSHATRAS[nak_idx]

    # Fraction of first nakshatra already elapsed at birth
    within_nak    = moon_lon % nak_size
    elapsed_frac  = within_nak / nak_size
    remaining_frac = 1.0 - elapsed_frac

    # Starting position in DASHA_SEQUENCE
    start_idx = DASHA_SEQUENCE.index(birth_dasha_planet)

    periods = []
    current_date = birth_date

    # Build mahadasha list (2 full cycles = ~240 years)
    maha_sequence = [
        DASHA_SEQUENCE[(start_idx + i) % 9] for i in range(18)
    ]

    is_first_maha = True
    for maha_planet in maha_sequence:
        maha_years = DASHA_YEARS[maha_planet]

        # Antardasha sequence starts from the maha planet itself
        maha_start_idx = DASHA_SEQUENCE.index(maha_planet)
        antar_sequence = [
            DASHA_SEQUENCE[(maha_start_idx + j) % 9] for j in range(9)
        ]

        antar_start = current_date
        for antar_planet in antar_sequence:
            antar_years = DASHA_YEARS[antar_planet]
            antar_days  = (maha_years * antar_years * 365.25) / 120

            # First mahadasha: ALL antardashas scaled by remaining nakshatra fraction
            if is_first_maha:
                antar_days *= remaining_frac

            antar_end = antar_start + timedelta(days=antar_days)

            periods.append({
                "dasha":      f"{PLANET_ABBR[maha_planet]}-{PLANET_ABBR[antar_planet]}",
                "start":      antar_start.strftime("%d/%m/%Y"),
                "end":        antar_end.strftime("%d/%m/%Y"),
                "mahadasha":  maha_planet,
                "antardasha": antar_planet,
            })

            antar_start = antar_end

        current_date = antar_start
        is_first_maha = False

        if (current_date - birth_date).days > 120 * 365:
            break

    return periods


def split_dasha_past_future(periods: list, birth_date: datetime) -> tuple:
    """
    Split the full dasha period list into:
      - past_periods: last 2-3 completed mahadasha ANTARDASHA periods
        (any period whose end date is before today)
      - future_periods: current + future periods
        (any period whose end date is today or later)

    We keep the last ~15 past antardasha periods so the LLM can answer
    questions about events in the past 10-15 years.

    Returns (past_periods, future_periods) as lists of dicts.
    """
    now = datetime.now(timezone.utc).replace(tzinfo=None)  # naive for comparison

    past = []
    future = []

    for p in periods:
        try:
            end_dt = datetime.strptime(p["end"], "%d/%m/%Y")
            start_dt = datetime.strptime(p["start"], "%d/%m/%Y")
            if end_dt < now:
                past.append(p)
            else:
                # Include periods that started in the past but haven't ended
                future.append(p)
        except Exception:
            future.append(p)

    # Keep only the last 15 completed antardasha periods for the past
    # (covers roughly 2-4 past mahadashas worth of detail)
    past_trimmed = past[-15:] if len(past) > 15 else past

    return past_trimmed, future


# ─────────────────────────────────────────────
# Vedic Aspect Rules
# ─────────────────────────────────────────────

def get_planet_aspects(planet_name: str, house: int) -> list:
    """
    Returns list of houses aspected by a planet using
    correct Vedic Jyotish rules.

    Standard 7th aspect: all planets
    Special aspects:
      Mars:    4th, 7th, 8th from its position
      Jupiter: 5th, 7th, 9th from its position
      Saturn:  3rd, 7th, 10th from its position
      Rahu:    5th, 7th, 9th (Parashari system)
      Ketu:    5th, 7th, 9th (Parashari system)
    """
    def house_from(base: int, offset: int) -> int:
        return ((base - 1 + offset - 1) % 12) + 1

    # All planets aspect 7th house from their position
    aspects = [house_from(house, 7)]

    special = {
        "Mars":    [4, 8],
        "Jupiter": [5, 9],
        "Saturn":  [3, 10],
        "Rahu":    [5, 9],
        "Ketu":    [5, 9],
    }

    for offset in special.get(planet_name, []):
        h = house_from(house, offset)
        if h not in aspects:
            aspects.append(h)

    return sorted(aspects)


def get_houses_aspecting(target_house: int,
                          planets: list) -> list:
    """
    Returns list of planets aspecting a given house.
    Uses correct Vedic aspect rules.
    """
    aspecting = []
    for p in planets:
        planet_aspects = get_planet_aspects(
            p['planet'], p['house']
        )
        if target_house in planet_aspects:
            aspecting.append({
                'planet': p['planet'],
                'from_house': p['house'],
                'sign': p['sign']
            })
    return aspecting


# ─────────────────────────────────────────────
# Planet Strength Scoring
# ─────────────────────────────────────────────

def compute_planet_strengths(planets: list,
                              lagna_sign: str) -> list:
    """
    Computes a simple strength score (0-100) for each planet.
    Used to identify the strongest planet in the chart.
    """
    DIGBALA = {
        "Sun": 10, "Mars": 10, "Jupiter": 1, "Mercury": 1,
        "Moon": 4, "Venus": 4, "Saturn": 7,
        "Rahu": 3, "Ketu": 9
    }

    scored = []
    for p in planets:
        score = 50  # base score

        if p.get("is_exalted"):       score += 25
        if p.get("is_own_sign"):      score += 20
        if p.get("is_debilitated"):   score -= 20
        if p.get("is_combust"):       score -= 15

        # Retrograde — adds strength (planet is closer to earth)
        if p.get("is_retrograde"):    score += 10

        # Digbala bonus
        if p["house"] == DIGBALA.get(p["planet"]):
            score += 10

        # Kendra (1,4,7,10) or Trikona (1,5,9) placement
        if p["house"] in [1, 4, 7, 10]:  score += 8
        if p["house"] in [5, 9]:          score += 8
        # Dusthana (6,8,12) placement
        if p["house"] in [6, 8, 12]:      score -= 8

        score = max(0, min(100, score))

        scored.append({
            **p,
            "dignity_rank": score,
            "strength_score": score,  # backward compat alias
        })

    # Sort and rank
    scored_sorted = sorted(scored,
                           key=lambda x: x["dignity_rank"],
                           reverse=True)
    for i, sp in enumerate(scored_sorted):
        sp["strength_rank"] = i + 1  # 1 = strongest

    return scored_sorted


# ─────────────────────────────────────────────
# Yoga Detection
# ─────────────────────────────────────────────

def detect_yogas(planets: list, lagna_sign: str) -> list:
    """
    Detects key Vedic yogas present in the chart.
    Returns list of detected yogas with descriptions.
    """
    yogas = []
    planet_map = {p["planet"]: p for p in planets}

    # --- Pancha Mahapurusha Yogas ---
    mars = planet_map.get("Mars")
    if mars and (mars.get("is_exalted") or mars.get("is_own_sign")):
        if mars["house"] in [1, 4, 7, 10]:
            yogas.append({
                "name": "Ruchaka Yoga",
                "planet": "Mars",
                "description": "Exalted/own Mars in kendra — "
                               "leadership, technical mastery, "
                               "strong willpower"
            })

    merc = planet_map.get("Mercury")
    if merc and (merc.get("is_exalted") or merc.get("is_own_sign")):
        if merc["house"] in [1, 4, 7, 10]:
            yogas.append({
                "name": "Bhadra Yoga",
                "planet": "Mercury",
                "description": "Exalted/own Mercury in kendra — "
                               "exceptional intellect, analytics, "
                               "technology, communication mastery"
            })

    jup = planet_map.get("Jupiter")
    if jup and (jup.get("is_exalted") or jup.get("is_own_sign")):
        if jup["house"] in [1, 4, 7, 10]:
            yogas.append({
                "name": "Hamsa Yoga",
                "planet": "Jupiter",
                "description": "Exalted/own Jupiter in kendra — "
                               "wisdom, teaching, spiritual growth"
            })

    ven = planet_map.get("Venus")
    if ven and (ven.get("is_exalted") or ven.get("is_own_sign")):
        if ven["house"] in [1, 4, 7, 10]:
            yogas.append({
                "name": "Malavya Yoga",
                "planet": "Venus",
                "description": "Exalted/own Venus in kendra — "
                               "artistic talent, luxury, relationships"
            })

    sat = planet_map.get("Saturn")
    if sat and (sat.get("is_exalted") or sat.get("is_own_sign")):
        if sat["house"] in [1, 4, 7, 10]:
            yogas.append({
                "name": "Shasha Yoga",
                "planet": "Saturn",
                "description": "Exalted/own Saturn in kendra — "
                               "discipline, authority, long-term success"
            })

    # --- Viparita Raja Yoga ---
    SIGN_LORDS_MAP = {
        "Aries": "Mars", "Taurus": "Venus", "Gemini": "Mercury", "Cancer": "Moon",
        "Leo": "Sun", "Virgo": "Mercury", "Libra": "Venus", "Scorpio": "Mars",
        "Sagittarius": "Jupiter", "Capricorn": "Saturn", "Aquarius": "Saturn",
        "Pisces": "Jupiter"
    }
    lagna_idx = SIGNS.index(lagna_sign)

    def _house_sign(h):
        return SIGNS[(lagna_idx + h - 1) % 12]

    dusthana_lords = {
        SIGN_LORDS_MAP[_house_sign(6)],
        SIGN_LORDS_MAP[_house_sign(8)],
        SIGN_LORDS_MAP[_house_sign(12)],
    }

    vry_planets = []
    for lord in dusthana_lords:
        p = planet_map.get(lord)
        if p and p["house"] in [6, 8, 12]:
            vry_planets.append(lord)

    if len(vry_planets) >= 2:
        yogas.append({
            "name": "Viparita Raja Yoga",
            "planet": ", ".join(vry_planets),
            "description": "Lords of dusthana houses placed in dusthana — "
                           "unexpected rise after struggles, gains through hidden means"
        })
    elif len(vry_planets) == 1:
        yogas.append({
            "name": "Partial Viparita Raja Yoga",
            "planet": vry_planets[0],
            "description": "One dusthana lord in dusthana — some benefit through "
                           "adversity, but not full Raja Yoga"
        })

    return yogas


# ─────────────────────────────────────────────
# Main: Compute Full Vedic Chart
# ─────────────────────────────────────────────

def compute_chart(dob: str, tob: str, lat: float,
                  lon: float, tz: float) -> dict:
    """
    Main entry point. Returns complete Vedic chart dict.

    Args:
        dob:  "YYYY-MM-DD"
        tob:  "HH:MM"
        lat:  float (North positive)
        lon:  float (East positive)
        tz:   float (UTC offset, e.g. 5.5 for IST)
    """
    # Parse birth datetime
    birth_dt = datetime.strptime(f"{dob} {tob}", "%Y-%m-%d %H:%M")
    utc_dt   = birth_dt - timedelta(hours=tz)

    # Skyfield time objects (today & tomorrow for retrograde check)
    t      = _ts.utc(utc_dt.year, utc_dt.month, utc_dt.day,
                     utc_dt.hour, utc_dt.minute, utc_dt.second)
    t_next = _ts.utc(utc_dt.year, utc_dt.month, utc_dt.day,
                     utc_dt.hour + 24, utc_dt.minute, utc_dt.second)

    earth = _eph["earth"]
    jd    = t.tt                          # Julian Day (TT)

    # Lahiri ayanamsa
    ayanamsa = lahiri_ayanamsa(jd)

    # GMST → LST → RAMC → Ascendant
    gmst_hours = t.gmst
    lst_hours  = (gmst_hours + lon / 15.0) % 24
    ramc_deg   = lst_hours * 15.0

    T_cent    = (jd - 2451545.0) / 36525.0
    obliquity = 23.439291 - 0.013004 * T_cent

    asc_tropical  = compute_ascendant(ramc_deg, lat, obliquity)
    lagna_sid     = to_sidereal(asc_tropical, ayanamsa)
    lagna_sign    = lagna_sid["sign"]
    lagna_sign_idx = lagna_sid["sign_idx"]
    lagna_nak     = get_nakshatra(lagna_sid["lon"])

    # Compute tropical ecliptic longitudes (today & next day)
    tropical_lons      = {}
    tropical_lons_next = {}

    for name, body_key in _SKYFIELD_BODIES.items():
        body = _eph[body_key]

        pos = earth.at(t).observe(body).apparent()
        _, ecl_lon, _ = pos.ecliptic_latlon(epoch=t)
        tropical_lons[name] = ecl_lon.degrees

        pos2 = earth.at(t_next).observe(body).apparent()
        _, ecl_lon2, _ = pos2.ecliptic_latlon(epoch=t)
        tropical_lons_next[name] = ecl_lon2.degrees

    # Rahu & Ketu (mean node)
    tropical_lons["Rahu"] = mean_rahu_longitude(jd)
    tropical_lons["Ketu"] = (tropical_lons["Rahu"] + 180) % 360

    # Build planet list
    sun_lon_sid = None
    planets     = []
    planet_order = [
        "Sun", "Moon", "Mars", "Mercury", "Jupiter",
        "Venus", "Saturn", "Rahu", "Ketu"
    ]

    for name in planet_order:
        trop    = tropical_lons[name]
        sid     = to_sidereal(trop, ayanamsa)
        nak     = get_nakshatra(sid["lon"])
        dignity = get_dignity(name, sid["sign"])

        # Retrograde detection
        is_retro = False
        if name in ("Rahu", "Ketu"):
            is_retro = True                     # nodes always retrograde
        elif name not in ("Sun", "Moon"):
            trop_next = tropical_lons_next.get(name)
            if trop_next is not None:
                diff = (trop_next - trop + 180) % 360 - 180
                is_retro = diff < 0

        if name == "Sun":
            sun_lon_sid = sid["lon"]

        planets.append({
            "planet":         name,
            "sign":           sid["sign"],
            "house":          get_house(lagna_sign_idx, sid["sign_idx"]),
            "degree":         sid["degree"],
            "lon":            sid["lon"],
            "is_retrograde":  is_retro,
            "is_exalted":     dignity["is_exalted"],
            "is_debilitated": dignity["is_debilitated"],
            "is_own_sign":    dignity["is_own_sign"],
            "is_combust":     False,
            "nakshatra":      nak["nakshatra"],
            "nakshatra_lord": nak["nakshatra_lord"],
            "nakshatra_pada": nak["nakshatra_pada"],
        })

    # Combust check
    for p in planets:
        if sun_lon_sid is not None and p["planet"] != "Sun":
            p["is_combust"] = check_combust(
                p["planet"], p["lon"], sun_lon_sid, p["is_retrograde"]
            )

    # Moon data for dasha
    moon     = next(p for p in planets if p["planet"] == "Moon")
    moon_lon = moon["lon"]

    # Vimshottari dasha — all periods
    all_dasha_periods = compute_vimshottari(moon_lon, birth_dt)

    # Split into past (completed) and future (current + upcoming)
    past_periods, future_periods = split_dasha_past_future(all_dasha_periods, birth_dt)

    # Houses (whole sign)
    houses = [
        {"house": i + 1, "sign": SIGNS[(lagna_sign_idx + i) % 12]}
        for i in range(12)
    ]

    # Add strength scores
    planets = compute_planet_strengths(planets, lagna_sign)

    # Find strongest planet
    strongest = max(planets, key=lambda x: x["strength_score"])

    # Detect yogas
    yogas = detect_yogas(planets, lagna_sign)

    chart = {
        "lagna":               lagna_sign,
        "lagna_degree":        lagna_sid["degree"],
        "lagna_nakshatra":     lagna_nak["nakshatra"],
        "moon_sign":           moon["sign"],
        "moon_nakshatra":      moon["nakshatra"],
        "moon_nakshatra_lord": moon["nakshatra_lord"],
        "planets":             planets,
        "houses":              houses,
        "vimshottari_dasha":   future_periods,       # current + future periods
        "past_vimshottari_dasha": past_periods,       # last ~15 completed antardasha periods
        "ayanamsa":            round(float(ayanamsa), 4),
        "computed_at":         datetime.now(timezone.utc).isoformat(),
        "strongest_planet":    strongest["planet"],
        "strongest_planet_score": strongest["strength_score"],
        "yogas":               yogas,
    }

    return _sanitize(chart)


# ─────────────────────────────────────────────
# Normalize for Analysis Engines
# ─────────────────────────────────────────────

def normalize_for_engines(chart: dict) -> dict:
    """
    Bridge function: converts chart output to the format expected
    by dasha_analysis.py, marriage_analysis.py, profession_analysis.py,
    and remedy_mapper.py.
    """
    basic = {
        "Lagan":     chart["lagna"],
        "Sign":      chart["moon_sign"],
        "Nakshatra": chart["moon_nakshatra"],
    }

    # Use future (current + upcoming) dasha periods for engine calculations
    dasha_source = chart.get("vimshottari_dasha", [])

    vdasa_rows = [
        [p["dasha"], p["start"], p["end"]]
        for p in dasha_source
    ]

    raw_blocks = [
        {
            "tables": [
                {
                    "key":     "vdasa",
                    "title":   "Vimshottari Dasha",
                    "headers": [
                        "Dasha-Antar Dasha",
                        "Begins From(DD/MM/YYYY)",
                        "Ends On(DD/MM/YYYY)"
                    ],
                    "rows": vdasa_rows,
                }
            ]
        }
    ]

    return {
        "basic":      basic,
        "planets":    chart["planets"],
        "houses":     chart["houses"],
        "raw_blocks": raw_blocks,
    }


# ─────────────────────────────────────────────
# Test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Computing chart with Skyfield (JPL DE421 ephemeris)...\n")
    chart = compute_chart(
        dob="1992-07-22",
        tob="09:21",
        lat=25.3167,
        lon=83.0105,
        tz=5.5
    )

    print(f"Lagna:     {chart['lagna']} ({chart['lagna_degree']})")
    print(f"Moon:      {chart['moon_sign']} / {chart['moon_nakshatra']}")
    print(f"Ayanamsa:  {chart['ayanamsa']} deg\n")

    print("PLANETS:")
    for p in chart["planets"]:
        flags = []
        if p["is_retrograde"]:  flags.append("(R)")
        if p["is_exalted"]:     flags.append("Exalted")
        if p["is_debilitated"]: flags.append("Debilitated")
        if p["is_combust"]:     flags.append("Combust")
        print(f"  {p['planet']:10s} H{p['house']:2d}  {p['sign']:15s} {p['degree']}  "
              f"Nak: {p['nakshatra']:22s} {' '.join(flags)}")

    print(f"\nPast dasha periods (last {len(chart['past_vimshottari_dasha'])}):")
    for d in chart["past_vimshottari_dasha"]:
        print(f"  {d['dasha']:10s}  {d['start']} -> {d['end']}")

    print(f"\nCurrent/Future dasha periods (first 5):")
    for d in chart["vimshottari_dasha"][:5]:
        print(f"  {d['dasha']:10s}  {d['start']} -> {d['end']}")

    norm = normalize_for_engines(chart)
    print(f"\nnormalize_for_engines() check:")
    print(f"  basic.Lagan:     {norm['basic']['Lagan']}")
    print(f"  planets count:   {len(norm['planets'])}")
    print(f"  dasha rows:      {len(norm['raw_blocks'][0]['tables'][0]['rows'])}")


# ─────────────────────────────────────────────
# Live Transit Computation (using Skyfield)
# ─────────────────────────────────────────────

def compute_current_transits() -> dict:
    """
    Computes today's planetary positions using Skyfield + DE421.
    Returns sidereal positions using Lahiri ayanamsa.
    Pure Python — no C compiler needed.
    """
    now = datetime.now(timezone.utc)
    t = _ts.utc(now.year, now.month, now.day,
                now.hour, now.minute, now.second)
    t_next = _ts.utc(now.year, now.month, now.day,
                     now.hour + 24, now.minute, now.second)

    jd = t.tt
    ayanamsa = lahiri_ayanamsa(jd)
    earth = _eph["earth"]

    transits = {}
    for name, body_key in _SKYFIELD_BODIES.items():
        body = _eph[body_key]
        pos = earth.at(t).observe(body).apparent()
        _, ecl_lon, _ = pos.ecliptic_latlon(epoch=t)
        tropical_lon = ecl_lon.degrees

        sid_lon = (tropical_lon - ayanamsa) % 360
        sign_idx = int(sid_lon / 30)
        degree = sid_lon % 30

        # Retrograde check
        is_retro = False
        if name not in ("Sun", "Moon"):
            pos2 = earth.at(t_next).observe(body).apparent()
            _, ecl_lon2, _ = pos2.ecliptic_latlon(epoch=t)
            diff = (ecl_lon2.degrees - tropical_lon + 180) % 360 - 180
            is_retro = diff < 0

        transits[name] = {
            "sign": SIGNS[sign_idx],
            "degree": f"{int(degree):02d}.{int((degree % 1) * 60):02d}",
            "is_retrograde": is_retro,
            "house_from_lagna": None,
        }

    # Rahu & Ketu
    rahu_trop = mean_rahu_longitude(jd)
    rahu_sid = (rahu_trop - ayanamsa) % 360
    rahu_sign_idx = int(rahu_sid / 30)
    transits["Rahu"] = {
        "sign": SIGNS[rahu_sign_idx],
        "degree": f"{int(rahu_sid % 30):02d}.{int(((rahu_sid % 30) % 1) * 60):02d}",
        "is_retrograde": True,
        "house_from_lagna": None,
    }

    ketu_sid = (rahu_sid + 180) % 360
    ketu_sign_idx = int(ketu_sid / 30)
    transits["Ketu"] = {
        "sign": SIGNS[ketu_sign_idx],
        "degree": f"{int(ketu_sid % 30):02d}.{int(((ketu_sid % 30) % 1) * 60):02d}",
        "is_retrograde": True,
        "house_from_lagna": None,
    }

    return transits


def get_transit_houses(transits: dict,
                       lagna_sign: str) -> dict:
    """
    Adds house number (from natal lagna) to each transit planet.
    """
    lagna_idx = SIGNS.index(lagna_sign)
    for planet, data in transits.items():
        sign_idx = SIGNS.index(data["sign"])
        house = ((sign_idx - lagna_idx) % 12) + 1
        data["house_from_lagna"] = house
    return transits


# ─────────────────────────────────────────────
# North Indian Chart SVG Generator  (JHora-style, house-fixed)
# ─────────────────────────────────────────────

def generate_chart_svg(chart_data: dict) -> str:
    """
    North Indian birth-chart SVG — house-fixed layout (JHora standard).
    House 1 (Ascendant) is ALWAYS at the top-center diamond.
    Houses proceed anti-clockwise.
    """

    lagna = chart_data["lagna"]
    planets = chart_data["planets"]
    lagna_sign_idx = SIGNS.index(lagna)

    ABBR = {
        "Sun": "Su", "Moon": "Mo", "Mars": "Ma",
        "Mercury": "Me", "Jupiter": "Ju", "Venus": "Ve",
        "Saturn": "Sa", "Rahu": "Ra", "Ketu": "Ke",
    }

    # build house → planet labels
    house_planets: dict = {i: [] for i in range(1, 13)}
    for p in planets:
        h = p.get("house", 1)
        abbr = ABBR.get(p["planet"], p["planet"][:2])
        label = f"({abbr})" if p.get("is_retrograde") else abbr
        house_planets[h].append(label)

    VB = 720

    GRID_LINES = [
        (2, 2, 718, 718),
        (718, 2, 2, 718),
        (360, 2, 718, 360),
        (718, 360, 360, 718),
        (360, 718, 2, 360),
        (2, 360, 360, 2),
    ]

    HOUSE_CENTERS = {
        1:  (360, 150),
        2:  (180, 100),
        3:  (80, 230),
        4:  (175, 360),
        5:  (80, 490),
        6:  (180, 620),
        7:  (360, 570),
        8:  (540, 620),
        9:  (640, 490),
        10: (545, 360),
        11: (640, 230),
        12: (540, 100),
    }

    SIGN_LABEL_POS = {
        1:  (360, 28),
        2:  (75, 28),
        3:  (24, 175),
        4:  (24, 360),
        5:  (24, 545),
        6:  (75, 698),
        7:  (360, 698),
        8:  (645, 698),
        9:  (698, 545),
        10: (698, 360),
        11: (698, 175),
        12: (645, 28),
    }

    BG       = "#1a1a2e"
    GRID_C   = "#6c5b7b"
    PLANET_C = "#e8e0f0"
    RETRO_C  = "#d4a017"
    SIGN_C   = "#7a6a8a"
    ASC_C    = "#ff4444"

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {VB} {VB}" width="100%" height="100%">',
        f'<rect x="2" y="2" width="716" height="716" '
        f'fill="{BG}" stroke="{GRID_C}" stroke-width="2.5" rx="4"/>',
    ]

    for x1, y1, x2, y2 in GRID_LINES:
        svg_parts.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{GRID_C}" stroke-width="1.5" stroke-linecap="round"/>'
        )

    for h in range(1, 13):
        sign_idx = (lagna_sign_idx + h - 1) % 12
        sign_num = sign_idx + 1
        sx, sy = SIGN_LABEL_POS[h]
        svg_parts.append(
            f'<text x="{sx}" y="{sy}" text-anchor="middle" '
            f'dominant-baseline="central" font-size="16" '
            f'font-weight="500" fill="{SIGN_C}">{sign_num}</text>'
        )

    for h in range(1, 13):
        cx, cy = HOUSE_CENTERS[h]
        items = []

        if h == 1:
            items.append(("As", ASC_C, "700"))

        for plabel in house_planets[h]:
            if plabel.startswith("("):
                items.append((plabel, RETRO_C, "600"))
            else:
                items.append((plabel, PLANET_C, "600"))

        if not items:
            continue

        n = len(items)
        line_gap = 24
        for i, (txt, colour, weight) in enumerate(items):
            y_off = (i - (n - 1) / 2) * line_gap
            svg_parts.append(
                f'<text x="{cx}" y="{cy + y_off}" '
                f'text-anchor="middle" dominant-baseline="central" '
                f'font-size="20" font-weight="{weight}" '
                f'fill="{colour}">{txt}</text>'
            )

    svg_parts.append("</svg>")
    return "\n".join(svg_parts)