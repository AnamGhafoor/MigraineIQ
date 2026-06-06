# app/app.py
from __future__ import annotations

import sys
from pathlib import Path

# -----------------------------
# Make project root importable
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import re
import csv
from datetime import date, datetime

from flask import (
    Flask, render_template, request,
    redirect, url_for, session, Response
)
from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy

from src.predict import predict_migraine
from src.weather import get_weather_and_aqi

DB_PATH = PROJECT_ROOT / "app" / "migraine_app.db"

WEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
DEFAULT_CITY = "Lahore"

app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-secret"
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DB_PATH}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
db = SQLAlchemy(app)

DISCLAIMER = (
    "This application is for awareness and self-reflection only. "
    "It does NOT provide medical diagnosis or treatment."
)

# ==================================================
# DB MODELS
# ==================================================
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)

    name = db.Column(db.String(80), nullable=False)
    age = db.Column(db.Integer, nullable=False)
    sex = db.Column(db.String(20), nullable=False)
    weight = db.Column(db.Float, nullable=False)
    eyesight = db.Column(db.Integer, nullable=False)


class MigraineLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=False)
    log_date = db.Column(db.Date, default=date.today, nullable=False)

    headache = db.Column(db.Boolean, nullable=False)
    intensity = db.Column(db.Integer)
    triggers = db.Column(db.String(255))

    temperature = db.Column(db.Float)
    weather = db.Column(db.String(80))
    airq = db.Column(db.Integer)
    screen_time = db.Column(db.Float)


with app.app_context():
    db.create_all()


# ==================================================
# HELPERS
# ==================================================
def current_user():
    uid = session.get("user_id")
    return db.session.get(User, uid) if uid else None


def month_start_end(year: int, month: int):
    """Return (start_date, end_date_exclusive) for SQL filtering."""
    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1)
    else:
        end = date(year, month + 1, 1)
    return start, end


def normalize_trigger_text(s: str) -> list[str]:
    """Split triggers string into normalized tokens."""
    if not s:
        return []
    parts = re.split(r"[,;/|]+", s.lower())
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        p = re.sub(r"\s+", " ", p)
        out.append(p)
    return out


def safe_int(value: str | None) -> int | None:
    """Parse int safely (handles '', None, spaces)."""
    if value is None:
        return None
    s = str(value).strip()
    if s == "":
        return None
    # allow only digits
    if s.isdigit():
        return int(s)
    return None


def safe_float(value: str | None) -> float | None:
    """Parse float safely (handles '', None, spaces)."""
    if value is None:
        return None
    s = str(value).strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


# ==================================================
# ROUTES
# ==================================================
@app.route("/", methods=["GET", "POST"])
def log_day():
    user = current_user()
    if not user:
        return redirect(url_for("login"))

    if request.method == "GET":
        return render_template("index.html", user=user, disclaimer=DISCLAIMER)

    # -----------------------------
    # ✅ SAFE form extraction (FIX)
    # -----------------------------
    headache = (request.form.get("headache") == "yes")

    # Intensity can be empty even if headache=yes -> do NOT crash
    intensity = safe_int(request.form.get("intensity"))
    if not headache:
        intensity = None

    # Triggers can be anything -> keep as clean string
    triggers = (request.form.get("triggers") or "").strip()[:255]

    # Optional field from your UI; we don’t store it in DB yet, but it won’t crash
    symptoms = (request.form.get("symptoms") or "").strip()

    # Weather + AQI (auto)
    # If key is missing, your src.weather should handle or you can default.
    temp, weather_desc, aqi, aqi_label = get_weather_and_aqi(DEFAULT_CITY, WEATHER_API_KEY)

    # Screen time placeholder (until you connect real device data)
    screen_time = round(max(0.0, user.eyesight * 1.2), 1)

    # Save log
    log = MigraineLog(
        user_id=user.id,
        headache=headache,
        intensity=intensity,
        triggers=triggers,
        temperature=temp,
        weather=weather_desc,
        airq=aqi,
        screen_time=screen_time,
    )
    db.session.add(log)
    db.session.commit()

    # Predict only if headache
    prediction = None
    if headache:
        # Build a minimal input dictionary for your model
        # (kept consistent with your earlier pipeline)
        prediction = predict_migraine({
            "age": user.age,
            "sleep_quality": max(1, 10 - user.eyesight),
            "stress_level": 6,
            "screen_time_hours": screen_time,
            "airq": aqi,
            # You can add more features later if your model expects them
        })

    return render_template(
        "result.html",
        user=user,
        headache=headache,
        prediction=prediction,
        temp=temp,
        weather=weather_desc,
        airq=aqi,
        aqi_label=aqi_label,
        city=DEFAULT_CITY,
        screen_time=screen_time,
        disclaimer=DISCLAIMER,
        # optional (won’t break templates if unused)
        symptoms=symptoms,
        triggers=triggers,
        intensity=intensity,
    )


# -----------------------------
# REPORTS (MONTHLY)
# -----------------------------
@app.route("/reports", methods=["GET"])
def reports():
    user = current_user()
    if not user:
        return redirect(url_for("login"))

    today = date.today()
    year = int(request.args.get("year", today.year))
    month = int(request.args.get("month", today.month))

    start, end = month_start_end(year, month)

    logs = (
        MigraineLog.query
        .filter(MigraineLog.user_id == user.id)
        .filter(MigraineLog.log_date >= start)
        .filter(MigraineLog.log_date < end)
        .order_by(MigraineLog.log_date.asc())
        .all()
    )

    total_days = len(logs)
    headache_days = sum(1 for r in logs if r.headache)

    intensities = [r.intensity for r in logs if r.headache and r.intensity is not None]
    avg_intensity = round(sum(intensities) / len(intensities), 2) if intensities else None

    trigger_counts: dict[str, int] = {}
    for r in logs:
        for t in normalize_trigger_text(r.triggers or ""):
            trigger_counts[t] = trigger_counts.get(t, 0) + 1
    top_triggers = sorted(trigger_counts.items(), key=lambda x: x[1], reverse=True)[:5]

    temps = [r.temperature for r in logs if r.temperature is not None]
    aqis = [r.airq for r in logs if r.airq is not None]
    screens = [r.screen_time for r in logs if r.screen_time is not None]

    avg_temp = round(sum(temps) / len(temps), 2) if temps else None
    avg_aqi = round(sum(aqis) / len(aqis), 2) if aqis else None
    avg_screen = round(sum(screens) / len(screens), 2) if screens else None

    month_name = datetime(year, month, 1).strftime("%B %Y")

    return render_template(
        "reports.html",
        user=user,
        disclaimer=DISCLAIMER,
        logs=logs,
        year=year,
        month=month,
        month_name=month_name,
        total_days=total_days,
        headache_days=headache_days,
        avg_intensity=avg_intensity,
        top_triggers=top_triggers,
        avg_temp=avg_temp,
        avg_aqi=avg_aqi,
        avg_screen=avg_screen,
    )


@app.route("/reports/export", methods=["GET"])
def reports_export():
    user = current_user()
    if not user:
        return redirect(url_for("login"))

    today = date.today()
    year = int(request.args.get("year", today.year))
    month = int(request.args.get("month", today.month))

    start, end = month_start_end(year, month)

    logs = (
        MigraineLog.query
        .filter(MigraineLog.user_id == user.id)
        .filter(MigraineLog.log_date >= start)
        .filter(MigraineLog.log_date < end)
        .order_by(MigraineLog.log_date.asc())
        .all()
    )

    from io import StringIO
    sio = StringIO()
    w = csv.writer(sio)

    w.writerow(["log_date", "headache", "intensity", "triggers", "temperature", "weather", "airq", "screen_time"])
    for r in logs:
        w.writerow([
            r.log_date.isoformat(),
            int(bool(r.headache)),
            r.intensity if r.intensity is not None else "",
            r.triggers or "",
            r.temperature if r.temperature is not None else "",
            r.weather or "",
            r.airq if r.airq is not None else "",
            r.screen_time if r.screen_time is not None else "",
        ])

    filename = f"migraine_report_{year}_{month:02d}.csv"
    return Response(
        sio.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


# -----------------------------
# AUTH
# -----------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html", disclaimer=DISCLAIMER)

    email = (request.form.get("email") or "").lower().strip()
    password = request.form.get("password") or ""

    user = User.query.filter_by(email=email).first()
    if user and check_password_hash(user.password_hash, password):
        session["user_id"] = user.id
        return redirect(url_for("log_day"))

    return "Invalid login"


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html", disclaimer=DISCLAIMER)

    email = (request.form.get("email") or "").lower().strip()

    user = User(
        email=email,
        password_hash=generate_password_hash(request.form.get("password") or ""),
        name=(request.form.get("name") or "").strip(),
        age=safe_int(request.form.get("age")) or 18,
        sex=(request.form.get("sex") or "other").strip(),
        weight=safe_float(request.form.get("weight")) or 0.0,
        eyesight=safe_int(request.form.get("eyesight")) or 5,
    )

    db.session.add(user)
    db.session.commit()
    session["user_id"] = user.id
    return redirect(url_for("log_day"))


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)

#http://127.0.0.1:5000/login