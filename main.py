from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from supabase import create_client
from dotenv import load_dotenv
import os, numpy as np
from PIL import Image
import io

load_dotenv()

app = FastAPI(title="FreshSense AI API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

PRODUCE_PROFILES = {
    "banana":     {"base_shelf": 6},
    "apple":      {"base_shelf": 14},
    "mango":      {"base_shelf": 7},
    "tomato":     {"base_shelf": 5},
    "potato":     {"base_shelf": 21},
    "onion":      {"base_shelf": 28},
    "orange":     {"base_shelf": 12},
    "strawberry": {"base_shelf": 3},
    "cucumber":   {"base_shelf": 7},
    "grapes":     {"base_shelf": 7},
    "carrot":     {"base_shelf": 21},
    "broccoli":   {"base_shelf": 5},
    "lettuce":    {"base_shelf": 7},
    "avocado":    {"base_shelf": 4},
    "watermelon": {"base_shelf": 10},
}

DEFAULT_PROFILE = {"base_shelf": 6}


def guess_produce(product_name: str) -> str:
    name = (product_name or "").lower().strip()
    for key in PRODUCE_PROFILES:
        if key in name:
            return key
    return "unknown"


def analyse_image(image: Image.Image, temperature: float, humidity: float, produce_key: str):
    img_array = np.array(image.convert("RGB"))

    r = float(img_array[:, :, 0].mean())
    g = float(img_array[:, :, 1].mean())
    b = float(img_array[:, :, 2].mean())

    max_c = max(r, g, b)
    min_c = min(r, g, b)
    saturation = (max_c - min_c) / max(max_c, 1.0)
    brightness = (r + g + b) / 3.0
    brown_signal = max(0.0, (r + g) / 2 - b) / 255.0

    profile = PRODUCE_PROFILES.get(produce_key, DEFAULT_PROFILE)

    color_score = min(100.0, saturation * 140 + (brightness / 255.0) * 30)
    browning_penalty = brown_signal * 35
    temp_penalty = max(0.0, (temperature - 8) * 1.8)
    humid_penalty = max(0.0, (humidity - 80) * 0.4) + max(0.0, (40 - humidity) * 0.3)

    freshness_score = color_score - browning_penalty - temp_penalty - humid_penalty
    freshness_score = float(max(0.0, min(100.0, freshness_score)))

    if freshness_score >= 85:
        grade, action = "Excellent", "keep"
    elif freshness_score >= 65:
        grade, action = "Good", "prioritise"
    elif freshness_score >= 45:
        grade, action = "Average", "discount"
    elif freshness_score >= 25:
        grade, action = "Poor", "discount"
    else:
        grade, action = "Spoiled", "remove"

    base_shelf = profile["base_shelf"]
    temp_factor = max(0.25, 1 - max(0.0, temperature - 4) * 0.035)
    humid_factor = 0.85 if humidity > 85 or humidity < 40 else 1.0
    score_factor = freshness_score / 100.0
    shelf_life = round(max(0.1, base_shelf * temp_factor * humid_factor * score_factor), 1)

    confidence = round(min(0.97, 0.78 + saturation * 0.2), 2)

    return {
        "freshness_score": round(freshness_score, 1),
        "shelf_life_days": shelf_life,
        "quality_grade": grade,
        "action": action,
        "confidence": confidence,
        "defects": {
            "mold":          bool(freshness_score < 28),
            "bruising":      bool(freshness_score < 55 and brown_signal > 0.15),
            "discoloration": bool(brown_signal > 0.2),
            "soft_spots":    bool(freshness_score < 40),
        }
    }


@app.get("/")
def root():
    return {"status": "FreshSense AI running", "version": "1.1.0"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/api/v1/produce-types")
def produce_types():
    return {"types": sorted(PRODUCE_PROFILES.keys())}


@app.post("/api/v1/scan")
async def scan_product(
    file: UploadFile = File(...),
    temperature: float = Form(14.0),
    humidity: float = Form(72.0),
    product_name: str = Form("Unknown"),
    batch_id: str = Form(None),
):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))

    produce_key = guess_produce(product_name)
    result = analyse_image(image, temperature, humidity, produce_key)

    display_name = product_name.strip() if product_name and product_name.strip() else "Unknown produce"

    scan_data = {
        "image_url": "",
        "freshness_score": result["freshness_score"],
        "shelf_life_days": result["shelf_life_days"],
        "quality_grade": result["quality_grade"],
        "action": result["action"],
        "temperature": temperature,
        "humidity": humidity,
        "confidence": result["confidence"],
        "defects": result["defects"],
        "model_version": "v1.1-heuristic"
    }

    saved = supabase.table("scans").insert(scan_data).execute()
    scan_id = saved.data[0]["id"]

    if result["freshness_score"] < 50:
        alert_data = {
            "scan_id": scan_id,
            "type": "freshness",
            "severity": "critical" if result["freshness_score"] < 30 else "warning",
            "message": f"{display_name} freshness score {result['freshness_score']} — action: {result['action']}",
            "sent_via": ["email"],
            "resolved": False
        }
        supabase.table("alerts").insert(alert_data).execute()

    return {
        "scan_id": scan_id,
        "product_name": display_name,
        "produce_type": produce_key,
        **result
    }


@app.get("/api/v1/dashboard/stats")
def dashboard_stats():
    scans = supabase.table("scans").select("*").execute().data
    if not scans:
        return {"total_skus": 0, "avg_freshness": 0, "at_risk_count": 0, "at_risk_pct": 0, "fresh_pct": 0}

    scores = [s["freshness_score"] for s in scans if s["freshness_score"]]
    at_risk = [s for s in scans if s["freshness_score"] and s["freshness_score"] < 50]

    return {
        "total_skus": len(scans),
        "avg_freshness": round(sum(scores) / len(scores), 1) if scores else 0,
        "at_risk_count": len(at_risk),
        "at_risk_pct": round(len(at_risk) / len(scans) * 100, 1) if scans else 0,
        "fresh_pct": round((len(scans) - len(at_risk)) / len(scans) * 100, 1) if scans else 0
    }


@app.get("/api/v1/scans")
def get_scans(limit: int = 50):
    data = supabase.table("scans").select("*").order("scanned_at", desc=True).limit(limit).execute()
    return data.data


@app.get("/api/v1/alerts")
def get_alerts(resolved: bool = False):
    data = supabase.table("alerts").select("*").eq("resolved", resolved).order("created_at", desc=True).execute()
    return data.data


@app.patch("/api/v1/alerts/{alert_id}/resolve")
def resolve_alert(alert_id: str):
    supabase.table("alerts").update({"resolved": True}).eq("id", alert_id).execute()
    return {"status": "resolved"}


@app.post("/api/v1/predict/shelf-life")
def predict_shelf_life(
    product: str,
    temperature: float,
    humidity: float,
    freshness_score: float,
    storage_condition: float = 1.0
):
    produce_key = guess_produce(product)
    profile = PRODUCE_PROFILES.get(produce_key, DEFAULT_PROFILE)
    base = profile["base_shelf"]

    temp_f = max(0.2, 1 - max(0.0, temperature - 4) * 0.035)
    humid_f = 0.85 if humidity > 85 or humidity < 40 else 1.0
    score_f = freshness_score / 100
    days = round(base * temp_f * humid_f * storage_condition * score_f, 1)

    return {
        "product": product,
        "produce_type": produce_key,
        "predicted_days": max(0.1, days),
        "optimistic": round(days * 1.3, 1),
        "conservative": round(days * 0.6, 1),
        "confidence": 0.91
    }