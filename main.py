from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

import httpx
import joblib
import pandas as pd
from bson import ObjectId
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from database import hospitals_collection, users_collection

app = FastAPI(title="Disease Prediction & Hospital Recommendation API")

# Allow frontend (e.g., React) to call this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained ML model bundle once at startup
model_bundle = joblib.load("random_forest_model.pkl")
ml_model = model_bundle["model"]
VALID_SYMPTOMS: List[str] = model_bundle["symptoms"]


# ---------------- Helpers ----------------

def serialize_doc(doc: dict) -> dict:
    doc["id"] = str(doc.pop("_id"))
    return doc


def validate_object_id(user_id: str) -> ObjectId:
    if not ObjectId.is_valid(user_id):
        raise HTTPException(status_code=400, detail="Invalid user_id format")
    return ObjectId(user_id)


def log_user_history(user_id: Optional[str], event_type: str, data: Dict[str, Any]):
    if not user_id or not ObjectId.is_valid(user_id):
        return
    entry = {
        "type": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data": data,
    }
    users_collection.update_one(
        {"_id": ObjectId(user_id)},
        {
            "$push": {"history": entry},
            "$set": {"updated_at": datetime.now(timezone.utc).isoformat()},
        },
    )


def geocode_location(location_name: str):
    """Convert an address/city/pincode into (lat, lon) via OpenStreetMap Nominatim."""
    try:
        resp = httpx.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": location_name, "format": "json", "limit": 1},
            headers={"User-Agent": "hospital-recommendation-backend/1.0"},
            timeout=5.0,
        )
        results = resp.json()
        if results:
            return float(results[0]["lat"]), float(results[0]["lon"])
    except Exception:
        return None
    return None


# ---------------- Pydantic Schemas ----------------

class SymptomRequest(BaseModel):
    symptoms: List[str] = Field(..., min_length=1, examples=[["high_fever", "chills", "headache", "sweating"]])
    user_id: Optional[str] = None


class HospitalRecommendRequest(BaseModel):
    latitude: Optional[float] = Field(None, ge=-90, le=90, examples=[22.5726])
    longitude: Optional[float] = Field(None, ge=-180, le=180, examples=[88.3639])
    location_name: Optional[str] = Field(None, examples=["Kolkata, West Bengal"])
    max_distance_km: float = Field(25.0, gt=0, le=500)
    limit: int = Field(10, ge=1, le=50)
    user_id: Optional[str] = None


class UserCreate(BaseModel):
    name: str
    email: str
    age: Optional[int] = None
    gender: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None


class UserUpdate(BaseModel):
    name: Optional[str] = None
    email: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    add_history_entry: Optional[Dict[str, Any]] = None


# ---------------- 1 & 2. Hospital Recommendation Endpoints ----------------

@app.post("/hospitals/recommend")
def recommend_hospitals(req: HospitalRecommendRequest):
    lat, lon = req.latitude, req.longitude

    # Geocode text input if lat/lon were not directly supplied
    if (lat is None or lon is None) and req.location_name:
        coords = geocode_location(req.location_name)
        if coords:
            lat, lon = coords

    if lat is None and lon is None and not req.location_name:
        raise HTTPException(
            status_code=400,
            detail="Provide either latitude & longitude, or location_name.",
        )

    match_filter: Dict[str, Any] = {}

    hospitals = []

    # Primary: MongoDB geospatial $geoNear query
    if lat is not None and lon is not None:
        pipeline = [
            {
                "$geoNear": {
                    "near": {"type": "Point", "coordinates": [lon, lat]},
                    "distanceField": "distance_meters",
                    "maxDistance": req.max_distance_km * 1000,
                    "spherical": True,
                    "query": match_filter,
                }
            },
            {"$limit": req.limit},
        ]
        for doc in hospitals_collection.aggregate(pipeline):
            dist_km = round(doc.pop("distance_meters", 0) / 1000, 2)
            item = serialize_doc(doc)
            item["distance_km"] = dist_km
            hospitals.append(item)

    # Fallback: text search by district / state / location / pincode
    if not hospitals and req.location_name:
        query = {
            **match_filter,
            "$or": [
                {"district": {"$regex": req.location_name, "$options": "i"}},
                {"state": {"$regex": req.location_name, "$options": "i"}},
                {"location": {"$regex": req.location_name, "$options": "i"}},
                {"pincode": {"$regex": req.location_name, "$options": "i"}},
            ],
        }
        for doc in hospitals_collection.find(query).limit(req.limit):
            hospitals.append(serialize_doc(doc))

    response = {
        "search_coordinates": {"latitude": lat, "longitude": lon} if lat is not None else None,
        "location_name": req.location_name,
        "count": len(hospitals),
        "hospitals": hospitals,
    }

    # Automatically save search to user history if user_id is provided
    log_user_history(
        req.user_id,
        "hospital_search",
        {
            "location_name": req.location_name,
            "coordinates": response["search_coordinates"],
            "recommended_hospitals": [h["name"] for h in hospitals[:5]],
        },
    )

    return response


# ---------------- 3. Disease Prediction Endpoints ----------------

@app.get("/symptoms")
def get_available_symptoms():
    """Returns the 32 symptoms expected by the trained ML model."""
    return {"count": len(VALID_SYMPTOMS), "symptoms": VALID_SYMPTOMS}


@app.post("/predict")
def predict_disease(req: SymptomRequest):
    normalized = [s.strip().lower() for s in req.symptoms]
    invalid = [s for s in normalized if s not in VALID_SYMPTOMS]
    if invalid:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "Unknown symptoms provided",
                "invalid_symptoms": invalid,
                "valid_symptoms_endpoint": "/symptoms",
            },
        )

    # Build 1-row feature vector matching model training columns
    feature_row = [1 if symptom in normalized else 0 for symptom in VALID_SYMPTOMS]
    input_df = pd.DataFrame([feature_row], columns=VALID_SYMPTOMS)

    predicted_disease = str(ml_model.predict(input_df)[0])
    probabilities = ml_model.predict_proba(input_df)[0]

    ranked = sorted(
        zip(ml_model.classes_, probabilities),
        key=lambda x: x[1],
        reverse=True,
    )
    top_predictions = [
        {"disease": str(disease), "confidence %": round(float(prob), 4)*100}
        for disease, prob in ranked[:3]
    ]

    result = {
        "selected_symptoms": normalized,
        "predicted_disease": predicted_disease,
        "confidence %": top_predictions[0]["confidence %"],
        "top_predictions": top_predictions,
    }

    # Automatically save prediction to user history if user_id is provided
    log_user_history(req.user_id, "disease_prediction", result)

    return result


# ---------------- 4 & 5. Users & History Endpoints ----------------

@app.post("/users")
def create_user(user: UserCreate):
    now = datetime.now(timezone.utc).isoformat()
    doc = {
        **user.model_dump(),
        "history": [],
        "created_at": now,
        "updated_at": now,
    }
    res = users_collection.insert_one(doc)
    doc["_id"] = res.inserted_id
    return serialize_doc(doc)


@app.put("/users/{user_id}")
def update_user(user_id: str, payload: UserUpdate):
    oid = validate_object_id(user_id)
    update_fields = payload.model_dump(exclude_none=True)
    history_entry = update_fields.pop("add_history_entry", None)

    update_ops: Dict[str, Any] = {}
    update_fields["updated_at"] = datetime.now(timezone.utc).isoformat()
    update_ops["$set"] = update_fields

    if history_entry is not None:
        update_ops["$push"] = {
            "history": {
                "type": history_entry.get("type", "manual_entry"),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "data": history_entry,
            }
        }

    result = users_collection.update_one({"_id": oid}, update_ops)
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail="User not found")

    updated = users_collection.find_one({"_id": oid})
    return serialize_doc(updated)


@app.get("/users/{user_id}")
def get_user(user_id: str):
    oid = validate_object_id(user_id)
    user = users_collection.find_one({"_id": oid})
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return serialize_doc(user)


@app.get("/users/{user_id}/history")
def get_user_history(user_id: str):
    oid = validate_object_id(user_id)
    user = users_collection.find_one(
        {"_id": oid},
        {"name": 1, "email": 1, "history": 1},
    )
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    history = user.get("history", [])
    return {
        "user_id": str(user["_id"]),
        "name": user.get("name"),
        "email": user.get("email"),
        "total_records": len(history),
        "history": list(reversed(history)),  # Most recent first
    }