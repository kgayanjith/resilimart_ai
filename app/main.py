from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from fastapi import FastAPI
from app.schemas import (
    PredictRequest,
    PredictResponse,
    BatchRequest,
    BatchResponse,
    BatchResult
)
from app.geo import haversine, haversine_matrix
from app.predictor import predict_both, predict_many, risk_level

RADIUS_KM = 500
COLOMBO = ZoneInfo("Asia/Colombo")

app = FastAPI(title="ResiliMart AI Service")

def now_colombo():
    return datetime.now(COLOMBO)

def lead_days(shipment_date, estimated_arrival):
    return (estimated_arrival.date() - shipment_date.date()).days

def label(title, dtype):
    if title:
        return f"{title} ({dtype})"
    return dtype

def affected_message(title, dtype, distance, lead, days):
    return f"{label(title, dtype)}, {distance:,.0f} km from your vessel, {lead} day trip. Predicted delay {days} days."

def far_message(title, dtype, distance):
    return f"No disruption within {RADIUS_KM} km of your vessel. Nearest is {label(title, dtype)}, {distance:,.0f} km away."

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    lead = lead_days(req.shipment.shipment_date, req.shipment.estimated_arrival)
    d = req.disruption

    distance = haversine(req.shipment.lat, req.shipment.lon, d.lat, d.lon)

    if distance > RADIUS_KM:
        return PredictResponse(
            affected=False,
            message=far_message(d.title, d.type, distance),
            distance_km=round(distance, 1),
            lead_time_days=lead,
            predicted_delay_days=0,
            risk_level="None",
            predicted_at=now_colombo()
        )

    custom_days, sklearn_days, final_days = predict_both(d.type, lead)

    return PredictResponse(
        affected=True,
        message=affected_message(d.title, d.type, distance, lead, final_days),
        disruption_title=d.title,
        disruption_type=d.type,
        distance_km=round(distance, 1),
        lead_time_days=lead,
        custom_delay_days=custom_days,
        sklearn_delay_days=sklearn_days,
        predicted_delay_days=final_days,
        risk_level=risk_level(final_days),
        predicted_at=now_colombo()
    )

@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    stamp = now_colombo()

    if len(req.shipments) == 0:
        return BatchResponse(results=[])

    leads = np.array([lead_days(s.shipment_date, s.estimated_arrival) for s in req.shipments])

    if len(req.disruptions) == 0:
        return BatchResponse(results=[
            BatchResult(
                shipment_id=s.id,
                affected=False,
                message="No active disruptions reported.",
                lead_time_days=int(leads[i]),
                predicted_delay_days=0,
                risk_level="None",
                predicted_at=stamp
            )
            for i, s in enumerate(req.shipments)
        ])

    by_type = {}
    for t in set(d.type for d in req.disruptions):
        by_type[t] = predict_many(t, leads)

    final_matrix = np.column_stack([by_type[d.type][2] for d in req.disruptions])

    ship_lat = np.array([s.lat for s in req.shipments])
    ship_lon = np.array([s.lon for s in req.shipments])
    dis_lat = np.array([d.lat for d in req.disruptions])
    dis_lon = np.array([d.lon for d in req.disruptions])

    distances = haversine_matrix(ship_lat, ship_lon, dis_lat, dis_lon)
    near = distances <= RADIUS_KM
    scores = np.where(near, final_matrix, -1.0)
    best_idx = scores.argmax(axis=1)
    nearest_idx = distances.argmin(axis=1)

    results = []
    for i, s in enumerate(req.shipments):
        j = int(best_idx[i])
        if scores[i, j] < 0:
            k = int(nearest_idx[i])
            n = req.disruptions[k]
            results.append(BatchResult(
                shipment_id=s.id,
                affected=False,
                message=far_message(n.title, n.type, float(distances[i, k])),
                lead_time_days=int(leads[i]),
                predicted_delay_days=0,
                risk_level="None",
                predicted_at=stamp
            ))
        else:
            d = req.disruptions[j]
            custom_arr, sklearn_arr, final_arr = by_type[d.type]
            final_days = float(final_arr[i])
            distance = float(distances[i, j])
            results.append(BatchResult(
                shipment_id=s.id,
                affected=True,
                message=affected_message(d.title, d.type, distance, int(leads[i]), final_days),
                disruption_id=d.id,
                disruption_title=d.title,
                disruption_type=d.type,
                distance_km=round(distance, 1),
                lead_time_days=int(leads[i]),
                custom_delay_days=float(custom_arr[i]),
                sklearn_delay_days=float(sklearn_arr[i]),
                predicted_delay_days=final_days,
                risk_level=risk_level(final_days),
                predicted_at=stamp
            ))

    return BatchResponse(results=results)