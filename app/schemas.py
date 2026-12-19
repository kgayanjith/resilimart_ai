from datetime import datetime
from typing import Literal, List, Optional
from pydantic import BaseModel, Field

class Shipment(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    shipment_date: datetime
    estimated_arrival: datetime

class Disruption(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    type: Literal["Port Congestion", "Geopolitical Conflict", "Severe Weather"]
    title: Optional[str] = None

class PredictRequest(BaseModel):
    shipment: Shipment
    disruption: Disruption

class PredictResponse(BaseModel):
    affected: bool
    message: str
    disruption_title: Optional[str] = None
    disruption_type: Optional[str] = None
    distance_km: float
    lead_time_days: int
    custom_delay_days: float = 0
    sklearn_delay_days: float = 0
    predicted_delay_days: float
    risk_level: str
    predicted_at: datetime

class BatchShipment(BaseModel):
    id: int
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    shipment_date: datetime
    estimated_arrival: datetime

class BatchDisruption(BaseModel):
    id: int
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    type: Literal["Port Congestion", "Geopolitical Conflict", "Severe Weather"]
    title: Optional[str] = None

class BatchRequest(BaseModel):
    shipments: List[BatchShipment]
    disruptions: List[BatchDisruption]

class BatchResult(BaseModel):
    shipment_id: int
    affected: bool
    message: str
    disruption_id: Optional[int] = None
    disruption_title: Optional[str] = None
    disruption_type: Optional[str] = None
    distance_km: Optional[float] = None
    lead_time_days: int
    custom_delay_days: float = 0
    sklearn_delay_days: float = 0
    predicted_delay_days: float
    risk_level: str
    predicted_at: datetime

class BatchResponse(BaseModel):
    results: List[BatchResult]