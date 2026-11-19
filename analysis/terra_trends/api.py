"""Web API: rank every U.S. county for a business (uvicorn terra_trends.api:app)."""

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .pipeline.score_engine import predict

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    sector: str
    revenue: float
    employee_count: int
    founding_year: int
    horizon: Literal["1y", "3y", "5y"]
    # Smallest county ranked, in people. Omitted: the bundle's default. 0: rank every county.
    min_population: int | None = Field(default=None, ge=0)


@app.post("/analysis/predict")
def make_pred(request: PredictionRequest):
    try:
        return predict(
            request.sector,
            request.revenue,
            request.employee_count,
            request.founding_year,
            request.horizon,
            request.min_population,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
