from fastapi import FastAPI, HTTPException
from .pipeline.score_engine import predict
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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
    horizon: str


@app.post("/analysis/predict")
def make_pred(request: PredictionRequest):
    try:
        return predict(
            request.sector,
            request.revenue,
            request.employee_count,
            request.founding_year,
            request.horizon,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
