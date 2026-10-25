from fastapi import FastAPI
from .pipeline.score_engine import predict
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .paths import MERGED_DATA_PATH, STATIC_FORECASTS_PATH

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
    econ_data = MERGED_DATA_PATH
    static_forecasts_path = STATIC_FORECASTS_PATH
    return predict(
        request.sector,
        request.revenue,
        request.employee_count,
        request.founding_year,
        econ_data,
        static_forecasts_path,
        request.horizon,
    )
