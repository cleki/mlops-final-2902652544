from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

model = None


@asynccontextmanager
async def lifespan(app):
    # load the model only once when the server starts
    global model
    model = joblib.load("model.joblib")
    yield


app = FastAPI(lifespan=lifespan)


class Machine(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(machine: Machine):
    X = pd.DataFrame([machine.model_dump()])
    pred = model.predict(X)[0]
    prob = model.predict_proba(X)[0][1]
    return {"prediction": int(pred), "probability_of_failure": round(float(prob), 4)}
