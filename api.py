"""Loopback-only Iris prediction demo. Measurements are in centimetres."""

import math

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)
model = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_train, y_train)
app = FastAPI(title="Iris classification demo")


class Flower(BaseModel):
    measurements: list[float]


@app.post("/predict")
def predict(flower: Flower):
    x = flower.measurements
    if len(x) != 4 or not all(math.isfinite(v) and v > 0 for v in x):
        raise HTTPException(422, "Provide four positive finite measurements in cm")
    return {"species": str(data.target_names[model.predict([x])[0]])}
