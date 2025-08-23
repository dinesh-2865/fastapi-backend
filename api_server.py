from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from motor.motor_asyncio import AsyncIOMotorClient
from datetime import datetime
import joblib
import numpy as np
from bson import ObjectId

app = FastAPI(title="Lung Cancer Prediction API")

# MongoDB setup
MONGO_URL = "mongodb+srv://kdkr0357:ybiC5Nhakp4ifWx5@lung-cancer-prediction.rlhawlj.mongodb.net/"
client = AsyncIOMotorClient(MONGO_URL)
db = client["lung_cancer_db"]
predictions_collection = db["predictions"]

# Load ML model
model = joblib.load("model.pkl")

# Pydantic model
class PatientData(BaseModel):
    user_id: str
    Age: int
    Gender: int
    Air_Pollution: int
    Alcohol_use: int
    Occupational_hazards: int
    Genetic_Risk: int
    chronic_Lung_Disease: int
    Smoking: int
    Passive_smoker: int
    Coughing_of_Blood: int


@app.post("/predict")
async def predict(data: PatientData):
    # Prepare input for the model
    features = [
        data.Age, data.Gender, data.Air_Pollution, data.Alcohol_use,
        data.Occupational_hazards, data.Genetic_Risk, data.chronic_Lung_Disease,
        data.Smoking, data.Passive_smoker, data.Coughing_of_Blood
    ]
    prediction = model.predict([features])[0]
    label_map = {0: "High", 1: "Low", 2: "Medium"}
    result = label_map.get(prediction, "Unknown")

    # Handle user_id (can be ObjectId or plain string)
    try:
        obj_user_id = ObjectId(data.user_id)
    except:
        obj_user_id = data.user_id  # keep as string if not valid ObjectId

    # Save prediction
    await predictions_collection.insert_one({
        "user_id": obj_user_id,
        "inputs": features,
        "result": result,
        "predicted_at": datetime.utcnow()
    })

    return {"prediction": result}


@app.get("/predictions/{user_id}")
async def get_predictions(user_id: str):
    try:
        obj_user_id = ObjectId(user_id)
    except:
        obj_user_id = user_id  # allow string user_id also

    cursor = predictions_collection.find({"user_id": obj_user_id})
    results = []
    async for doc in cursor:
        results.append({
            "id": str(doc["_id"]),
            "user_id": str(doc["user_id"]),
            "result": doc["result"],
            "predicted_at": doc["predicted_at"].isoformat()  # convert datetime → string
        })

    return {"predictions": results}
