from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app=FastAPI()
model=joblib.load("model/weight_model.pkl")
encoders=joblib.load("model/label_encoders.pkl")

class UserInput(BaseModel):
    age:float
    gender:str
    current_Weight:float
    bmr:float
    daily_calories:float
    surplus:float
    duration:float
    activity:str
    sleep:str
    stress:float

@app.get("/")
def home():
    return {"message":"Weight Prediction API running"}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.get("/debug/encoders")
def debug_encoders():
    return {
        "gender": encoders["Gender"].classes_.tolist(),
        "activity": encoders["Physical Activity Level"].classes_.tolist(),
        "sleep": encoders["Sleep Quality"].classes_.tolist()
    }

@app.post("/predict")
def predict(data:UserInput):
    gender_enc=encoders["Gender"].transform([data.gender])[0]
    activity_enc=encoders["Physical Activity Level"].transform([data.activity])[0]
    sleep_enc=encoders["Sleep Quality"].transform([data.sleep])[0]

    input_df=pd.DataFrame([{
        "Age":data.age,
        "Gender":gender_enc,
        "Current Weight (lbs)":data.current_Weight,
        "BMR (Calories)":data.bmr,
        "Daily Calories Consumed": data.daily_calories,
        "Daily Caloric Surplus/Deficit": data.surplus,
        "Duration (weeks)": data.duration,
        "Physical Activity Level": activity_enc,
        "Sleep Quality": sleep_enc,
        "Stress Level": data.stress
    }])

    predicted_chage=model.predict(input_df)[0]
    final_weight=data.current_Weight+predicted_chage

    return {
        "predicted_weight_change":float(predicted_chage),
        "final_weight":float(final_weight)
    }
