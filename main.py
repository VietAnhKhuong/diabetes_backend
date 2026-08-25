import os
import pickle
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="Diabetes Prediction API",
    description="API dự đoán nguy cơ mắc bệnh tiểu đường sử dụng Machine Learning",
    version="1.0.0"
)

# Cấu hình CORS cho phép Vercel và local gọi tới
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Trong thực tế có thể thay "*" bằng domain Vercel cụ thể
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model diabetes.sav
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'diabetes.sav')

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    model = None
    print(f"Lỗi khi load model: {e}")

# Schema định nghĩa và validate dữ liệu đầu vào
class DiabetesData(BaseModel):
    Pregnancies: float = Field(..., example=1, description="Số lần mang thai")
    Glucose: float = Field(..., example=120, description="Nồng độ Glucose (mg/dL)")
    BloodPressure: float = Field(..., example=70, description="Huyết áp tâm trương (mmHg)")
    SkinThickness: float = Field(..., example=20, description="Độ dày nếp gấp da (mm)")
    Insulin: float = Field(..., example=80, description="Chỉ số Insulin (mu U/ml)")
    BMI: float = Field(..., example=25.0, description="Chỉ số khối cơ thể BMI")
    DiabetesPedigreeFunction: float = Field(..., example=0.5, description="Chỉ số di truyền tiểu đường")
    Age: float = Field(..., example=33, description="Tuổi")

@app.get("/")
def health_check():
    return {
        "status": "healthy",
        "message": "FastAPI Backend cho Dự Đoán Tiểu Đường đang hoạt động!",
        "model_loaded": model is not None
    }

@app.post("/predict")
def predict(data: DiabetesData):
    if model is None:
        raise HTTPException(status_code=500, detail="Mô hình ML chưa được load thành công trên Server.")
    
    try:
        # Chuẩn bị dữ liệu đầu vào theo đúng thứ tự 8 thuộc tính
        features = np.array([[
            data.Pregnancies,
            data.Glucose,
            data.BloodPressure,
            data.SkinThickness,
            data.Insulin,
            data.BMI,
            data.DiabetesPedigreeFunction,
            data.Age
        ]])

        prediction = model.predict(features)[0]

        probability = None
        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(features)[0][1]

        return {
            "outcome": int(prediction),
            "message": "Có nguy cơ mắc bệnh tiểu đường" if prediction == 1 else "Ít nguy cơ mắc bệnh tiểu đường",
            "probability": round(float(probability) * 100, 2) if probability is not None else None
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Lỗi xử lý dự đoán: {str(e)}")