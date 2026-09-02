import os
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


app = FastAPI(
    title="Diabetes Prediction API",
    description="API dự đoán nguy cơ mắc bệnh tiểu đường sử dụng mô hình Machine Learning",
    version="1.0.0"
)


# =========================================================
# CORS
# =========================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================
# LOAD MODEL
# =========================================================

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "model.joblib"
)

try:
    model = joblib.load(MODEL_PATH)
    print("====================================")
    print("Load model thành công!")
    print("Model:", type(model).__name__)

    if hasattr(model, "feature_names_in_"):
        print("Features:")
        print(model.feature_names_in_)

    print("====================================")

except Exception as e:
    model = None
    print("====================================")
    print("Lỗi khi load model:")
    print(e)
    print("====================================")


# =========================================================
# INPUT DATA
# =========================================================

class DiabetesData(BaseModel):

    gender: str = Field(
        ...,
        description="Giới tính: Female, Male hoặc Other",
        json_schema_extra={"example": "Female"}
    )

    age: float = Field(
        ...,
        description="Tuổi",
        json_schema_extra={"example": 33}
    )

    # Race dạng One-Hot
    race_AfricanAmerican: float = Field(
        ...,
        description="Race AfricanAmerican: 0 hoặc 1",
        json_schema_extra={"example": 0}
    )

    race_Asian: float = Field(
        ...,
        description="Race Asian: 0 hoặc 1",
        json_schema_extra={"example": 0}
    )

    race_Caucasian: float = Field(
        ...,
        description="Race Caucasian: 0 hoặc 1",
        json_schema_extra={"example": 1}
    )

    race_Hispanic: float = Field(
        ...,
        description="Race Hispanic: 0 hoặc 1",
        json_schema_extra={"example": 0}
    )

    race_Other: float = Field(
        ...,
        description="Race Other: 0 hoặc 1",
        json_schema_extra={"example": 0}
    )

    hypertension: float = Field(
        ...,
        description="Tăng huyết áp: 0 hoặc 1",
        json_schema_extra={"example": 0}
    )

    heart_disease: float = Field(
        ...,
        description="Bệnh tim: 0 hoặc 1",
        json_schema_extra={"example": 0}
    )

    smoking_history: str = Field(
        ...,
        description="Lịch sử hút thuốc",
        json_schema_extra={"example": "never"}
    )

    bmi: float = Field(
        ...,
        description="BMI",
        json_schema_extra={"example": 25.0}
    )

    HbA1c_level: float = Field(
        ...,
        description="HbA1c",
        json_schema_extra={"example": 5.5}
    )

    blood_glucose_level: float = Field(
        ...,
        description="Đường huyết",
        json_schema_extra={"example": 120}
    )


# =========================================================
# HOME
# =========================================================

@app.get("/")
def health_check():

    return {
        "status": "healthy",
        "message": "FastAPI Diabetes Prediction API đang hoạt động!",
        "model_loaded": model is not None
    }


# =========================================================
# PREDICT
# =========================================================

@app.post("/predict")
def predict(data: DiabetesData):

    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Mô hình ML chưa được load thành công trên Server."
        )

    try:

        # -------------------------------------------------
        # Tạo DataFrame
        # -------------------------------------------------
        #
        # QUAN TRỌNG:
        # Tên cột phải giống với lúc train model
        #

        features = pd.DataFrame([{

        "gender": data.gender,

        "age": data.age,

        "race:AfricanAmerican":
            data.race_AfricanAmerican,

        "race:Asian":
            data.race_Asian,

        "race:Caucasian":
            data.race_Caucasian,

        "race:Hispanic":
            data.race_Hispanic,

        "race:Other":
            data.race_Other,

        "hypertension":
            data.hypertension,

        "heart_disease":
            data.heart_disease,

        "smoking_history":
            data.smoking_history,

        "bmi":
            data.bmi,

        "hbA1c_level":
            data.HbA1c_level,

        "blood_glucose_level":
            data.blood_glucose_level

    }])


        print("Dữ liệu nhận được:")
        print(features)


        # -------------------------------------------------
        # Prediction
        # -------------------------------------------------

        prediction = model.predict(features)[0]

        prediction = int(prediction)


        # -------------------------------------------------
        # Probability
        # -------------------------------------------------

        probability = None

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(features)[0]

            # Tìm class 1
            if hasattr(model, "classes_"):

                classes = list(model.classes_)

                if 1 in classes:
                    index_1 = classes.index(1)
                    probability = probabilities[index_1]

            else:
                probability = probabilities[-1]


        # -------------------------------------------------
        # Response
        # -------------------------------------------------

        return {

            "outcome": prediction,

            "message":
                "Có nguy cơ mắc bệnh tiểu đường"
                if prediction == 1
                else
                "Ít nguy cơ mắc bệnh tiểu đường",

            "probability":
                round(float(probability) * 100, 2)
                if probability is not None
                else None
        }


    except Exception as e:

        print("LỖI PREDICT:")
        print(e)

        raise HTTPException(
            status_code=400,
            detail=f"Lỗi xử lý dự đoán: {str(e)}"
        )