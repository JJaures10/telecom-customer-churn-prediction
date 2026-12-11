"""Request / response schemas — invalid input is rejected with a clear 422 error."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
YesNoService = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.5,
                "TotalCharges": 171.0,
            }
        }
    )

    customerID: str | None = None
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoService
    OnlineBackup: YesNoService
    DeviceProtection: YesNoService
    TechSupport: YesNoService
    StreamingTV: YesNoService
    StreamingMovies: YesNoService
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


class Reason(BaseModel):
    feature: str
    value: str | int | float
    impact: float = Field(description="Contribution to churn risk (SHAP, model output scale)")


class Prediction(BaseModel):
    customerID: str | None = None
    churn_probability: float
    at_risk: bool
    risk_level: Literal["low", "medium", "high"]
    top_reasons: list[Reason]
    suggested_action: str | None


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(min_length=1, max_length=5000)


class BatchResponse(BaseModel):
    n_customers: int
    n_at_risk: int
    predictions: list[Prediction]


class Health(BaseModel):
    status: str
    model: str
    model_version: str
    trained_at: str
    threshold: float
