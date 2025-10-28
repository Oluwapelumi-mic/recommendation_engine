# services/decision_model.py
from typing import List, Union
from pydantic import BaseModel

class Beneficiary(BaseModel):
    recipientName: str | None = None
    recipientBank: str | None = None
    recipientBankCode: str | None = None

class Recommendation(BaseModel):
    action: str
    description: str
    amount: float | None = 0
    beneficiary: Beneficiary | None = None
    merchant: str | None = None

class CustomerRecommendationResponse(BaseModel):
    recommendations: List[Recommendation]

class RMRecommendationResponse(BaseModel):
    rationale: str
    recommendations: List[Recommendation]

# 👇 Wrapper model
class DecisionModel(BaseModel):
    response: Union[CustomerRecommendationResponse, RMRecommendationResponse]
