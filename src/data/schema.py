"""Data schema definitions and validators for ABSA task."""

from typing import Dict, List, Optional, Union, Any
from pydantic import BaseModel, Field, validator
from datetime import datetime
import json


class AttributeSpan(BaseModel):
    """Attribute span annotation."""
    
    span: List[int] = Field(..., description="[start, end] character indices")
    label: str = Field(..., description="Attribute label")
    
    @validator("label")
    def validate_label(cls, v: str) -> str:
        valid_labels = {"菜品", "服务", "环境", "价格", "位置", "其他"}
        if v not in valid_labels:
            raise ValueError(f"Invalid attribute label: {v}. Must be one of {valid_labels}")
        return v
    
    @validator("span")
    def validate_span(cls, v: List[int]) -> List[int]:
        if len(v) != 2 or v[0] >= v[1] or v[0] < 0:
            raise ValueError("Span must be [start, end] with start < end and start >= 0")
        return v


class SentimentLabel(BaseModel):
    """Sentiment label for an attribute."""
    
    attribute: str = Field(..., description="Attribute name")
    polarity: str = Field(..., description="Sentiment polarity")
    
    @validator("polarity")
    def validate_polarity(cls, v: str) -> str:
        if v not in {"pos", "neg", "neu"}:
            raise ValueError(f"Invalid polarity: {v}. Must be one of {{'pos', 'neg', 'neu'}}")
        return v


class GoldAnnotation(BaseModel):
    """Gold standard annotations."""
    
    attributes: List[AttributeSpan] = Field(default_factory=list)
    sentiments: List[SentimentLabel] = Field(default_factory=list)


class ReviewMeta(BaseModel):
    """Review metadata."""
    
    city: str = Field(..., description="City name")
    tags: List[str] = Field(default_factory=list, description="Restaurant tags")
    user_activity: Optional[int] = Field(None, description="User review count")


class Review(BaseModel):
    """Restaurant review with annotations."""
    
    restaurant_id: str = Field(..., description="Restaurant identifier")
    text: str = Field(..., description="Review text")
    stars: int = Field(..., ge=1, le=5, description="Star rating")
    timestamp: str = Field(..., description="Review timestamp")
    meta: ReviewMeta = Field(..., description="Review metadata")
    gold: Optional[GoldAnnotation] = Field(None, description="Gold annotations")
    
    @validator("timestamp")
    def validate_timestamp(cls, v: str) -> str:
        try:
            datetime.fromisoformat(v.replace('Z', '+00:00'))
        except ValueError:
            raise ValueError("Invalid timestamp format. Use ISO format.")
        return v


class ABSAOutput(BaseModel):
    """ABSA model output format."""
    
    attributes: List[Dict[str, Union[List[int], str]]] = Field(default_factory=list)
    sentiments: List[Dict[str, str]] = Field(default_factory=list)


class InstructionExample(BaseModel):
    """Instruction-style training example."""
    
    instruction: str = Field(..., description="Task instruction")
    input: str = Field(..., description="Input text")
    output: str = Field(..., description="Expected output JSON")


class DataSplit(BaseModel):
    """Data split configuration."""
    
    train: List[str] = Field(default_factory=list, description="Training review IDs")
    valid: List[str] = Field(default_factory=list, description="Validation review IDs")
    test: List[str] = Field(default_factory=list, description="Test review IDs")


def validate_review_data(data: Dict[str, Any]) -> Review:
    """Validate and parse review data."""
    return Review(**data)


def validate_split_data(data: Dict[str, Any]) -> DataSplit:
    """Validate and parse split data."""
    return DataSplit(**data)


def format_absa_output(attributes: List[AttributeSpan], sentiments: List[SentimentLabel]) -> str:
    """Format ABSA output as JSON string."""
    output = ABSAOutput(
        attributes=[
            {"span": attr.span, "label": attr.label} 
            for attr in attributes
        ],
        sentiments=[
            {"attribute": sent.attribute, "polarity": sent.polarity}
            for sent in sentiments
        ]
    )
    return output.json(ensure_ascii=False, separators=(',', ':'))


def parse_absa_output(output_str: str) -> ABSAOutput:
    """Parse ABSA output from JSON string."""
    try:
        data = json.loads(output_str)
        return ABSAOutput(**data)
    except (json.JSONDecodeError, ValueError) as e:
        # Return empty output for invalid JSON
        return ABSAOutput()


# Attribute mapping for evaluation
ATTRIBUTE_LABELS = {
    "菜品": "food",
    "服务": "service", 
    "环境": "environment",
    "价格": "price",
    "位置": "location",
    "其他": "other"
}

SENTIMENT_LABELS = {
    "pos": "positive",
    "neg": "negative", 
    "neu": "neutral"
}