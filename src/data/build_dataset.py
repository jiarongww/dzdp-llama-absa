"""Dataset building utilities for ABSA training and evaluation."""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
import logging

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split

from .schema import (
    Review, DataSplit, InstructionExample, AttributeSpan, SentimentLabel,
    validate_review_data, validate_split_data, format_absa_output
)
from .prompts import format_instruction_example, format_alpaca_example


logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig:
    """Configuration for dataset building."""
    
    data_path: str
    splits_path: Optional[str] = None
    train_ratio: float = 0.7
    valid_ratio: float = 0.15
    test_ratio: float = 0.15
    min_reviews_per_restaurant: int = 5
    max_length: int = 512
    instruction_format: str = "alpaca"  # "alpaca" or "instruction"
    seed: int = 42


class ABSADatasetBuilder:
    """Builder for ABSA training datasets."""
    
    def __init__(self, config: DatasetConfig):
        self.config = config
        self.reviews: List[Review] = []
        self.splits: Optional[DataSplit] = None
        
        # Set random seeds
        random.seed(config.seed)
        np.random.seed(config.seed)
    
    def load_reviews(self, data_path: Optional[str] = None) -> None:
        """Load reviews from JSONL file."""
        path = Path(data_path or self.config.data_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
        
        logger.info(f"Loading reviews from {path}")
        
        self.reviews = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    review = validate_review_data(data)
                    self.reviews.append(review)
                except (json.JSONDecodeError, ValueError) as e:
                    logger.warning(f"Skipping invalid review at line {line_no}: {e}")
        
        logger.info(f"Loaded {len(self.reviews)} reviews")
    
    def load_splits(self, splits_path: Optional[str] = None) -> None:
        """Load existing data splits."""
        if splits_path is None and self.config.splits_path is None:
            return
        
        path = Path(splits_path or self.config.splits_path)
        
        if not path.exists():
            logger.warning(f"Splits file not found: {path}")
            return
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.splits = validate_split_data(data)
        
        logger.info(f"Loaded splits: {len(self.splits.train)} train, "
                   f"{len(self.splits.valid)} valid, {len(self.splits.test)} test")
    
    def create_splits(self) -> DataSplit:
        """Create train/valid/test splits."""
        # Filter reviews by restaurant
        restaurant_reviews = {}
        for review in self.reviews:
            if review.restaurant_id not in restaurant_reviews:
                restaurant_reviews[review.restaurant_id] = []
            restaurant_reviews[review.restaurant_id].append(review)
        
        # Filter restaurants with minimum reviews
        valid_restaurants = {
            rid: reviews for rid, reviews in restaurant_reviews.items()
            if len(reviews) >= self.config.min_reviews_per_restaurant
        }
        
        logger.info(f"Filtered to {len(valid_restaurants)} restaurants with "
                   f">= {self.config.min_reviews_per_restaurant} reviews")
        
        # Split by restaurants to avoid data leakage
        restaurant_ids = list(valid_restaurants.keys())
        
        train_ids, temp_ids = train_test_split(
            restaurant_ids,
            test_size=(self.config.valid_ratio + self.config.test_ratio),
            random_state=self.config.seed
        )
        
        valid_ids, test_ids = train_test_split(
            temp_ids,
            test_size=self.config.test_ratio / (self.config.valid_ratio + self.config.test_ratio),
            random_state=self.config.seed
        )
        
        # Get review IDs for each split
        def get_review_ids(rest_ids: List[str]) -> List[str]:
            review_ids = []
            for rid in rest_ids:
                for review in valid_restaurants[rid]:
                    review_ids.append(f"{review.restaurant_id}_{hash(review.text) % 10000:04d}")
            return review_ids
        
        self.splits = DataSplit(
            train=get_review_ids(train_ids),
            valid=get_review_ids(valid_ids),
            test=get_review_ids(test_ids)
        )
        
        logger.info(f"Created splits: {len(self.splits.train)} train, "
                   f"{len(self.splits.valid)} valid, {len(self.splits.test)} test")
        
        return self.splits
    
    def save_splits(self, output_path: str) -> None:
        """Save splits to JSON file."""
        if self.splits is None:
            raise ValueError("No splits to save. Call create_splits() first.")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.splits.dict(), f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved splits to {output_path}")
    
    def build_instruction_dataset(self, split: str = "train") -> Dataset:
        """Build instruction-style dataset for training."""
        if self.splits is None:
            raise ValueError("No splits available. Call create_splits() or load_splits() first.")
        
        # Get review IDs for the split
        if split == "train":
            review_ids = set(self.splits.train)
        elif split == "valid":
            review_ids = set(self.splits.valid)
        elif split == "test":
            review_ids = set(self.splits.test)
        else:
            raise ValueError(f"Invalid split: {split}")
        
        # Filter reviews and create instruction examples
        examples = []
        for review in self.reviews:
            review_id = f"{review.restaurant_id}_{hash(review.text) % 10000:04d}"
            
            if review_id not in review_ids or review.gold is None:
                continue
            
            # Convert to instruction format
            if self.config.instruction_format == "alpaca":
                text = format_alpaca_example(
                    review.text,
                    [attr.dict() for attr in review.gold.attributes],
                    [sent.dict() for sent in review.gold.sentiments]
                )
                examples.append({"text": text})
            else:
                example = format_instruction_example(
                    review.text,
                    [attr.dict() for attr in review.gold.attributes],
                    [sent.dict() for sent in review.gold.sentiments]
                )
                examples.append(example)
        
        logger.info(f"Created {len(examples)} instruction examples for {split}")
        return Dataset.from_list(examples)
    
    def build_evaluation_dataset(self, split: str = "test") -> Dataset:
        """Build dataset for evaluation."""
        if self.splits is None:
            raise ValueError("No splits available. Call create_splits() or load_splits() first.")
        
        # Get review IDs for the split
        if split == "train":
            review_ids = set(self.splits.train)
        elif split == "valid":
            review_ids = set(self.splits.valid)
        elif split == "test":
            review_ids = set(self.splits.test)
        else:
            raise ValueError(f"Invalid split: {split}")
        
        # Filter reviews and create evaluation examples
        examples = []
        for review in self.reviews:
            review_id = f"{review.restaurant_id}_{hash(review.text) % 10000:04d}"
            
            if review_id not in review_ids:
                continue
            
            example = {
                "review_id": review_id,
                "restaurant_id": review.restaurant_id,
                "text": review.text,
                "stars": review.stars,
                "timestamp": review.timestamp,
                "meta": review.meta.dict()
            }
            
            if review.gold is not None:
                example["gold_attributes"] = [attr.dict() for attr in review.gold.attributes]
                example["gold_sentiments"] = [sent.dict() for sent in review.gold.sentiments]
            
            examples.append(example)
        
        logger.info(f"Created {len(examples)} evaluation examples for {split}")
        return Dataset.from_list(examples)
    
    def build_summarization_dataset(self) -> Dict[str, List[Dict]]:
        """Build dataset for summarization task."""
        # Group reviews by restaurant
        restaurant_reviews = {}
        for review in self.reviews:
            if review.restaurant_id not in restaurant_reviews:
                restaurant_reviews[review.restaurant_id] = []
            restaurant_reviews[review.restaurant_id].append(review)
        
        # Create summarization examples
        examples = []
        for restaurant_id, reviews in restaurant_reviews.items():
            if len(reviews) < 3:  # Need at least 3 reviews for meaningful summary
                continue
            
            # Sort by timestamp
            sorted_reviews = sorted(reviews, key=lambda x: x.timestamp)
            
            example = {
                "restaurant_id": restaurant_id,
                "reviews": [
                    {
                        "text": r.text,
                        "stars": r.stars,
                        "timestamp": r.timestamp,
                        "attributes": [attr.dict() for attr in (r.gold.attributes if r.gold else [])],
                        "sentiments": [sent.dict() for sent in (r.gold.sentiments if r.gold else [])]
                    }
                    for r in sorted_reviews
                ],
                "meta": {
                    "city": reviews[0].meta.city,
                    "tags": reviews[0].meta.tags,
                    "review_count": len(reviews),
                    "avg_stars": sum(r.stars for r in reviews) / len(reviews)
                }
            }
            examples.append(example)
        
        logger.info(f"Created {len(examples)} restaurant summarization examples")
        return {"restaurants": examples}
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        if not self.reviews:
            return {}
        
        # Basic stats
        stats = {
            "total_reviews": len(self.reviews),
            "unique_restaurants": len(set(r.restaurant_id for r in self.reviews)),
            "avg_review_length": np.mean([len(r.text) for r in self.reviews]),
            "avg_stars": np.mean([r.stars for r in self.reviews])
        }
        
        # Attribute stats
        attribute_counts = {}
        sentiment_counts = {}
        
        for review in self.reviews:
            if review.gold is None:
                continue
            
            for attr in review.gold.attributes:
                attribute_counts[attr.label] = attribute_counts.get(attr.label, 0) + 1
            
            for sent in review.gold.sentiments:
                key = f"{sent.attribute}_{sent.polarity}"
                sentiment_counts[key] = sentiment_counts.get(key, 0) + 1
        
        stats["attribute_distribution"] = attribute_counts
        stats["sentiment_distribution"] = sentiment_counts
        
        # Split stats
        if self.splits:
            stats["split_sizes"] = {
                "train": len(self.splits.train),
                "valid": len(self.splits.valid),
                "test": len(self.splits.test)
            }
        
        return stats


def load_sample_data(data_dir: str = "data/sample") -> Tuple[List[Review], DataSplit]:
    """Load sample data for testing."""
    data_path = Path(data_dir) / "reviews.jsonl"
    splits_path = Path(data_dir) / "splits.json"
    
    config = DatasetConfig(
        data_path=str(data_path),
        splits_path=str(splits_path) if splits_path.exists() else None
    )
    
    builder = ABSADatasetBuilder(config)
    builder.load_reviews()
    
    if splits_path.exists():
        builder.load_splits()
    else:
        builder.create_splits()
        builder.save_splits(str(splits_path))
    
    return builder.reviews, builder.splits


def create_collator_fn():
    """Create data collator for instruction-style training."""
    def collate_fn(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Simple collation - just return the batch
        return {
            "text": [ex["text"] for ex in examples]
        }
    
    return collate_fn