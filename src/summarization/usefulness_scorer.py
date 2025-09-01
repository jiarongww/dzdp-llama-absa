"""Usefulness scorer for review sentences."""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd
import typer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import lightgbm as lgb
import jieba
from rich.console import Console
from rich.table import Table

from ..utils.logging import setup_logging
from ..utils.seed import set_seed


logger = logging.getLogger(__name__)
console = Console()


@dataclass
class ReviewFeatures:
    """Features extracted from a review."""
    
    # Text features
    length: int = 0
    word_count: int = 0
    sentence_count: int = 0
    avg_word_length: float = 0.0
    
    # Sentiment features
    stars: int = 3
    positive_words: int = 0
    negative_words: int = 0
    sentiment_ratio: float = 0.0
    
    # Temporal features
    timestamp: str = ""
    days_since_epoch: int = 0
    is_recent: bool = False
    
    # User features
    user_activity: int = 1
    is_active_user: bool = False
    
    # Content features
    has_specific_details: bool = False
    has_recommendations: bool = False
    has_comparisons: bool = False
    mentions_price: bool = False
    mentions_service: bool = False
    mentions_food: bool = False
    mentions_environment: bool = False
    
    # Meta features
    restaurant_id: str = ""
    city: str = ""


class ReviewFeatureExtractor:
    """Extract features from reviews for usefulness prediction."""
    
    def __init__(self):
        # Load word lists
        self.positive_words = self._load_sentiment_words("positive")
        self.negative_words = self._load_sentiment_words("negative")
        
        # Keywords for content features
        self.detail_keywords = ["具体", "详细", "特别", "非常", "确实", "真的"]
        self.recommendation_keywords = ["推荐", "建议", "值得", "不错", "可以试试"]
        self.comparison_keywords = ["比", "相比", "对比", "更", "不如", "超过"]
        self.price_keywords = ["价格", "便宜", "贵", "性价比", "划算", "实惠", "昂贵"]
        self.service_keywords = ["服务", "态度", "热情", "耐心", "专业", "礼貌"]
        self.food_keywords = ["菜", "味道", "口感", "新鲜", "好吃", "美味", "难吃"]
        self.environment_keywords = ["环境", "装修", "氛围", "吵", "安静", "干净", "卫生"]
        
        # Initialize jieba
        jieba.initialize()
    
    def _load_sentiment_words(self, sentiment: str) -> set:
        """Load sentiment word lists (simplified version)."""
        # In practice, you would load from external files
        if sentiment == "positive":
            return {
                "好", "棒", "不错", "美味", "好吃", "推荐", "满意", "喜欢", 
                "值得", "实惠", "干净", "热情", "专业", "新鲜", "舒适"
            }
        else:
            return {
                "差", "不好", "难吃", "贵", "脏", "吵", "慢", "冷淡", 
                "不满", "失望", "后悔", "不值", "糟糕", "恶心"
            }
    
    def extract_features(self, review: Dict[str, Any]) -> ReviewFeatures:
        """Extract features from a review."""
        text = review.get("text", "")
        
        # Tokenize text
        words = list(jieba.cut(text))
        
        # Basic text features
        length = len(text)
        word_count = len(words)
        sentence_count = len([s for s in text.split('。') if s.strip()])
        avg_word_length = np.mean([len(w) for w in words]) if words else 0
        
        # Sentiment features
        stars = review.get("stars", 3)
        positive_words = sum(1 for word in words if word in self.positive_words)
        negative_words = sum(1 for word in words if word in self.negative_words)
        sentiment_ratio = (positive_words - negative_words) / max(1, word_count)
        
        # Temporal features
        timestamp = review.get("timestamp", "")
        # Simplified - in practice you'd parse the timestamp
        days_since_epoch = hash(timestamp) % 10000  # Placeholder
        is_recent = days_since_epoch < 1000  # Placeholder
        
        # User features
        user_activity = review.get("meta", {}).get("user_activity", 1)
        is_active_user = user_activity > 10
        
        # Content features
        has_specific_details = any(keyword in text for keyword in self.detail_keywords)
        has_recommendations = any(keyword in text for keyword in self.recommendation_keywords)
        has_comparisons = any(keyword in text for keyword in self.comparison_keywords)
        mentions_price = any(keyword in text for keyword in self.price_keywords)
        mentions_service = any(keyword in text for keyword in self.service_keywords)
        mentions_food = any(keyword in text for keyword in self.food_keywords)
        mentions_environment = any(keyword in text for keyword in self.environment_keywords)
        
        # Meta features
        restaurant_id = review.get("restaurant_id", "")
        city = review.get("meta", {}).get("city", "")
        
        return ReviewFeatures(
            length=length,
            word_count=word_count,
            sentence_count=sentence_count,
            avg_word_length=avg_word_length,
            stars=stars,
            positive_words=positive_words,
            negative_words=negative_words,
            sentiment_ratio=sentiment_ratio,
            timestamp=timestamp,
            days_since_epoch=days_since_epoch,
            is_recent=is_recent,
            user_activity=user_activity,
            is_active_user=is_active_user,
            has_specific_details=has_specific_details,
            has_recommendations=has_recommendations,
            has_comparisons=has_comparisons,
            mentions_price=mentions_price,
            mentions_service=mentions_service,
            mentions_food=mentions_food,
            mentions_environment=mentions_environment,
            restaurant_id=restaurant_id,
            city=city
        )
    
    def features_to_vector(self, features: ReviewFeatures) -> np.ndarray:
        """Convert features to numerical vector."""
        vector = [
            features.length,
            features.word_count,
            features.sentence_count,
            features.avg_word_length,
            features.stars,
            features.positive_words,
            features.negative_words,
            features.sentiment_ratio,
            features.days_since_epoch,
            int(features.is_recent),
            features.user_activity,
            int(features.is_active_user),
            int(features.has_specific_details),
            int(features.has_recommendations),
            int(features.has_comparisons),
            int(features.mentions_price),
            int(features.mentions_service),
            int(features.mentions_food),
            int(features.mentions_environment),
        ]
        return np.array(vector, dtype=float)
    
    def get_feature_names(self) -> List[str]:
        """Get feature names."""
        return [
            "length", "word_count", "sentence_count", "avg_word_length",
            "stars", "positive_words", "negative_words", "sentiment_ratio",
            "days_since_epoch", "is_recent", "user_activity", "is_active_user",
            "has_specific_details", "has_recommendations", "has_comparisons",
            "mentions_price", "mentions_service", "mentions_food", "mentions_environment"
        ]


class UsefulnessScorer:
    """Usefulness scorer using machine learning."""
    
    def __init__(self, model_type: str = "lightgbm"):
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_extractor = ReviewFeatureExtractor()
        self.feature_names = self.feature_extractor.get_feature_names()
        
    def _create_model(self):
        """Create the ML model."""
        if self.model_type == "lightgbm":
            return lgb.LGBMRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42,
                verbose=-1
            )
        elif self.model_type == "random_forest":
            return RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
        elif self.model_type == "linear":
            return LinearRegression()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def _generate_synthetic_labels(self, reviews: List[Dict[str, Any]]) -> np.ndarray:
        """Generate synthetic usefulness labels for training."""
        # In practice, these would be real user annotations
        labels = []
        
        for review in reviews:
            features = self.feature_extractor.extract_features(review)
            
            # Synthetic usefulness score based on heuristics
            score = 0.0
            
            # Length factor (moderate length is better)
            if 50 <= features.length <= 200:
                score += 0.2
            elif 20 <= features.length <= 300:
                score += 0.1
            
            # Star rating factor (extreme ratings might be more useful)
            if features.stars in [1, 2, 4, 5]:
                score += 0.1
            
            # Content factors
            if features.has_specific_details:
                score += 0.2
            if features.has_recommendations:
                score += 0.15
            if features.mentions_food:
                score += 0.1
            if features.mentions_service:
                score += 0.1
            if features.mentions_environment:
                score += 0.05
            if features.mentions_price:
                score += 0.1
            
            # User activity factor
            if features.is_active_user:
                score += 0.1
            
            # Add some noise
            noise = np.random.normal(0, 0.1)
            score = max(0, min(1, score + noise))
            
            labels.append(score)
        
        return np.array(labels)
    
    def train(self, reviews: List[Dict[str, Any]], 
              labels: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Train the usefulness scorer."""
        
        logger.info(f"Training usefulness scorer on {len(reviews)} reviews")
        
        # Extract features
        X = []
        for review in reviews:
            features = self.feature_extractor.extract_features(review)
            vector = self.feature_extractor.features_to_vector(features)
            X.append(vector)
        
        X = np.array(X)
        
        # Generate labels if not provided
        if labels is None:
            labels = self._generate_synthetic_labels(reviews)
        
        y = labels
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        self.model = self._create_model()
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        
        metrics = {
            "mse": mean_squared_error(y_test, y_pred),
            "r2": r2_score(y_test, y_pred),
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        }
        
        # Cross-validation
        cv_scores = cross_val_score(self.model, X_train_scaled, y_train, cv=5, scoring="r2")
        metrics["cv_r2_mean"] = cv_scores.mean()
        metrics["cv_r2_std"] = cv_scores.std()
        
        logger.info(f"Training completed. R2: {metrics['r2']:.4f}, MSE: {metrics['mse']:.4f}")
        
        return metrics
    
    def predict(self, reviews: List[Dict[str, Any]]) -> np.ndarray:
        """Predict usefulness scores for reviews."""
        
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Extract features
        X = []
        for review in reviews:
            features = self.feature_extractor.extract_features(review)
            vector = self.feature_extractor.features_to_vector(features)
            X.append(vector)
        
        X = np.array(X)
        
        # Scale and predict
        X_scaled = self.scaler.transform(X)
        scores = self.model.predict(X_scaled)
        
        # Clip to [0, 1]
        scores = np.clip(scores, 0, 1)
        
        return scores
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance."""
        if self.model is None:
            return {}
        
        if hasattr(self.model, "feature_importances_"):
            importance = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importance = np.abs(self.model.coef_)
        else:
            return {}
        
        return dict(zip(self.feature_names, importance))
    
    def save(self, filepath: str) -> None:
        """Save trained model."""
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "model_type": self.model_type,
            "feature_names": self.feature_names
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """Load trained model."""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.model_type = model_data["model_type"]
        self.feature_names = model_data["feature_names"]
        
        logger.info(f"Model loaded from {filepath}")


def load_reviews_from_file(filepath: str) -> List[Dict[str, Any]]:
    """Load reviews from JSONL file."""
    reviews = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                review = json.loads(line.strip())
                reviews.append(review)
            except json.JSONDecodeError:
                continue
    
    return reviews


def print_training_results(metrics: Dict[str, float], importance: Dict[str, float]) -> None:
    """Print training results."""
    
    console.print("\n[bold blue]Usefulness Scorer Training Results[/bold blue]")
    
    # Metrics table
    table = Table(title="Training Metrics")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    
    table.add_row("R² Score", f"{metrics['r2']:.4f}")
    table.add_row("MSE", f"{metrics['mse']:.4f}")
    table.add_row("CV R² (mean)", f"{metrics['cv_r2_mean']:.4f}")
    table.add_row("CV R² (std)", f"{metrics['cv_r2_std']:.4f}")
    table.add_row("Train Samples", str(metrics['train_samples']))
    table.add_row("Test Samples", str(metrics['test_samples']))
    
    console.print(table)
    
    # Feature importance
    if importance:
        console.print(f"\n[bold green]Top 10 Feature Importance:[/bold green]")
        
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
        for feature, score in sorted_features:
            console.print(f"• {feature}: {score:.4f}")


def main(
    train: str = typer.Option(..., help="Path to training data (JSONL)"),
    out: str = typer.Option(..., help="Output path for trained model"),
    model_type: str = typer.Option("lightgbm", help="Model type: lightgbm, random_forest, linear"),
    test_split: float = typer.Option(0.2, help="Test split ratio"),
    seed: int = typer.Option(42, help="Random seed"),
    debug: bool = typer.Option(False, help="Enable debug mode")
) -> None:
    """Train usefulness scorer."""
    
    # Setup logging
    setup_logging(level=logging.DEBUG if debug else logging.INFO)
    
    # Set seed
    set_seed(seed)
    
    try:
        # Load data
        console.print(f"[bold blue]Loading reviews from {train}...[/bold blue]")
        reviews = load_reviews_from_file(train)
        
        if not reviews:
            console.print("[bold red]No reviews found in the data file![/bold red]")
            return
        
        console.print(f"Loaded {len(reviews)} reviews")
        
        # Create scorer
        scorer = UsefulnessScorer(model_type=model_type)
        
        # Train
        console.print(f"[bold blue]Training {model_type} model...[/bold blue]")
        metrics = scorer.train(reviews)
        
        # Get feature importance
        importance = scorer.get_feature_importance()
        
        # Print results
        print_training_results(metrics, importance)
        
        # Save model
        output_path = Path(out)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        scorer.save(str(output_path))
        
        console.print(f"\n[bold green]Model saved to {output_path}[/bold green]")
        
        # Save training info
        info_path = output_path.with_suffix('.json')
        training_info = {
            "model_type": model_type,
            "metrics": metrics,
            "feature_importance": importance,
            "num_reviews": len(reviews),
            "seed": seed
        }
        
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(training_info, f, ensure_ascii=False, indent=2)
        
        console.print(f"Training info saved to {info_path}")
        
        logger.info("Training completed successfully")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    typer.run(main)
