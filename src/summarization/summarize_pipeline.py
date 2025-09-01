"""End-to-end summarization pipeline combining LLM generation and TextRank."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass

import torch
import typer
import yaml
from rich.console import Console
from rich.progress import track

from ..models.lora_absa import LoraABSAModel, LoraABSAConfig
from ..data.build_dataset import ABSADatasetBuilder, DatasetConfig
from ..data.prompts import create_summary_prompt, create_aspect_summary_prompt
from .textrank import WeightedTextRank, create_textrank_summarizer
from .usefulness_scorer import UsefulnessScorer
from ..utils.logging import setup_logging
from ..utils.seed import set_seed


logger = logging.getLogger(__name__)
console = Console()


@dataclass
class SummarizationConfig:
    """Configuration for summarization pipeline."""
    
    # Model config
    model_path: str = "outputs/models/lora_absa"
    model_config_path: str = "configs/train_lora.yaml"
    usefulness_model_path: str = "outputs/models/usefulness.pkl"
    
    # Data config
    data_path: str = "data/sample/reviews.jsonl"
    splits_path: str = "data/sample/splits.json"
    
    # Generation config
    generation_config: dict = None
    
    # TextRank config
    textrank_config: dict = None
    
    # Summary config
    max_sentences: int = 5
    max_length: int = 300
    min_reviews_per_restaurant: int = 3
    aspects: List[str] = None
    
    # Output config
    output_dir: str = "outputs/reports"
    save_individual_summaries: bool = True
    save_combined_report: bool = True
    
    def __post_init__(self):
        if self.generation_config is None:
            self.generation_config = {
                "max_new_tokens": 256,
                "temperature": 0.7,
                "top_p": 0.9,
                "do_sample": True,
                "repetition_penalty": 1.1
            }
        
        if self.textrank_config is None:
            self.textrank_config = {
                "alpha": 0.7,
                "max_sentences": 8,
                "max_length": 400
            }
        
        if self.aspects is None:
            self.aspects = ["菜品", "环境", "服务", "价格", "位置"]


class SummarizationPipeline:
    """End-to-end summarization pipeline."""
    
    def __init__(self, config: SummarizationConfig):
        self.config = config
        self.model = None
        self.usefulness_scorer = None
        self.textrank = None
        
    def load_models(self) -> None:
        """Load all required models."""
        
        console.print("[bold blue]Loading models...[/bold blue]")
        
        # Load ABSA model
        if Path(self.config.model_path).exists():
            logger.info(f"Loading ABSA model from {self.config.model_path}")
            
            # Load model config
            model_config = LoraABSAConfig()
            if Path(self.config.model_config_path).exists():
                with open(self.config.model_config_path, 'r') as f:
                    config_dict = yaml.safe_load(f)
                
                model_config = LoraABSAConfig(
                    model_name=config_dict.get("model_name", "meta-llama/Llama-2-7b-chat-hf"),
                    lora_r=config_dict.get("lora_r", 16),
                    lora_alpha=config_dict.get("lora_alpha", 32),
                    lora_dropout=config_dict.get("lora_dropout", 0.1),
                    use_4bit=config_dict.get("use_4bit", True),
                    max_length=config_dict.get("max_length", 512)
                )
            
            self.model = LoraABSAModel(model_config)
            self.model.load_model(checkpoint_path=self.config.model_path)
            
            console.print("✅ ABSA model loaded")
        else:
            logger.warning(f"ABSA model not found at {self.config.model_path}")
        
        # Load usefulness scorer
        if Path(self.config.usefulness_model_path).exists():
            logger.info(f"Loading usefulness scorer from {self.config.usefulness_model_path}")
            
            self.usefulness_scorer = UsefulnessScorer()
            self.usefulness_scorer.load(self.config.usefulness_model_path)
            
            console.print("✅ Usefulness scorer loaded")
        else:
            logger.warning(f"Usefulness scorer not found at {self.config.usefulness_model_path}")
        
        # Initialize TextRank
        self.textrank = create_textrank_summarizer(self.config.textrank_config)
        console.print("✅ TextRank initialized")
    
    def load_restaurant_data(self, split: str = "test") -> Dict[str, List[Dict]]:
        """Load and group reviews by restaurant."""
        
        logger.info(f"Loading restaurant data for {split} split")
        
        # Load dataset
        dataset_config = DatasetConfig(
            data_path=self.config.data_path,
            splits_path=self.config.splits_path
        )
        
        builder = ABSADatasetBuilder(dataset_config)
        builder.load_reviews()
        builder.load_splits()
        
        # Get evaluation dataset
        dataset = builder.build_evaluation_dataset(split)
        
        # Group by restaurant
        restaurants = {}
        for item in dataset:
            restaurant_id = item["restaurant_id"]
            if restaurant_id not in restaurants:
                restaurants[restaurant_id] = []
            restaurants[restaurant_id].append(item)
        
        # Filter restaurants with minimum reviews
        filtered_restaurants = {
            rid: reviews for rid, reviews in restaurants.items()
            if len(reviews) >= self.config.min_reviews_per_restaurant
        }
        
        logger.info(f"Loaded {len(filtered_restaurants)} restaurants with "
                   f">= {self.config.min_reviews_per_restaurant} reviews")
        
        return filtered_restaurants
    
    def compute_usefulness_scores(self, reviews: List[Dict]) -> List[float]:
        """Compute usefulness scores for reviews."""
        
        if self.usefulness_scorer is None:
            # Return default scores
            return [0.5] * len(reviews)
        
        try:
            scores = self.usefulness_scorer.predict(reviews)
            return scores.tolist()
        except Exception as e:
            logger.warning(f"Failed to compute usefulness scores: {e}")
            return [0.5] * len(reviews)
    
    def generate_llm_summary(self, restaurant_id: str, reviews: List[Dict]) -> str:
        """Generate summary using LLM."""
        
        if self.model is None:
            return ""
        
        try:
            # Prepare reviews for prompt
            review_texts = [review["text"] for review in reviews]
            
            # Create prompt
            prompt = create_summary_prompt(restaurant_id, review_texts, self.config.aspects)
            
            # Generate
            responses = self.model.generate([prompt], self.config.generation_config)
            
            return responses[0] if responses else ""
            
        except Exception as e:
            logger.warning(f"Failed to generate LLM summary for {restaurant_id}: {e}")
            return ""
    
    def generate_textrank_summary(self, reviews: List[Dict]) -> Dict[str, Any]:
        """Generate TextRank-based extractive summary."""
        
        try:
            # Add usefulness scores to reviews
            usefulness_scores = self.compute_usefulness_scores(reviews)
            
            for review, score in zip(reviews, usefulness_scores):
                review["usefulness_score"] = score
            
            # Generate summary
            summary_result = self.textrank.generate_extractive_summary(
                reviews,
                max_sentences=self.config.textrank_config.get("max_sentences", 8),
                max_length=self.config.textrank_config.get("max_length", 400)
            )
            
            return summary_result
            
        except Exception as e:
            logger.warning(f"Failed to generate TextRank summary: {e}")
            return {
                "summary_sentences": [],
                "summary_text": "",
                "total_sentences": 0,
                "selected_sentences": 0,
                "total_length": 0
            }
    
    def generate_aspect_summaries(self, restaurant_id: str, reviews: List[Dict]) -> Dict[str, str]:
        """Generate aspect-specific summaries."""
        
        if self.model is None:
            return {}
        
        aspect_summaries = {}
        
        for aspect in self.config.aspects:
            try:
                # Filter reviews that mention this aspect
                relevant_reviews = []
                for review in reviews:
                    if aspect in review["text"]:
                        relevant_reviews.append(review["text"])
                
                if not relevant_reviews:
                    continue
                
                # Create aspect-specific prompt
                prompt = create_aspect_summary_prompt(restaurant_id, aspect, relevant_reviews)
                
                # Generate
                responses = self.model.generate([prompt], self.config.generation_config)
                
                if responses and responses[0].strip():
                    aspect_summaries[aspect] = responses[0].strip()
                
            except Exception as e:
                logger.warning(f"Failed to generate {aspect} summary for {restaurant_id}: {e}")
        
        return aspect_summaries
    
    def combine_summaries(self, llm_summary: str, textrank_result: Dict[str, Any], 
                         aspect_summaries: Dict[str, str]) -> Dict[str, Any]:
        """Combine different summary approaches."""
        
        # Combine LLM and TextRank summaries
        combined_text = ""
        
        if llm_summary.strip():
            combined_text += llm_summary.strip()
        
        if textrank_result["summary_text"].strip():
            if combined_text:
                combined_text += "\n\n"
            combined_text += "主要观点：" + textrank_result["summary_text"]
        
        # Add aspect summaries
        if aspect_summaries:
            if combined_text:
                combined_text += "\n\n"
            
            aspect_parts = []
            for aspect, summary in aspect_summaries.items():
                aspect_parts.append(f"{aspect}：{summary}")
            
            combined_text += "\n".join(aspect_parts)
        
        return {
            "llm_summary": llm_summary,
            "extractive_summary": textrank_result,
            "aspect_summaries": aspect_summaries,
            "combined_summary": combined_text,
            "summary_length": len(combined_text)
        }
    
    def summarize_restaurant(self, restaurant_id: str, reviews: List[Dict]) -> Dict[str, Any]:
        """Generate complete summary for a restaurant."""
        
        logger.info(f"Summarizing restaurant {restaurant_id} with {len(reviews)} reviews")
        
        # Generate LLM summary
        llm_summary = self.generate_llm_summary(restaurant_id, reviews)
        
        # Generate TextRank summary
        textrank_result = self.generate_textrank_summary(reviews)
        
        # Generate aspect summaries
        aspect_summaries = self.generate_aspect_summaries(restaurant_id, reviews)
        
        # Combine summaries
        final_summary = self.combine_summaries(llm_summary, textrank_result, aspect_summaries)
        
        # Add metadata
        restaurant_summary = {
            "restaurant_id": restaurant_id,
            "num_reviews": len(reviews),
            "avg_stars": sum(r["stars"] for r in reviews) / len(reviews),
            "review_date_range": {
                "earliest": min(r["timestamp"] for r in reviews),
                "latest": max(r["timestamp"] for r in reviews)
            },
            "summary": final_summary,
            "config": {
                "max_sentences": self.config.max_sentences,
                "max_length": self.config.max_length,
                "aspects": self.config.aspects
            }
        }
        
        return restaurant_summary
    
    def run(self, split: str = "test") -> Dict[str, Any]:
        """Run the complete summarization pipeline."""
        
        console.print(f"[bold blue]Starting summarization pipeline for {split} split[/bold blue]")
        
        # Load models
        self.load_models()
        
        # Load data
        restaurants = self.load_restaurant_data(split)
        
        # Process each restaurant
        results = {}
        
        for restaurant_id, reviews in track(
            restaurants.items(), 
            description="Generating summaries"
        ):
            try:
                summary = self.summarize_restaurant(restaurant_id, reviews)
                results[restaurant_id] = summary
                
                # Save individual summary if requested
                if self.config.save_individual_summaries:
                    output_dir = Path(self.config.output_dir) / "individual_summaries"
                    output_dir.mkdir(parents=True, exist_ok=True)
                    
                    summary_file = output_dir / f"{restaurant_id}_summary.json"
                    with open(summary_file, 'w', encoding='utf-8') as f:
                        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)
                
            except Exception as e:
                logger.error(f"Failed to summarize restaurant {restaurant_id}: {e}")
                continue
        
        # Create combined report
        report = {
            "split": split,
            "num_restaurants": len(results),
            "total_reviews": sum(r["num_reviews"] for r in results.values()),
            "config": self.config.__dict__,
            "results": results
        }
        
        # Save combined report
        if self.config.save_combined_report:
            output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            report_file = output_dir / f"summarization_report_{split}.json"
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2, default=str)
            
            console.print(f"[bold green]Report saved to {report_file}[/bold green]")
        
        # Print summary statistics
        console.print(f"\n[bold green]Summarization completed![/bold green]")
        console.print(f"• Processed {len(results)} restaurants")
        console.print(f"• Total reviews: {sum(r['num_reviews'] for r in results.values())}")
        console.print(f"• Average summary length: {np.mean([r['summary']['summary_length'] for r in results.values()]):.1f} characters")
        
        return report


def load_config(config_path: str) -> SummarizationConfig:
    """Load summarization configuration."""
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    return SummarizationConfig(**config_dict)


def main(
    config: str = typer.Option("configs/gen_summ.yaml", help="Configuration file path"),
    split: str = typer.Option("test", help="Dataset split to process"),
    output_dir: str = typer.Option(None, help="Output directory override"),
    model_path: str = typer.Option(None, help="Model path override"),
    max_restaurants: int = typer.Option(None, help="Maximum restaurants to process"),
    debug: bool = typer.Option(False, help="Enable debug mode")
) -> None:
    """Run summarization pipeline."""
    
    # Setup logging
    setup_logging(level=logging.DEBUG if debug else logging.INFO)
    
    # Set seed
    set_seed(42)
    
    try:
        # Load configuration
        if Path(config).exists():
            pipeline_config = load_config(config)
        else:
            pipeline_config = SummarizationConfig()
        
        # Apply CLI overrides
        if output_dir:
            pipeline_config.output_dir = output_dir
        if model_path:
            pipeline_config.model_path = model_path
        
        # Create pipeline
        pipeline = SummarizationPipeline(pipeline_config)
        
        # Run pipeline
        report = pipeline.run(split)
        
        console.print(f"[bold green]Pipeline completed successfully![/bold green]")
        console.print(f"Results saved to: {pipeline_config.output_dir}")
        
        logger.info("Summarization pipeline completed successfully")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise


if __name__ == "__main__":
    import numpy as np  # Import here to avoid circular imports
    typer.run(main)
