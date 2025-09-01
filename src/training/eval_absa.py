"""Evaluation script for ABSA model."""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple
from collections import defaultdict

import torch
import typer
import yaml
from rich.console import Console
from rich.table import Table
from rich.progress import track
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np

from ..models.lora_absa import LoraABSAModel, LoraABSAConfig
from ..data.build_dataset import ABSADatasetBuilder, DatasetConfig
from ..data.schema import ABSAOutput, AttributeSpan, SentimentLabel, ATTRIBUTE_LABELS
from ..utils.logging import setup_logging
from ..utils.seed import set_seed
from ..utils.metrics import compute_f1_metrics, compute_accuracy_metrics


logger = logging.getLogger(__name__)
console = Console()


class ABSAEvaluator:
    """Evaluator for ABSA model."""
    
    def __init__(self, model: LoraABSAModel, generation_config: Dict[str, Any] = None):
        self.model = model
        self.generation_config = generation_config or {
            "max_new_tokens": 256,
            "temperature": 0.1,  # Lower temperature for evaluation
            "top_p": 0.9,
            "do_sample": True,
            "repetition_penalty": 1.1
        }
    
    def evaluate_attributes(self, predictions: List[ABSAOutput], 
                          gold_labels: List[List[Dict]]) -> Dict[str, float]:
        """Evaluate attribute extraction."""
        
        # Convert to sets for comparison
        pred_spans = []
        gold_spans = []
        
        for pred, gold in zip(predictions, gold_labels):
            # Predicted spans
            pred_set = set()
            for attr in pred.attributes:
                if "span" in attr and "label" in attr:
                    span_tuple = (tuple(attr["span"]), attr["label"])
                    pred_set.add(span_tuple)
            pred_spans.append(pred_set)
            
            # Gold spans
            gold_set = set()
            for attr in gold:
                if "span" in attr and "label" in attr:
                    span_tuple = (tuple(attr["span"]), attr["label"])
                    gold_set.add(span_tuple)
            gold_spans.append(gold_set)
        
        # Compute metrics
        total_pred = sum(len(spans) for spans in pred_spans)
        total_gold = sum(len(spans) for spans in gold_spans)
        total_correct = sum(len(p & g) for p, g in zip(pred_spans, gold_spans))
        
        precision = total_correct / total_pred if total_pred > 0 else 0.0
        recall = total_correct / total_gold if total_gold > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total_predicted": total_pred,
            "total_gold": total_gold,
            "total_correct": total_correct
        }
    
    def evaluate_sentiments(self, predictions: List[ABSAOutput], 
                          gold_labels: List[List[Dict]]) -> Dict[str, float]:
        """Evaluate sentiment classification."""
        
        # Collect all predictions and gold labels
        pred_labels = []
        gold_labels_flat = []
        
        for pred, gold in zip(predictions, gold_labels):
            # Create mappings
            pred_sentiments = {s["attribute"]: s["polarity"] for s in pred.sentiments if "attribute" in s and "polarity" in s}
            gold_sentiments = {s["attribute"]: s["polarity"] for s in gold if "attribute" in s and "polarity" in s}
            
            # Get all attributes that appear in either prediction or gold
            all_attributes = set(pred_sentiments.keys()) | set(gold_sentiments.keys())
            
            for attr in all_attributes:
                pred_pol = pred_sentiments.get(attr, "neu")  # Default to neutral
                gold_pol = gold_sentiments.get(attr, "neu")
                
                pred_labels.append(pred_pol)
                gold_labels_flat.append(gold_pol)
        
        if not pred_labels:
            return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
        
        # Compute metrics
        accuracy = accuracy_score(gold_labels_flat, pred_labels)
        precision, recall, f1, _ = precision_recall_fscore_support(
            gold_labels_flat, pred_labels, average="macro", zero_division=0
        )
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "total_samples": len(pred_labels)
        }
    
    def evaluate_per_attribute(self, predictions: List[ABSAOutput], 
                             gold_labels: List[List[Dict]]) -> Dict[str, Dict[str, float]]:
        """Evaluate performance per attribute type."""
        
        results = {}
        
        for attribute in ATTRIBUTE_LABELS:
            # Filter predictions and gold for this attribute
            attr_pred_spans = []
            attr_gold_spans = []
            
            for pred, gold in zip(predictions, gold_labels):
                # Predicted spans for this attribute
                pred_spans = []
                for attr_data in pred.attributes:
                    if attr_data.get("label") == attribute:
                        pred_spans.append(tuple(attr_data["span"]))
                attr_pred_spans.append(set(pred_spans))
                
                # Gold spans for this attribute
                gold_spans = []
                for attr_data in gold:
                    if attr_data.get("label") == attribute:
                        gold_spans.append(tuple(attr_data["span"]))
                attr_gold_spans.append(set(gold_spans))
            
            # Compute metrics for this attribute
            total_pred = sum(len(spans) for spans in attr_pred_spans)
            total_gold = sum(len(spans) for spans in attr_gold_spans)
            total_correct = sum(len(p & g) for p, g in zip(attr_pred_spans, attr_gold_spans))
            
            precision = total_correct / total_pred if total_pred > 0 else 0.0
            recall = total_correct / total_gold if total_gold > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            results[attribute] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": total_gold
            }
        
        return results
    
    def evaluate_dataset(self, dataset, batch_size: int = 8) -> Dict[str, Any]:
        """Evaluate model on a dataset."""
        
        logger.info(f"Evaluating on {len(dataset)} samples...")
        
        predictions = []
        gold_attributes = []
        gold_sentiments = []
        
        # Process in batches
        for i in track(range(0, len(dataset), batch_size), description="Evaluating"):
            batch = dataset[i:i+batch_size]
            
            # Extract texts and gold labels
            texts = [item["text"] for item in batch]
            batch_gold_attrs = [item.get("gold_attributes", []) for item in batch]
            batch_gold_sents = [item.get("gold_sentiments", []) for item in batch]
            
            # Predict
            batch_predictions = self.model.predict_absa(texts, self.generation_config)
            
            predictions.extend(batch_predictions)
            gold_attributes.extend(batch_gold_attrs)
            gold_sentiments.extend(batch_gold_sents)
        
        # Compute metrics
        attr_metrics = self.evaluate_attributes(predictions, gold_attributes)
        sent_metrics = self.evaluate_sentiments(predictions, gold_sentiments)
        per_attr_metrics = self.evaluate_per_attribute(predictions, gold_attributes)
        
        return {
            "attribute_extraction": attr_metrics,
            "sentiment_classification": sent_metrics,
            "per_attribute": per_attr_metrics,
            "num_samples": len(dataset),
            "predictions": [pred.dict() for pred in predictions],  # Store for analysis
        }


def load_model(model_path: str, config_path: str = None) -> LoraABSAModel:
    """Load trained model."""
    
    # Load model config
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        model_config = LoraABSAConfig(
            model_name=config_dict.get("model_name", "meta-llama/Llama-2-7b-chat-hf"),
            lora_r=config_dict.get("lora_r", 16),
            lora_alpha=config_dict.get("lora_alpha", 32),
            lora_dropout=config_dict.get("lora_dropout", 0.1),
            lora_target_modules=config_dict.get("lora_target_modules", ["q_proj", "v_proj"]),
            use_4bit=config_dict.get("use_4bit", True),
            max_length=config_dict.get("max_length", 512)
        )
    else:
        # Default config
        model_config = LoraABSAConfig()
    
    # Load model
    model = LoraABSAModel(model_config)
    model.load_model(checkpoint_path=model_path)
    
    return model


def print_results(results: Dict[str, Any]) -> None:
    """Print evaluation results in a nice format."""
    
    console.print("\n[bold blue]ABSA Evaluation Results[/bold blue]")
    
    # Attribute extraction results
    attr_results = results["attribute_extraction"]
    console.print(f"\n[bold green]Attribute Extraction:[/bold green]")
    console.print(f"• Precision: {attr_results['precision']:.4f}")
    console.print(f"• Recall: {attr_results['recall']:.4f}")
    console.print(f"• F1: {attr_results['f1']:.4f}")
    console.print(f"• Total Predicted: {attr_results['total_predicted']}")
    console.print(f"• Total Gold: {attr_results['total_gold']}")
    console.print(f"• Correct: {attr_results['total_correct']}")
    
    # Sentiment classification results
    sent_results = results["sentiment_classification"]
    console.print(f"\n[bold green]Sentiment Classification:[/bold green]")
    console.print(f"• Accuracy: {sent_results['accuracy']:.4f}")
    console.print(f"• Precision (macro): {sent_results['precision']:.4f}")
    console.print(f"• Recall (macro): {sent_results['recall']:.4f}")
    console.print(f"• F1 (macro): {sent_results['f1']:.4f}")
    console.print(f"• Total Samples: {sent_results['total_samples']}")
    
    # Per-attribute results
    per_attr = results["per_attribute"]
    
    table = Table(title="Per-Attribute Performance")
    table.add_column("Attribute", style="cyan")
    table.add_column("Precision", style="green")
    table.add_column("Recall", style="green")
    table.add_column("F1", style="green")
    table.add_column("Support", style="yellow")
    
    for attr, metrics in per_attr.items():
        table.add_row(
            attr,
            f"{metrics['precision']:.4f}",
            f"{metrics['recall']:.4f}",
            f"{metrics['f1']:.4f}",
            str(metrics['support'])
        )
    
    console.print(table)
    
    # Target metrics comparison
    console.print(f"\n[bold yellow]Target Metrics Comparison:[/bold yellow]")
    
    target_attr_f1 = 0.867
    target_sent_acc = 0.893
    
    actual_attr_f1 = attr_results['f1']
    actual_sent_acc = sent_results['accuracy']
    
    attr_status = "✅ PASS" if abs(actual_attr_f1 - target_attr_f1) <= 0.005 else "❌ FAIL"
    sent_status = "✅ PASS" if abs(actual_sent_acc - target_sent_acc) <= 0.005 else "❌ FAIL"
    
    console.print(f"• Attribute F1: {actual_attr_f1:.4f} (target: {target_attr_f1:.4f}) {attr_status}")
    console.print(f"• Sentiment Acc: {actual_sent_acc:.4f} (target: {target_sent_acc:.4f}) {sent_status}")


def main(
    model_path: str = typer.Option(..., help="Path to trained model"),
    config: str = typer.Option("configs/train_lora.yaml", help="Training config path"),
    split: str = typer.Option("test", help="Dataset split to evaluate"),
    data_path: str = typer.Option("data/sample/reviews.jsonl", help="Data file path"),
    splits_path: str = typer.Option("data/sample/splits.json", help="Splits file path"),
    output_dir: str = typer.Option("outputs/reports", help="Output directory for results"),
    batch_size: int = typer.Option(8, help="Evaluation batch size"),
    max_samples: int = typer.Option(None, help="Maximum samples to evaluate"),
    debug: bool = typer.Option(False, help="Enable debug mode")
) -> None:
    """Evaluate ABSA model."""
    
    # Setup logging
    setup_logging(level=logging.DEBUG if debug else logging.INFO)
    
    # Set seed for reproducibility
    set_seed(42)
    
    try:
        # Load model
        console.print(f"[bold blue]Loading model from {model_path}...[/bold blue]")
        model = load_model(model_path, config)
        
        # Load dataset
        console.print(f"[bold blue]Loading dataset...[/bold blue]")
        dataset_config = DatasetConfig(
            data_path=data_path,
            splits_path=splits_path
        )
        
        builder = ABSADatasetBuilder(dataset_config)
        builder.load_reviews()
        builder.load_splits()
        
        # Get evaluation dataset
        eval_dataset = builder.build_evaluation_dataset(split)
        
        if max_samples:
            eval_dataset = eval_dataset.select(range(min(max_samples, len(eval_dataset))))
        
        console.print(f"Evaluating on {len(eval_dataset)} {split} samples")
        
        # Create evaluator
        evaluator = ABSAEvaluator(model)
        
        # Evaluate
        results = evaluator.evaluate_dataset(eval_dataset, batch_size)
        
        # Print results
        print_results(results)
        
        # Save results
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results_file = output_path / f"absa_eval_{split}.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        
        console.print(f"\n[bold green]Results saved to {results_file}[/bold green]")
        
        # Generate summary report
        summary = {
            "model_path": model_path,
            "split": split,
            "num_samples": len(eval_dataset),
            "attribute_f1": results["attribute_extraction"]["f1"],
            "sentiment_accuracy": results["sentiment_classification"]["accuracy"],
            "target_attr_f1": 0.867,
            "target_sent_acc": 0.893,
            "attr_f1_diff": results["attribute_extraction"]["f1"] - 0.867,
            "sent_acc_diff": results["sentiment_classification"]["accuracy"] - 0.893,
            "passes_targets": (
                abs(results["attribute_extraction"]["f1"] - 0.867) <= 0.005 and
                abs(results["sentiment_classification"]["accuracy"] - 0.893) <= 0.005
            )
        }
        
        summary_file = output_path / f"absa_summary_{split}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        console.print(f"[bold green]Summary saved to {summary_file}[/bold green]")
        
        logger.info("Evaluation completed successfully")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    typer.run(main)
