"""Metrics computation utilities."""

import logging
from typing import Dict, List, Tuple, Any
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, classification_report


logger = logging.getLogger(__name__)


def compute_f1_metrics(predictions: List[List[Tuple]], 
                      ground_truth: List[List[Tuple]]) -> Dict[str, float]:
    """
    Compute F1 metrics for attribute extraction.
    
    Args:
        predictions: List of predicted spans for each example
        ground_truth: List of gold spans for each example
    
    Returns:
        Dictionary with precision, recall, F1 scores
    """
    
    # Flatten all predictions and ground truth
    all_pred = set()
    all_gold = set()
    
    for i, (pred, gold) in enumerate(zip(predictions, ground_truth)):
        # Add example index to make spans unique across examples
        pred_with_idx = {(i, span) for span in pred}
        gold_with_idx = {(i, span) for span in gold}
        
        all_pred.update(pred_with_idx)
        all_gold.update(gold_with_idx)
    
    # Compute metrics
    tp = len(all_pred & all_gold)
    fp = len(all_pred - all_gold)
    fn = len(all_gold - all_pred)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn
    }


def compute_accuracy_metrics(predictions: List[str], 
                           ground_truth: List[str]) -> Dict[str, float]:
    """
    Compute accuracy metrics for classification.
    
    Args:
        predictions: List of predicted labels
        ground_truth: List of gold labels
    
    Returns:
        Dictionary with accuracy and other metrics
    """
    
    if not predictions or not ground_truth:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    
    accuracy = accuracy_score(ground_truth, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        ground_truth, predictions, average='macro', zero_division=0
    )
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def compute_training_metrics(eval_pred) -> Dict[str, float]:
    """Compute metrics for training evaluation."""
    
    predictions, labels = eval_pred
    
    # For causal LM, we typically just compute perplexity
    # This is a placeholder for more sophisticated metrics
    
    return {
        "perplexity": np.exp(np.mean(predictions))
    }


def compute_rouge_metrics(predictions: List[str], 
                         references: List[str]) -> Dict[str, float]:
    """
    Compute ROUGE metrics for summarization.
    
    Args:
        predictions: List of predicted summaries
        references: List of reference summaries
    
    Returns:
        Dictionary with ROUGE scores
    """
    
    try:
        from rouge_score import rouge_scorer
        
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        
        scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
        
        for pred, ref in zip(predictions, references):
            score = scorer.score(ref, pred)
            for key in scores:
                scores[key].append(score[key].fmeasure)
        
        # Average scores
        return {
            f"{key}_f1": np.mean(scores[key]) for key in scores
        }
        
    except ImportError:
        logger.warning("rouge_score not available. Install with: pip install rouge-score")
        return {"rouge1_f1": 0.0, "rouge2_f1": 0.0, "rougeL_f1": 0.0}


def compute_bleu_score(predictions: List[str], 
                      references: List[List[str]]) -> float:
    """
    Compute BLEU score for text generation.
    
    Args:
        predictions: List of predicted texts
        references: List of reference texts (each can have multiple references)
    
    Returns:
        BLEU score
    """
    
    try:
        from nltk.translate.bleu_score import corpus_bleu
        import nltk
        
        # Download required NLTK data
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        # Tokenize predictions and references
        pred_tokens = [pred.split() for pred in predictions]
        ref_tokens = [[ref.split() for ref in refs] for refs in references]
        
        # Compute BLEU
        bleu = corpus_bleu(ref_tokens, pred_tokens)
        
        return bleu
        
    except ImportError:
        logger.warning("NLTK not available for BLEU computation")
        return 0.0


def compute_aspect_metrics(predictions: List[Dict[str, Any]], 
                          ground_truth: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute aspect-level metrics for ABSA.
    
    Args:
        predictions: List of predicted ABSA outputs
        ground_truth: List of gold ABSA outputs
    
    Returns:
        Dictionary with aspect-level metrics
    """
    
    # Extract attributes and sentiments
    pred_attributes = []
    gold_attributes = []
    pred_sentiments = []
    gold_sentiments = []
    
    for pred, gold in zip(predictions, ground_truth):
        # Attributes (as spans)
        pred_attrs = [(attr.get("span", []), attr.get("label", "")) 
                     for attr in pred.get("attributes", [])]
        gold_attrs = [(attr.get("span", []), attr.get("label", "")) 
                     for attr in gold.get("attributes", [])]
        
        pred_attributes.append(pred_attrs)
        gold_attributes.append(gold_attrs)
        
        # Sentiments (as attribute-polarity pairs)
        pred_sents = [(sent.get("attribute", ""), sent.get("polarity", "")) 
                     for sent in pred.get("sentiments", [])]
        gold_sents = [(sent.get("attribute", ""), sent.get("polarity", "")) 
                     for sent in gold.get("sentiments", [])]
        
        pred_sentiments.append(pred_sents)
        gold_sentiments.append(gold_sents)
    
    # Compute metrics
    attr_metrics = compute_f1_metrics(pred_attributes, gold_attributes)
    
    # For sentiment, we need to flatten to compute accuracy
    pred_sent_flat = [polarity for sents in pred_sentiments for _, polarity in sents]
    gold_sent_flat = [polarity for sents in gold_sentiments for _, polarity in sents]
    
    if pred_sent_flat and gold_sent_flat:
        sent_metrics = compute_accuracy_metrics(pred_sent_flat, gold_sent_flat)
    else:
        sent_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    
    return {
        "attribute_extraction": attr_metrics,
        "sentiment_classification": sent_metrics
    }
