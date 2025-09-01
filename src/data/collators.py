"""Data collators for ABSA training."""

from typing import Any, Dict, List, Optional, Union
import torch
from transformers import DataCollatorForLanguageModeling
from dataclasses import dataclass


@dataclass
class DataCollatorForABSA:
    """
    Data collator for ABSA instruction tuning.
    
    This collator handles tokenization and padding for instruction-style
    ABSA training examples.
    """
    
    tokenizer: Any
    max_length: int = 512
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate a batch of instruction examples.
        
        Args:
            features: List of examples with 'text' field
            
        Returns:
            Dictionary with tokenized and padded inputs
        """
        
        # Extract texts from features
        texts = [example["text"] for example in features]
        
        # Tokenize the batch
        batch = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors=self.return_tensors,
            pad_to_multiple_of=self.pad_to_multiple_of
        )
        
        # For causal LM, labels are the same as input_ids
        if "input_ids" in batch:
            batch["labels"] = batch["input_ids"].clone()
            
            # Mask padding tokens in labels
            if "attention_mask" in batch:
                # Set labels to -100 for padding tokens (ignored in loss computation)
                batch["labels"] = torch.where(
                    batch["attention_mask"].bool(),
                    batch["labels"],
                    -100
                )
        
        return batch


@dataclass  
class DataCollatorForEvaluation:
    """
    Data collator for ABSA evaluation.
    
    This collator handles evaluation examples that may have additional
    metadata fields.
    """
    
    tokenizer: Any
    max_length: int = 512
    return_tensors: str = "pt"
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate a batch of evaluation examples.
        
        Args:
            features: List of examples with various fields
            
        Returns:
            Dictionary with tokenized inputs and metadata
        """
        
        # Extract texts for tokenization
        texts = [example["text"] for example in features]
        
        # Tokenize
        batch = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors=self.return_tensors
        )
        
        # Preserve metadata fields
        metadata_fields = ["review_id", "restaurant_id", "stars", "timestamp", 
                          "gold_attributes", "gold_sentiments", "meta"]
        
        for field in metadata_fields:
            if field in features[0]:
                batch[field] = [example.get(field) for example in features]
        
        return batch


class DataCollatorForSummarization:
    """
    Data collator for summarization tasks.
    
    This collator handles restaurant-level data for summarization.
    """
    
    def __init__(self, max_reviews_per_restaurant: int = 50):
        self.max_reviews_per_restaurant = max_reviews_per_restaurant
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate restaurant data for summarization.
        
        Args:
            features: List of restaurant examples
            
        Returns:
            Dictionary with restaurant data
        """
        
        batch = {
            "restaurant_ids": [],
            "reviews": [],
            "metadata": []
        }
        
        for example in features:
            batch["restaurant_ids"].append(example["restaurant_id"])
            
            # Limit number of reviews per restaurant
            reviews = example["reviews"][:self.max_reviews_per_restaurant]
            batch["reviews"].append(reviews)
            
            batch["metadata"].append(example.get("meta", {}))
        
        return batch


def create_data_collator(collator_type: str, tokenizer: Any, **kwargs) -> Any:
    """
    Factory function to create data collators.
    
    Args:
        collator_type: Type of collator ("absa", "evaluation", "summarization")
        tokenizer: Tokenizer instance
        **kwargs: Additional arguments for the collator
        
    Returns:
        Data collator instance
    """
    
    if collator_type == "absa":
        return DataCollatorForABSA(tokenizer=tokenizer, **kwargs)
    elif collator_type == "evaluation":
        return DataCollatorForEvaluation(tokenizer=tokenizer, **kwargs)
    elif collator_type == "summarization":
        return DataCollatorForSummarization(**kwargs)
    elif collator_type == "language_modeling":
        return DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,  # Causal LM, not masked LM
            **kwargs
        )
    else:
        raise ValueError(f"Unknown collator type: {collator_type}")


# Utility functions for data preparation
def prepare_instruction_batch(examples: List[str], tokenizer: Any, 
                            max_length: int = 512) -> Dict[str, torch.Tensor]:
    """
    Prepare a batch of instruction examples for training.
    
    Args:
        examples: List of instruction strings
        tokenizer: Tokenizer instance
        max_length: Maximum sequence length
        
    Returns:
        Tokenized batch ready for training
    """
    
    batch = tokenizer(
        examples,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt"
    )
    
    # Set labels for causal LM
    batch["labels"] = batch["input_ids"].clone()
    
    return batch


def mask_instruction_labels(input_ids: torch.Tensor, 
                          attention_mask: torch.Tensor,
                          instruction_end_token: str = "### Response:",
                          tokenizer: Any) -> torch.Tensor:
    """
    Mask instruction part in labels to only compute loss on response.
    
    Args:
        input_ids: Input token IDs
        attention_mask: Attention mask
        instruction_end_token: Token marking end of instruction
        tokenizer: Tokenizer instance
        
    Returns:
        Masked labels tensor
    """
    
    labels = input_ids.clone()
    
    # Find instruction end token
    instruction_end_id = tokenizer.encode(instruction_end_token, add_special_tokens=False)
    
    if instruction_end_id:
        end_token_id = instruction_end_id[0]
        
        # Mask everything before the response
        for i, seq in enumerate(input_ids):
            # Find where instruction ends
            end_positions = (seq == end_token_id).nonzero(as_tuple=True)[0]
            
            if len(end_positions) > 0:
                end_pos = end_positions[0].item() + 1  # Start after the end token
                labels[i, :end_pos] = -100
    
    # Also mask padding tokens
    labels = torch.where(attention_mask.bool(), labels, -100)
    
    return labels
