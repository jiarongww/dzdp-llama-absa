"""LoRA-based ABSA model implementation."""

import logging
from typing import Dict, List, Optional, Tuple, Union, Any
import json

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    BitsAndBytesConfig, TrainingArguments
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
import bitsandbytes as bnb

from ..data.schema import ABSAOutput, parse_absa_output
from ..data.prompts import create_absa_prompt, format_chat_template


logger = logging.getLogger(__name__)


class LoraABSAConfig:
    """Configuration for LoRA ABSA model."""
    
    def __init__(
        self,
        model_name: str = "meta-llama/Llama-2-7b-chat-hf",
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        lora_target_modules: List[str] = None,
        use_4bit: bool = True,
        use_flash_attention: bool = False,
        max_length: int = 512,
        pad_token: str = "<pad>",
        **kwargs
    ):
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules or ["q_proj", "v_proj", "k_proj", "o_proj"]
        self.use_4bit = use_4bit
        self.use_flash_attention = use_flash_attention
        self.max_length = max_length
        self.pad_token = pad_token
        
        # Additional config
        for key, value in kwargs.items():
            setattr(self, key, value)


class LoraABSAModel:
    """LoRA-fine-tuned LLaMA model for ABSA."""
    
    def __init__(self, config: LoraABSAConfig):
        self.config = config
        self.tokenizer = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initializing LoRA ABSA model with config: {config.__dict__}")
    
    def load_model(self, checkpoint_path: Optional[str] = None) -> None:
        """Load base model and apply LoRA."""
        logger.info(f"Loading model: {self.config.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=True,
            padding_side="left"
        )
        
        # Add pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.config.pad_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Setup quantization config
        quantization_config = None
        if self.config.use_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        
        # Load base model
        model_kwargs = {
            "quantization_config": quantization_config,
            "device_map": "auto",
            "torch_dtype": torch.float16,
            "trust_remote_code": True,
        }
        
        if self.config.use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_name,
            **model_kwargs
        )
        
        # Resize token embeddings if needed
        if len(self.tokenizer) > self.model.config.vocab_size:
            self.model.resize_token_embeddings(len(self.tokenizer))
        
        # Apply LoRA if training (not loading checkpoint)
        if checkpoint_path is None:
            self._apply_lora()
        else:
            self._load_checkpoint(checkpoint_path)
        
        # Enable gradient checkpointing for memory efficiency
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        
        logger.info(f"Model loaded successfully. Device: {self.device}")
    
    def _apply_lora(self) -> None:
        """Apply LoRA configuration to the model."""
        logger.info("Applying LoRA configuration")
        
        # Find target modules
        target_modules = self._find_target_modules()
        
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            target_modules=target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        self.model = get_peft_model(self.model, lora_config)
        
        # Print trainable parameters
        self.model.print_trainable_parameters()
    
    def _find_target_modules(self) -> List[str]:
        """Find target modules for LoRA."""
        # Common LLaMA attention modules
        default_targets = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        
        # Find which modules exist in the model
        target_modules = []
        for name, module in self.model.named_modules():
            for target in default_targets:
                if target in name and isinstance(module, (nn.Linear, bnb.nn.Linear4bit, bnb.nn.Linear8bitLt)):
                    if target not in target_modules:
                        target_modules.append(target)
        
        # Use config targets if specified, otherwise use found targets
        final_targets = self.config.lora_target_modules
        if not final_targets:
            final_targets = target_modules
        
        logger.info(f"Using LoRA target modules: {final_targets}")
        return final_targets
    
    def _load_checkpoint(self, checkpoint_path: str) -> None:
        """Load LoRA checkpoint."""
        logger.info(f"Loading LoRA checkpoint from {checkpoint_path}")
        self.model = PeftModel.from_pretrained(self.model, checkpoint_path)
    
    def save_checkpoint(self, output_dir: str) -> None:
        """Save LoRA adapters."""
        logger.info(f"Saving LoRA checkpoint to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
    
    def merge_and_save(self, output_dir: str) -> None:
        """Merge LoRA weights and save full model."""
        logger.info(f"Merging LoRA weights and saving to {output_dir}")
        
        # Merge weights
        merged_model = self.model.merge_and_unload()
        
        # Save merged model
        merged_model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
    
    def prepare_inputs(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Prepare inputs for training/inference."""
        # Tokenize texts
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.config.max_length,
            return_tensors="pt"
        )
        
        # Move to device
        for key in encodings:
            encodings[key] = encodings[key].to(self.device)
        
        return encodings
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, 
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        
        return {
            "loss": outputs.loss if labels is not None else None,
            "logits": outputs.logits,
            "hidden_states": outputs.hidden_states if hasattr(outputs, "hidden_states") else None
        }
    
    @torch.no_grad()
    def generate(self, texts: List[str], generation_config: Optional[Dict] = None) -> List[str]:
        """Generate responses for input texts."""
        self.model.eval()
        
        # Default generation config
        default_config = {
            "max_new_tokens": 256,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True,
            "repetition_penalty": 1.1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        
        if generation_config:
            default_config.update(generation_config)
        
        # Prepare inputs
        inputs = self.prepare_inputs(texts)
        input_length = inputs["input_ids"].shape[1]
        
        # Generate
        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            **default_config
        )
        
        # Decode only the generated part
        generated_texts = []
        for output in outputs:
            generated_part = output[input_length:]
            text = self.tokenizer.decode(generated_part, skip_special_tokens=True)
            generated_texts.append(text.strip())
        
        return generated_texts
    
    def predict_absa(self, review_texts: List[str], 
                     generation_config: Optional[Dict] = None) -> List[ABSAOutput]:
        """Predict ABSA for review texts."""
        # Create prompts
        prompts = [create_absa_prompt(text) for text in review_texts]
        
        # Generate responses
        responses = self.generate(prompts, generation_config)
        
        # Parse outputs
        predictions = []
        for response in responses:
            try:
                # Extract JSON from response
                json_start = response.find('{')
                json_end = response.rfind('}') + 1
                
                if json_start >= 0 and json_end > json_start:
                    json_text = response[json_start:json_end]
                    prediction = parse_absa_output(json_text)
                else:
                    prediction = ABSAOutput()  # Empty output for invalid responses
                
                predictions.append(prediction)
                
            except Exception as e:
                logger.warning(f"Failed to parse ABSA output: {e}")
                predictions.append(ABSAOutput())
        
        return predictions
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        info = {
            "model_name": self.config.model_name,
            "lora_config": {
                "r": self.config.lora_r,
                "alpha": self.config.lora_alpha,
                "dropout": self.config.lora_dropout,
                "target_modules": self.config.lora_target_modules
            },
            "device": str(self.device),
            "use_4bit": self.config.use_4bit,
            "use_flash_attention": self.config.use_flash_attention
        }
        
        if hasattr(self.model, "get_nb_trainable_parameters"):
            trainable, total = self.model.get_nb_trainable_parameters()
            info["trainable_parameters"] = trainable
            info["total_parameters"] = total
            info["trainable_percentage"] = 100 * trainable / total
        
        return info


def create_model_from_config(config_dict: Dict[str, Any]) -> LoraABSAModel:
    """Create model from configuration dictionary."""
    config = LoraABSAConfig(**config_dict)
    model = LoraABSAModel(config)
    return model


# Training utilities
def prepare_training_data(examples: List[Dict[str, str]], tokenizer: AutoTokenizer, 
                         max_length: int = 512) -> Dict[str, List[torch.Tensor]]:
    """Prepare training data from instruction examples."""
    input_ids = []
    attention_masks = []
    labels = []
    
    for example in examples:
        text = example["text"]
        
        # Tokenize
        encoding = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        input_ids.append(encoding["input_ids"].squeeze())
        attention_masks.append(encoding["attention_mask"].squeeze())
        
        # Labels are same as input_ids for causal LM
        labels.append(encoding["input_ids"].squeeze().clone())
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_masks,
        "labels": labels
    }


class ABSADataCollator:
    """Data collator for ABSA training."""
    
    def __init__(self, tokenizer: AutoTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate batch of examples."""
        # Extract texts
        texts = [ex["text"] for ex in examples]
        
        # Tokenize
        batch = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Labels are same as input_ids for causal LM
        batch["labels"] = batch["input_ids"].clone()
        
        return batch
