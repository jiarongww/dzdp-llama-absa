"""Training script for LoRA ABSA model."""

import os
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field

import torch
import typer
import yaml
import wandb
from rich.console import Console
from rich.table import Table
from transformers import (
    TrainingArguments, Trainer, DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup
)
from datasets import Dataset

from ..models.lora_absa import LoraABSAModel, LoraABSAConfig, ABSADataCollator
from ..data.build_dataset import ABSADatasetBuilder, DatasetConfig
from ..utils.logging import setup_logging
from ..utils.seed import set_seed
from ..utils.metrics import compute_training_metrics


logger = logging.getLogger(__name__)
console = Console()


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Model config
    model_name: str = "meta-llama/Llama-2-7b-chat-hf"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj"])
    use_4bit: bool = True
    use_flash_attention: bool = False
    
    # Data config
    data_path: str = "data/sample/reviews.jsonl"
    splits_path: str = "data/sample/splits.json"
    max_length: int = 512
    instruction_format: str = "alpaca"
    
    # Training config
    output_dir: str = "outputs/models/lora_absa"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    
    # Evaluation config
    evaluation_strategy: str = "steps"
    eval_steps: int = 100
    save_strategy: str = "steps"
    save_steps: int = 100
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    
    # Logging config
    logging_steps: int = 10
    report_to: str = "none"  # "wandb" to enable wandb logging
    run_name: Optional[str] = None
    
    # Generation config for evaluation
    generation_config: dict = field(default_factory=lambda: {
        "max_new_tokens": 256,
        "temperature": 0.7,
        "top_p": 0.9,
        "do_sample": True
    })
    
    # Misc
    seed: int = 42
    fp16: bool = True
    dataloader_num_workers: int = 4
    remove_unused_columns: bool = False


class ABSATrainer(Trainer):
    """Custom trainer for ABSA with generation evaluation."""
    
    def __init__(self, model_wrapper: LoraABSAModel, **kwargs):
        self.model_wrapper = model_wrapper
        super().__init__(**kwargs)
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """Compute training loss."""
        # Forward pass through our model wrapper
        outputs = self.model_wrapper.forward(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["labels"]
        )
        
        loss = outputs["loss"]
        
        if return_outputs:
            return loss, {"logits": outputs["logits"]}
        
        return loss


def load_config(config_path: str) -> TrainingConfig:
    """Load training configuration from YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f)
    
    return TrainingConfig(**config_dict)


def setup_wandb(config: TrainingConfig) -> None:
    """Setup wandb logging."""
    if config.report_to == "wandb":
        wandb.init(
            project="dzdp-llama-absa",
            name=config.run_name,
            config=config.__dict__
        )


def create_datasets(config: TrainingConfig) -> tuple[Dataset, Dataset]:
    """Create training and validation datasets."""
    logger.info("Creating datasets...")
    
    # Setup dataset config
    dataset_config = DatasetConfig(
        data_path=config.data_path,
        splits_path=config.splits_path,
        max_length=config.max_length,
        instruction_format=config.instruction_format,
        seed=config.seed
    )
    
    # Build datasets
    builder = ABSADatasetBuilder(dataset_config)
    builder.load_reviews()
    builder.load_splits()
    
    # Create instruction datasets
    train_dataset = builder.build_instruction_dataset("train")
    eval_dataset = builder.build_instruction_dataset("valid")
    
    logger.info(f"Created datasets - Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")
    
    return train_dataset, eval_dataset


def main(
    config_path: str = typer.Option("configs/train_lora.yaml", help="Path to training config"),
    output_dir: str = typer.Option(None, help="Output directory override"),
    model_name: str = typer.Option(None, help="Model name override"),
    epochs: int = typer.Option(None, help="Number of epochs override"),
    batch_size: int = typer.Option(None, help="Batch size override"),
    learning_rate: float = typer.Option(None, help="Learning rate override"),
    use_wandb: bool = typer.Option(False, help="Enable wandb logging"),
    debug: bool = typer.Option(False, help="Enable debug mode")
) -> None:
    """Train LoRA ABSA model."""
    
    # Setup logging
    setup_logging(level=logging.DEBUG if debug else logging.INFO)
    
    # Load configuration
    config = load_config(config_path)
    
    # Apply CLI overrides
    if output_dir:
        config.output_dir = output_dir
    if model_name:
        config.model_name = model_name
    if epochs:
        config.num_train_epochs = epochs
    if batch_size:
        config.per_device_train_batch_size = batch_size
    if learning_rate:
        config.learning_rate = learning_rate
    if use_wandb:
        config.report_to = "wandb"
    
    logger.info(f"Training configuration: {config}")
    
    # Set seed
    set_seed(config.seed)
    
    # Setup wandb
    setup_wandb(config)
    
    # Create output directory
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(Path(config.output_dir) / "training_config.yaml", 'w') as f:
        yaml.dump(config.__dict__, f, default_flow_style=False)
    
    try:
        # Create datasets
        train_dataset, eval_dataset = create_datasets(config)
        
        # Initialize model
        logger.info("Initializing model...")
        model_config = LoraABSAConfig(
            model_name=config.model_name,
            lora_r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            lora_target_modules=config.lora_target_modules,
            use_4bit=config.use_4bit,
            use_flash_attention=config.use_flash_attention,
            max_length=config.max_length
        )
        
        model_wrapper = LoraABSAModel(model_config)
        model_wrapper.load_model()
        
        # Print model info
        model_info = model_wrapper.get_model_info()
        
        table = Table(title="Model Information")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        
        for key, value in model_info.items():
            if isinstance(value, dict):
                value = json.dumps(value, indent=2)
            table.add_row(str(key), str(value))
        
        console.print(table)
        
        # Create data collator
        data_collator = ABSADataCollator(
            tokenizer=model_wrapper.tokenizer,
            max_length=config.max_length
        )
        
        # Setup training arguments
        training_args = TrainingArguments(
            output_dir=config.output_dir,
            num_train_epochs=config.num_train_epochs,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            warmup_ratio=config.warmup_ratio,
            max_grad_norm=config.max_grad_norm,
            evaluation_strategy=config.evaluation_strategy,
            eval_steps=config.eval_steps,
            save_strategy=config.save_strategy,
            save_steps=config.save_steps,
            save_total_limit=config.save_total_limit,
            load_best_model_at_end=config.load_best_model_at_end,
            metric_for_best_model=config.metric_for_best_model,
            logging_steps=config.logging_steps,
            report_to=config.report_to,
            run_name=config.run_name,
            fp16=config.fp16,
            dataloader_num_workers=config.dataloader_num_workers,
            remove_unused_columns=config.remove_unused_columns,
            greater_is_better=False,  # For eval_loss
            seed=config.seed,
        )
        
        # Create trainer
        trainer = ABSATrainer(
            model_wrapper=model_wrapper,
            model=model_wrapper.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            tokenizer=model_wrapper.tokenizer,
        )
        
        # Train model
        logger.info("Starting training...")
        
        # Print training info
        console.print(f"[bold green]Training started![/bold green]")
        console.print(f"• Model: {config.model_name}")
        console.print(f"• Output directory: {config.output_dir}")
        console.print(f"• Epochs: {config.num_train_epochs}")
        console.print(f"• Batch size: {config.per_device_train_batch_size}")
        console.print(f"• Learning rate: {config.learning_rate}")
        console.print(f"• Train samples: {len(train_dataset)}")
        console.print(f"• Eval samples: {len(eval_dataset)}")
        
        # Start training
        trainer.train()
        
        # Save final model
        logger.info("Saving final model...")
        trainer.save_model()
        model_wrapper.tokenizer.save_pretrained(config.output_dir)
        
        # Save training metrics
        metrics_path = Path(config.output_dir) / "training_metrics.json"
        if hasattr(trainer.state, "log_history"):
            with open(metrics_path, 'w') as f:
                json.dump(trainer.state.log_history, f, indent=2)
        
        # Evaluate final model
        logger.info("Final evaluation...")
        eval_results = trainer.evaluate()
        
        # Save evaluation results
        eval_path = Path(config.output_dir) / "eval_results.json"
        with open(eval_path, 'w') as f:
            json.dump(eval_results, f, indent=2)
        
        console.print(f"[bold green]Training completed![/bold green]")
        console.print(f"• Final eval loss: {eval_results.get('eval_loss', 'N/A'):.4f}")
        console.print(f"• Model saved to: {config.output_dir}")
        
        logger.info(f"Training completed successfully. Model saved to {config.output_dir}")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        if config.report_to == "wandb":
            wandb.finish(exit_code=1)
        raise
    
    finally:
        if config.report_to == "wandb":
            wandb.finish()


if __name__ == "__main__":
    typer.run(main)
