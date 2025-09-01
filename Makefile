.PHONY: install install-dev clean prepare-data train-absa eval-absa train-usefulness gen-summary test lint format help

# Default target
help:
	@echo "Available commands:"
	@echo "  install          Install dependencies"
	@echo "  install-dev      Install with development dependencies"
	@echo "  clean            Clean generated files"
	@echo "  prepare-data     Prepare sample data"
	@echo "  train-absa       Train LoRA ABSA model"
	@echo "  eval-absa        Evaluate ABSA model"
	@echo "  train-usefulness Train usefulness scorer"
	@echo "  gen-summary      Generate summaries"
	@echo "  test             Run tests"
	@echo "  lint             Run linting"
	@echo "  format           Format code"

# Installation
install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

# Cleanup
clean:
	rm -rf outputs/models/*
	rm -rf outputs/reports/*
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# Data preparation
prepare-data:
	bash scripts/prepare_data.sh

# Training and evaluation
train-absa:
	python -m src.training.train_absa_lora --config configs/train_lora.yaml

eval-absa:
	python -m src.training.eval_absa --config configs/train_lora.yaml --split test

train-usefulness:
	python -m src.summarization.usefulness_scorer --train data/sample/reviews.jsonl --out outputs/models/usefulness.pkl

gen-summary:
	python -m src.summarization.summarize_pipeline --config configs/gen_summ.yaml --split test

# Development
test:
	pytest tests/ -v

lint:
	flake8 src/ scripts/
	mypy src/

format:
	black src/ scripts/
	isort src/ scripts/

# Full pipeline
pipeline: prepare-data train-absa eval-absa train-usefulness gen-summary

# Quick setup
setup: install prepare-data
	@echo "Setup complete! Run 'make train-absa' to start training."
