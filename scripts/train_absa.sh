#!/bin/bash

# Training script for ABSA LoRA model

set -e

echo "🚀 Starting ABSA LoRA training..."

# Default configuration
CONFIG_FILE="configs/train_lora.yaml"
OUTPUT_DIR="outputs/models/lora_absa"
USE_WANDB=false
DEBUG=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --wandb)
            USE_WANDB=true
            shift
            ;;
        --debug)
            DEBUG=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --config FILE      Configuration file (default: configs/train_lora.yaml)"
            echo "  --output-dir DIR   Output directory (default: outputs/models/lora_absa)"
            echo "  --wandb           Enable wandb logging"
            echo "  --debug           Enable debug mode"
            echo "  -h, --help        Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

echo "📋 Configuration:"
echo "  • Config file: $CONFIG_FILE"
echo "  • Output directory: $OUTPUT_DIR"
echo "  • Wandb logging: $USE_WANDB"
echo "  • Debug mode: $DEBUG"
echo ""

# Check if configuration file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Configuration file not found: $CONFIG_FILE"
    exit 1
fi

# Check if data exists
if [ ! -f "data/sample/reviews.jsonl" ]; then
    echo "⚠️  Sample data not found. Running data preparation..."
    bash scripts/prepare_data.sh
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Set environment variables
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# Prepare training command
TRAIN_CMD="python -m src.training.train_absa_lora"
TRAIN_CMD="$TRAIN_CMD --config $CONFIG_FILE"
TRAIN_CMD="$TRAIN_CMD --output-dir $OUTPUT_DIR"

if [ "$USE_WANDB" = true ]; then
    TRAIN_CMD="$TRAIN_CMD --use-wandb"
fi

if [ "$DEBUG" = true ]; then
    TRAIN_CMD="$TRAIN_CMD --debug"
fi

echo "🏃 Running training command:"
echo "$TRAIN_CMD"
echo ""

# Run training
eval $TRAIN_CMD

# Check if training was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Training completed successfully!"
    echo ""
    echo "📊 Model saved to: $OUTPUT_DIR"
    echo ""
    echo "📋 Next steps:"
    echo "  • Evaluate model: bash scripts/eval_absa.sh --model-path $OUTPUT_DIR"
    echo "  • Or use: make eval-absa"
    
    # Show model files
    if [ -d "$OUTPUT_DIR" ]; then
        echo ""
        echo "📁 Model files:"
        ls -la "$OUTPUT_DIR"
    fi
else
    echo ""
    echo "❌ Training failed!"
    exit 1
fi
