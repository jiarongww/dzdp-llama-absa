#!/bin/bash

# Evaluation script for ABSA model

set -e

echo "🔍 Starting ABSA model evaluation..."

# Default configuration
MODEL_PATH="outputs/models/lora_absa"
CONFIG_FILE="configs/train_lora.yaml"
SPLIT="test"
OUTPUT_DIR="outputs/reports"
BATCH_SIZE=8
DEBUG=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model-path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --config)
            CONFIG_FILE="$2"
            shift 2
            ;;
        --split)
            SPLIT="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --debug)
            DEBUG=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model-path PATH  Path to trained model (default: outputs/models/lora_absa)"
            echo "  --config FILE      Configuration file (default: configs/train_lora.yaml)"
            echo "  --split SPLIT      Dataset split to evaluate (default: test)"
            echo "  --output-dir DIR   Output directory (default: outputs/reports)"
            echo "  --batch-size N     Batch size (default: 8)"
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
echo "  • Model path: $MODEL_PATH"
echo "  • Config file: $CONFIG_FILE"
echo "  • Split: $SPLIT"
echo "  • Output directory: $OUTPUT_DIR"
echo "  • Batch size: $BATCH_SIZE"
echo "  • Debug mode: $DEBUG"
echo ""

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "❌ Model not found: $MODEL_PATH"
    echo "Please train the model first using: bash scripts/train_absa.sh"
    exit 1
fi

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

# Prepare evaluation command
EVAL_CMD="python -m src.training.eval_absa"
EVAL_CMD="$EVAL_CMD --model-path $MODEL_PATH"
EVAL_CMD="$EVAL_CMD --config $CONFIG_FILE"
EVAL_CMD="$EVAL_CMD --split $SPLIT"
EVAL_CMD="$EVAL_CMD --output-dir $OUTPUT_DIR"
EVAL_CMD="$EVAL_CMD --batch-size $BATCH_SIZE"

if [ "$DEBUG" = true ]; then
    EVAL_CMD="$EVAL_CMD --debug"
fi

echo "🏃 Running evaluation command:"
echo "$EVAL_CMD"
echo ""

# Run evaluation
eval $EVAL_CMD

# Check if evaluation was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Evaluation completed successfully!"
    echo ""
    echo "📊 Results saved to: $OUTPUT_DIR"
    echo ""
    
    # Show result files
    echo "📁 Result files:"
    ls -la "$OUTPUT_DIR"/absa_*
    
    echo ""
    echo "📋 Next steps:"
    echo "  • Train usefulness scorer: bash scripts/train_usefulness.sh"
    echo "  • Generate summaries: bash scripts/gen_summary.sh"
    echo "  • Or use: make train-usefulness gen-summary"
    
    # Show summary if available
    SUMMARY_FILE="$OUTPUT_DIR/absa_summary_$SPLIT.json"
    if [ -f "$SUMMARY_FILE" ]; then
        echo ""
        echo "📈 Quick results:"
        python -c "
import json
try:
    with open('$SUMMARY_FILE', 'r') as f:
        summary = json.load(f)
    
    print(f\"  • Attribute F1: {summary.get('attribute_f1', 0):.4f} (target: 0.867)\")
    print(f\"  • Sentiment Accuracy: {summary.get('sentiment_accuracy', 0):.4f} (target: 0.893)\")
    print(f\"  • Passes targets: {summary.get('passes_targets', False)}\")
except Exception as e:
    print(f\"  Could not read summary: {e}\")
"
    fi
else
    echo ""
    echo "❌ Evaluation failed!"
    exit 1
fi
