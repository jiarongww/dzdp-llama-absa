#!/bin/bash

# Training script for usefulness scorer

set -e

echo "🤖 Starting usefulness scorer training..."

# Default configuration
DATA_FILE="data/sample/reviews.jsonl"
OUTPUT_MODEL="outputs/models/usefulness.pkl"
MODEL_TYPE="lightgbm"
DEBUG=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --data)
            DATA_FILE="$2"
            shift 2
            ;;
        --output)
            OUTPUT_MODEL="$2"
            shift 2
            ;;
        --model-type)
            MODEL_TYPE="$2"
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
            echo "  --data FILE       Training data file (default: data/sample/reviews.jsonl)"
            echo "  --output FILE     Output model file (default: outputs/models/usefulness.pkl)"
            echo "  --model-type TYPE Model type: lightgbm, random_forest, linear (default: lightgbm)"
            echo "  --debug          Enable debug mode"
            echo "  -h, --help       Show this help message"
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
echo "  • Data file: $DATA_FILE"
echo "  • Output model: $OUTPUT_MODEL"
echo "  • Model type: $MODEL_TYPE"
echo "  • Debug mode: $DEBUG"
echo ""

# Check if data file exists
if [ ! -f "$DATA_FILE" ]; then
    echo "❌ Data file not found: $DATA_FILE"
    echo "Please prepare data first using: bash scripts/prepare_data.sh"
    exit 1
fi

# Create output directory
mkdir -p "$(dirname "$OUTPUT_MODEL")"

# Prepare training command
TRAIN_CMD="python -m src.summarization.usefulness_scorer"
TRAIN_CMD="$TRAIN_CMD --train $DATA_FILE"
TRAIN_CMD="$TRAIN_CMD --out $OUTPUT_MODEL"
TRAIN_CMD="$TRAIN_CMD --model-type $MODEL_TYPE"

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
    echo "🎉 Usefulness scorer training completed!"
    echo ""
    echo "💾 Model saved to: $OUTPUT_MODEL"
    
    # Show model files
    OUTPUT_DIR="$(dirname "$OUTPUT_MODEL")"
    echo ""
    echo "📁 Model files:"
    ls -la "$OUTPUT_DIR"/usefulness.*
    
    echo ""
    echo "📋 Next steps:"
    echo "  • Generate summaries: bash scripts/gen_summary.sh"
    echo "  • Or use: make gen-summary"
    
    # Test the model quickly
    echo ""
    echo "🧪 Quick model test:"
    python -c "
try:
    from src.summarization.usefulness_scorer import UsefulnessScorer
    import json
    
    # Load a sample review
    with open('$DATA_FILE', 'r', encoding='utf-8') as f:
        sample_review = json.loads(f.readline())
    
    # Load and test model
    scorer = UsefulnessScorer()
    scorer.load('$OUTPUT_MODEL')
    
    scores = scorer.predict([sample_review])
    print(f'  • Sample usefulness score: {scores[0]:.4f}')
    
    print('  • Model loaded and working correctly!')
    
except Exception as e:
    print(f'  • Model test failed: {e}')
"
else
    echo ""
    echo "❌ Training failed!"
    exit 1
fi
