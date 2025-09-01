#!/bin/bash

# Summary generation script

set -e

echo "📝 Starting summary generation..."

# Default configuration
CONFIG_FILE="configs/gen_summ.yaml"
SPLIT="test"
OUTPUT_DIR="outputs/reports"
DEBUG=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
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
        --debug)
            DEBUG=true
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --config FILE     Configuration file (default: configs/gen_summ.yaml)"
            echo "  --split SPLIT     Dataset split to process (default: test)"
            echo "  --output-dir DIR  Output directory (default: outputs/reports)"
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
echo "  • Config file: $CONFIG_FILE"
echo "  • Split: $SPLIT"
echo "  • Output directory: $OUTPUT_DIR"
echo "  • Debug mode: $DEBUG"
echo ""

# Check if configuration file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ Configuration file not found: $CONFIG_FILE"
    exit 1
fi

# Check dependencies
echo "🔍 Checking dependencies..."

# Check if ABSA model exists
ABSA_MODEL="outputs/models/lora_absa"
if [ ! -d "$ABSA_MODEL" ]; then
    echo "⚠️  ABSA model not found. Training may be required."
    echo "    Run: bash scripts/train_absa.sh"
fi

# Check if usefulness model exists
USEFULNESS_MODEL="outputs/models/usefulness.pkl"
if [ ! -f "$USEFULNESS_MODEL" ]; then
    echo "⚠️  Usefulness model not found. Training usefulness scorer..."
    bash scripts/train_usefulness.sh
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

# Prepare generation command
GEN_CMD="python -m src.summarization.summarize_pipeline"
GEN_CMD="$GEN_CMD --config $CONFIG_FILE"
GEN_CMD="$GEN_CMD --split $SPLIT"
GEN_CMD="$GEN_CMD --output-dir $OUTPUT_DIR"

if [ "$DEBUG" = true ]; then
    GEN_CMD="$GEN_CMD --debug"
fi

echo "🏃 Running generation command:"
echo "$GEN_CMD"
echo ""

# Run generation
eval $GEN_CMD

# Check if generation was successful
if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Summary generation completed!"
    echo ""
    echo "📊 Results saved to: $OUTPUT_DIR"
    
    # Show generated files
    echo ""
    echo "📁 Generated files:"
    ls -la "$OUTPUT_DIR"/*summary* 2>/dev/null || echo "  No summary files found"
    
    # Show some statistics
    REPORT_FILE="$OUTPUT_DIR/summarization_report_$SPLIT.json"
    if [ -f "$REPORT_FILE" ]; then
        echo ""
        echo "📈 Summary statistics:"
        python -c "
import json
try:
    with open('$REPORT_FILE', 'r', encoding='utf-8') as f:
        report = json.load(f)
    
    print(f\"  • Restaurants processed: {report.get('num_restaurants', 0)}\")
    print(f\"  • Total reviews: {report.get('total_reviews', 0)}\")
    
    if 'results' in report:
        results = report['results']
        avg_length = sum(r['summary']['summary_length'] for r in results.values()) / len(results) if results else 0
        print(f\"  • Average summary length: {avg_length:.1f} characters\")
        
        # Show one example
        if results:
            first_restaurant = list(results.keys())[0]
            first_summary = results[first_restaurant]['summary']['combined_summary']
            print(f\"\\n  📄 Example summary ({first_restaurant}):\")
            print(f\"     {first_summary[:200]}{'...' if len(first_summary) > 200 else ''}\")
    
except Exception as e:
    print(f\"  Could not read report: {e}\")
"
    fi
    
    echo ""
    echo "📋 Next steps:"
    echo "  • Review summaries in: $OUTPUT_DIR/individual_summaries/"
    echo "  • Check full report: $OUTPUT_DIR/summarization_report_$SPLIT.json"
    echo "  • Evaluate quality manually or with metrics"
    
else
    echo ""
    echo "❌ Summary generation failed!"
    exit 1
fi
