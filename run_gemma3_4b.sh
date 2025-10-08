#!/bin/bash

# Optimized training script for Gemma 3 4B Instruct on RTX 5080

echo "🚀 Starting Gemma 3 4B Instruct Fine-tuning on RTX 5080"
echo "=================================================="

# Environment setup for optimal performance
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export NCCL_DEBUG=WARN
export CUDA_LAUNCH_BLOCKING=0

# Model and data configuration
MODEL_NAME="google/gemma-3-4b-it"
DATASET_FILE="combined_dataset.jsonl"
OUTPUT_DIR="./gemma3-4b-kyrgyz-finetuned"
MAX_LENGTH=512
BATCH_SIZE=12
EPOCHS=3
LEARNING_RATE=5e-5

# Create output directory
mkdir -p $OUTPUT_DIR

echo "📊 Training Configuration:"
echo "   Model: $MODEL_NAME"
echo "   Dataset: $DATASET_FILE"
echo "   Examples: $(wc -l < $DATASET_FILE 2>/dev/null || echo 'File check failed')"
echo "   Output Directory: $OUTPUT_DIR"
echo "   Batch Size: $BATCH_SIZE"
echo "   Max Sequence Length: $MAX_LENGTH"
echo "   Training Epochs: $EPOCHS"
echo "   Learning Rate: $LEARNING_RATE"
echo "   GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader,nounits -i 0 2>/dev/null || echo 'GPU info unavailable')"

# Verify prerequisites
echo ""
echo "🔍 Pre-flight Checks:"

# Check if dataset exists
if [ ! -f "$DATASET_FILE" ]; then
    echo "   ❌ Dataset file $DATASET_FILE not found!"
    echo "   Please ensure your dataset file is in the current directory."
    exit 1
else
    echo "   ✅ Dataset file found"
fi

# Check CUDA availability
if ! python -c "import torch; print('CUDA available:', torch.cuda.is_available())" 2>/dev/null | grep -q "True"; then
    echo "   ❌ CUDA not available!"
    exit 1
else
    echo "   ✅ CUDA available"
fi

# Check GPU memory
GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 2>/dev/null || echo "0")
if [ "$GPU_MEMORY" -lt "10000" ]; then
    echo "   ⚠️  GPU memory might be insufficient (detected: ${GPU_MEMORY}MB)"
    echo "   Gemma 3 4B requires ~12GB+ VRAM"
else
    echo "   ✅ GPU memory sufficient (${GPU_MEMORY}MB)"
fi

# Check available disk space
AVAILABLE_SPACE=$(df . | tail -1 | awk '{print $4}')
if [ "$AVAILABLE_SPACE" -lt "10000000" ]; then  # 10GB in KB
    echo "   ⚠️  Low disk space detected"
    echo "   Model checkpoints require ~8-15GB free space"
else
    echo "   ✅ Sufficient disk space"
fi

echo ""
echo "🏃‍♂️ Launching DeepSpeed Training..."
echo "=================================================="

# Log system info
echo "System Information:" > $OUTPUT_DIR/system_info.txt
nvidia-smi >> $OUTPUT_DIR/system_info.txt 2>/dev/null || echo "nvidia-smi not available" >> $OUTPUT_DIR/system_info.txt
echo "Date: $(date)" >> $OUTPUT_DIR/system_info.txt
echo "PWD: $(pwd)" >> $OUTPUT_DIR/system_info.txt

# Start training with error handling
if deepspeed --num_gpus=1 \
    gemma3_deepspeed_finetune.py \
    --model_name "$MODEL_NAME" \
    --dataset_file "$DATASET_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --max_length $MAX_LENGTH \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --learning_rate $LEARNING_RATE 2>&1 | tee $OUTPUT_DIR/training.log; then
    
    echo ""
    echo "✅ Training completed successfully!"
    echo "📁 Model saved to: $OUTPUT_DIR"
    echo "📋 Training log: $OUTPUT_DIR/training.log"
    
    # Display final model info
    if [ -f "$OUTPUT_DIR/training_info.json" ]; then
        echo ""
        echo "📊 Training Summary:"
        cat $OUTPUT_DIR/training_info.json
    fi
    
    echo ""
    echo "🧪 Quick Test:"
    echo "To test your model, run:"
    echo "python gemma3_inference.py --adapter_path $OUTPUT_DIR --prompt 'Салам! Сиз кандай жардам бере аласыз?'"
    
else
    echo ""
    echo "❌ Training failed!"
    echo "Check the log file for details: $OUTPUT_DIR/training.log"
    echo ""
    echo "💡 Common solutions:"
    echo "   - Reduce batch size: --batch_size 8"
    echo "   - Reduce sequence length: --max_length 384"
    echo "   - Check GPU memory with: nvidia-smi"
    exit 1
fi

echo ""
echo "🎉 All done! Your Gemma 3 4B model is ready for Kyrgyz language tasks!"