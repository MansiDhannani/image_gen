# Palm LoRA Training Pipeline

Complete pipeline to train LoRA on 6,000 palm images and generate 54,000 more.

## Quick Start

### 1. Installation

```bash
# Make setup script executable
chmod +x setup.sh

# Run setup
./setup.sh

# Activate environment
source lora_env/bin/activate
```

### 2. Prepare Your Dataset

Place your 6,000 palm images in a folder, then run:

```bash
python prepare_dataset.py \
    --source "./your_6000_palms" \
    --output "./palm_dataset" \
    --resolution 512
```

### 3. Train LoRA

```bash
python train_lora.py \
    --data_dir "./palm_dataset/10_palm" \
    --output_dir "./output" \
    --num_epochs 15 \
    --batch_size 4
```

Training time: ~4-8 hours on RTX 3090

### 4. Generate New Images

```bash
python generate_images.py \
    --lora_path "./output/checkpoint-final" \
    --num_images 54000 \
    --diverse \
    --output_dir "./generated_palms"
```

## Or Run Everything At Once

```bash
chmod +x run_training.sh
./run_training.sh
```

## File Structure