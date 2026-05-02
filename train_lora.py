"""
Main LoRA training script for palm dataset
"""

import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from diffusers import (
    StableDiffusionPipeline, 
    AutoencoderKL, 
    UNet2DConditionModel,
    DDPMScheduler
)
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
import numpy as np
from tqdm import tqdm
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model_state_dict
import argparse
import json
from datetime import datetime
import wandb

class TrainingConfig:
    """Training configuration"""
    def __init__(self):
        # Model
        self.pretrained_model = "runwayml/stable-diffusion-v1-5"
        
        # Paths
        self.data_dir = "./palm_dataset/10_palm"
        self.output_dir = "./output"
        self.logging_dir = "./logs"
        
        # Training
        self.resolution = 512
        self.batch_size = 4
        self.num_epochs = 15
        self.learning_rate = 1e-4
        self.lr_scheduler = "cosine"
        self.lr_warmup_steps = 500
        self.gradient_accumulation_steps = 1
        self.max_grad_norm = 1.0
        
        # LoRA
        self.lora_rank = 16
        self.lora_alpha = 16
        self.lora_dropout = 0.0
        self.lora_target_modules = ["to_k", "to_q", "to_v", "to_out.0"]
        
        # Saving
        self.save_every_n_epochs = 2
        self.save_model_as = "safetensors"  # or "pt"
        
        # Other
        self.mixed_precision = "fp16"  # or "bf16" or "no"
        self.seed = 42
        self.num_workers = 4
        self.use_wandb = False
        
    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

class PalmDataset(Dataset):
    """Palm image dataset"""
    def __init__(self, data_dir, tokenizer, resolution=512):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.resolution = resolution
        
        # Get all image files
        self.image_paths = [
            os.path.join(data_dir, f) for f in os.listdir(data_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        
        print(f"📊 Dataset loaded: {len(self.image_paths)} images")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        txt_path = img_path.rsplit('.', 1)[0] + '.txt'
        
        # Load and process image
        image = Image.open(img_path).convert('RGB')
        image = image.resize((self.resolution, self.resolution), Image.LANCZOS)
        image = np.array(image).astype(np.float32) / 127.5 - 1.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        
        # Load caption
        if os.path.exists(txt_path):
            with open(txt_path, 'r', encoding='utf-8') as f:
                caption = f.read().strip()
        else:
            caption = "palm"
        
        # Tokenize caption
        input_ids = self.tokenizer(
            caption,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids[0]
        
        return {
            "pixel_values": image,
            "input_ids": input_ids
        }

class LoRATrainer:
    """LoRA Trainer"""
    def __init__(self, config):
        self.config = config
        self.accelerator = None
        self.models = {}
        
    def setup(self):
        """Setup training environment"""
        print("🔧 Setting up training environment...")
        
        # Set seed
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        
        # Initialize accelerator
        self.accelerator = Accelerator(
            mixed_precision=self.config.mixed_precision,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            log_with="wandb" if self.config.use_wandb else None
        )
        
        # Create output directories
        os.makedirs(self.config.output_dir, exist_ok=True)
        os.makedirs(self.config.logging_dir, exist_ok=True)
        
        # Initialize wandb
        if self.config.use_wandb and self.accelerator.is_main_process:
            wandb.init(
                project="palm-lora-training",
                config=self.config.to_dict()
            )
    
    def load_models(self):
        """Load pre-trained models"""
        print("📦 Loading models...")
        
        # Load tokenizer and text encoder
        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.config.pretrained_model, 
            subfolder="tokenizer"
        )
        text_encoder = CLIPTextModel.from_pretrained(
            self.config.pretrained_model, 
            subfolder="text_encoder"
        )
        
        # Load VAE
        vae = AutoencoderKL.from_pretrained(
            self.config.pretrained_model, 
            subfolder="vae"
        )
        
        # Load UNet
        unet = UNet2DConditionModel.from_pretrained(
            self.config.pretrained_model, 
            subfolder="unet"
        )
        
        # Freeze VAE and text encoder
        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)
        
        # Add LoRA to UNet
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            init_lora_weights="gaussian",
            target_modules=self.config.lora_target_modules,
            lora_dropout=self.config.lora_dropout,
        )
        
        # Inject LoRA
        from peft import inject_adapter_in_model
        unet = inject_adapter_in_model(lora_config, unet)
        
        # Count parameters
        trainable_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in unet.parameters())
        
        print(f"✅ Trainable parameters: {trainable_params:,} ({trainable_params/all_params*100:.2f}%)")
        
        self.models = {
            'vae': vae,
            'text_encoder': text_encoder,
            'unet': unet
        }
        
        return self.tokenizer
    
    def create_dataloader(self, tokenizer):
        """Create training dataloader"""
        print("📂 Creating dataloader...")
        
        dataset = PalmDataset(
            self.config.data_dir,
            tokenizer,
            self.config.resolution
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True
        )
        
        return dataloader
    
    def train(self):
        """Main training loop"""
        print("\n🎯 Starting training...\n")
        
        # Setup
        self.setup()
        tokenizer = self.load_models()
        dataloader = self.create_dataloader(tokenizer)
        
        # Get models
        vae = self.models['vae']
        text_encoder = self.models['text_encoder']
        unet = self.models['unet']
        
        # Optimizer
        optimizer = torch.optim.AdamW(
            [p for p in unet.parameters() if p.requires_grad],
            lr=self.config.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=1e-2,
            eps=1e-8
        )
        
        # Learning rate scheduler
        from diffusers.optimization import get_scheduler
        lr_scheduler = get_scheduler(
            self.config.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=self.config.lr_warmup_steps,
            num_training_steps=len(dataloader) * self.config.num_epochs
        )
        
        # Noise scheduler
        noise_scheduler = DDPMScheduler.from_pretrained(
            self.config.pretrained_model, 
            subfolder="scheduler"
        )
        
        # Prepare with accelerator
        unet, optimizer, dataloader, lr_scheduler = self.accelerator.prepare(
            unet, optimizer, dataloader, lr_scheduler
        )
        
        # Move to device
        vae.to(self.accelerator.device)
        text_encoder.to(self.accelerator.device)
        
        # Training loop
        global_step = 0
        
        for epoch in range(self.config.num_epochs):
            unet.train()
            epoch_loss = 0
            
            progress_bar = tqdm(
                dataloader, 
                desc=f"Epoch {epoch+1}/{self.config.num_epochs}",
                disable=not self.accelerator.is_local_main_process
            )
            
            for step, batch in enumerate(progress_bar):
                with self.accelerator.accumulate(unet):
                    # Encode images to latent space
                    with torch.no_grad():
                        latents = vae.encode(batch["pixel_values"].to(self.accelerator.device)).latent_dist.sample()
                        latents = latents * vae.config.scaling_factor
                    
                    # Sample noise
                    noise = torch.randn_like(latents)
                    bsz = latents.shape[0]
                    
                    # Sample timesteps
                    timesteps = torch.randint(
                        0, noise_scheduler.config.num_train_timesteps, (bsz,),
                        device=latents.device
                    ).long()
                    
                    # Add noise to latents
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                    
                    # Get text embeddings
                    with torch.no_grad():
                        encoder_hidden_states = text_encoder(
                            batch["input_ids"].to(self.accelerator.device)
                        )[0]
                    
                    # Predict noise
                    model_pred = unet(
                        noisy_latents, 
                        timesteps, 
                        encoder_hidden_states
                    ).sample
                    
                    # Calculate loss
                    if noise_scheduler.config.prediction_type == "epsilon":
                        target = noise
                    elif noise_scheduler.config.prediction_type == "v_prediction":
                        target = noise_scheduler.get_velocity(latents, noise, timesteps)
                    else:
                        raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")
                    
                    loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                    
                    # Backprop
                    self.accelerator.backward(loss)
                    
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(
                            [p for p in unet.parameters() if p.requires_grad],
                            self.config.max_grad_norm
                        )
                    
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                
                # Update progress
                epoch_loss += loss.detach().item()
                global_step += 1
                
                # Update progress bar
                progress_bar.set_postfix({
                    'loss': f'{loss.detach().item():.4f}',
                    'lr': f'{lr_scheduler.get_last_lr()[0]:.2e}'
                })
                
                # Log to wandb
                if self.config.use_wandb and self.accelerator.is_main_process:
                    wandb.log({
                        "loss": loss.detach().item(),
                        "learning_rate": lr_scheduler.get_last_lr()[0],
                        "epoch": epoch,
                        "step": global_step
                    })
            
            # Epoch complete
            avg_loss = epoch_loss / len(dataloader)
            print(f"\n📊 Epoch {epoch+1} - Average Loss: {avg_loss:.4f}\n")
            
            # Save checkpoint
            if (epoch + 1) % self.config.save_every_n_epochs == 0:
                self.save_checkpoint(unet, epoch + 1)
        
        # Save final model
        print("\n💾 Saving final model...")
        self.save_checkpoint(unet, "final")
        
        print("\n✅ Training complete!")
        
        if self.config.use_wandb:
            wandb.finish()
    
    def save_checkpoint(self, unet, epoch):
        """Save model checkpoint"""
        save_dir = os.path.join(self.config.output_dir, f"checkpoint-{epoch}")
        os.makedirs(save_dir, exist_ok=True)
        
        # Get LoRA state dict
        unet = self.accelerator.unwrap_model(unet)
        lora_state_dict = get_peft_model_state_dict(unet)
        
        # Save
        if self.config.save_model_as == "safetensors":
            from safetensors.torch import save_file
            save_file(lora_state_dict, os.path.join(save_dir, "pytorch_lora_weights.safetensors"))
        else:
            torch.save(lora_state_dict, os.path.join(save_dir, "pytorch_lora_weights.bin"))
        
        # Save config
        with open(os.path.join(save_dir, "training_config.json"), 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2)
        
        print(f"💾 Saved checkpoint to {save_dir}")

def main():
    parser = argparse.ArgumentParser(description="Train LoRA on palm dataset")
    parser.add_argument("--data_dir", type=str, default="./palm_dataset/10_palm")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--pretrained_model", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_epochs", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--mixed_precision", type=str, default="fp16", choices=["no", "fp16", "bf16"])
    parser.add_argument("--use_wandb", action="store_true")
    
    args = parser.parse_args()
    
    # Create config
    config = TrainingConfig()
    config.data_dir = args.data_dir
    config.output_dir = args.output_dir
    config.pretrained_model = args.pretrained_model
    config.resolution = args.resolution
    config.batch_size = args.batch_size
    config.num_epochs = args.num_epochs
    config.learning_rate = args.learning_rate
    config.lora_rank = args.lora_rank
    config.mixed_precision = args.mixed_precision
    config.use_wandb = args.use_wandb
    
    # Train
    trainer = LoRATrainer(config)
    trainer.train()

if __name__ == "__main__":
    main()