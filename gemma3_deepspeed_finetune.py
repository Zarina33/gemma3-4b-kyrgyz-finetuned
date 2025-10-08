#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fine-tuning script for Gemma 3 4B Instruct model with DeepSpeed optimization
"""

import json
import torch
import os
import deepspeed
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
import logging
from typing import List, Dict, Any
import argparse

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConversationDataset(Dataset):
    """Dataset class for handling conversation data from JSONL format for Gemma 3"""
    
    def __init__(self, jsonl_file: str, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.conversations = []
        
        # Load data from JSONL file
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                if 'conversations' in data:
                    self.conversations.append(data['conversations'])
        
        logger.info(f"Loaded {len(self.conversations)} conversations")
    
    def __len__(self):
        return len(self.conversations)
    
    def __getitem__(self, idx):
        conversation = self.conversations[idx]
        
        # Format conversation for Gemma 3 instruct format
        formatted_text = self.format_conversation_gemma3(conversation)
        
        # Tokenize
        encoding = self.tokenizer(
            formatted_text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': encoding['input_ids'].flatten()
        }
    
    def format_conversation_gemma3(self, conversation: List[Dict[str, str]]) -> str:
        """Format conversation for Gemma 3 instruct format"""
        formatted = ""
        
        for i, turn in enumerate(conversation):
            role = turn['from']
            content = turn['value']
            
            if role == 'human':
                # Use Gemma 3 user format
                formatted += f"<start_of_turn>user\n{content}<end_of_turn>\n"
            elif role == 'gpt':
                # Use Gemma 3 model format  
                formatted += f"<start_of_turn>model\n{content}<end_of_turn>\n"
        
        return formatted.strip()

def setup_model_and_tokenizer(model_name: str = "google/gemma-3-4b-it"):
    """Setup Gemma 3 4B model and tokenizer for DeepSpeed training"""
    
    # Load tokenizer
    logger.info(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        use_fast=True
    )
    
    # Gemma 3 should have proper special tokens, but let's ensure pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Load model in fp16 for DeepSpeed
    logger.info(f"Loading model {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16,  # Use dtype instead of torch_dtype
        trust_remote_code=True,
        # Remove use_cache and attn_implementation for Gemma 3 compatibility
    )
    
    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()
    
    return model, tokenizer

def setup_lora_config():
    """Setup LoRA configuration optimized for Gemma 3 4B"""
    lora_config = LoraConfig(
        r=32,  # Higher rank for 4B model
        lora_alpha=64,  # 2x rank for better performance
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
        lora_dropout=0.05,  # Lower dropout for instruct model
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False
    )
    return lora_config

def create_deepspeed_config_gemma3(output_dir: str, batch_size: int = 12):
    """Create optimized DeepSpeed configuration for Gemma 3 4B on RTX 5080"""
    config = {
        "train_batch_size": "auto",
        "train_micro_batch_size_per_gpu": "auto", 
        "gradient_accumulation_steps": "auto",
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": "auto",
                "betas": "auto",
                "eps": 1e-8,
                "weight_decay": "auto"
            }
        },
        "scheduler": {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": "auto",
                "warmup_num_steps": "auto"
            }
        },
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": 2,
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": True
            },
            "allgather_partitions": True,
            "allgather_bucket_size": 2e8,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 2e8,
            "contiguous_gradients": True
        },
        "activation_checkpointing": {
            "partition_activations": True,
            "cpu_checkpointing": False,
            "contiguous_memory_optimization": False,
            "number_checkpoints": 4
        },
        "gradient_clipping": "auto",
        "wall_clock_breakdown": False,
        "steps_per_print": 10
    }
    
    # Save config to file
    config_path = os.path.join(output_dir, "deepspeed_config_gemma3.json")
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    logger.info(f"DeepSpeed config saved to {config_path}")
    return config_path

class DeepSpeedTrainer(Trainer):
    """Custom trainer for DeepSpeed integration with Gemma 3"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
    
    def create_optimizer_and_scheduler(self, num_training_steps: int):
        """DeepSpeed handles optimizer and scheduler creation"""
        return None, None
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Custom loss computation for better stability"""
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get('logits')
        
        # Shift so that tokens < n predict n
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        # Flatten the tokens
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        shift_logits = shift_logits.view(-1, shift_logits.size(-1))
        shift_labels = shift_labels.view(-1)
        
        loss = loss_fct(shift_logits, shift_labels)
        
        return (loss, outputs) if return_outputs else loss

def main():
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 3 4B with DeepSpeed")
    parser.add_argument("--model_name", default="google/gemma-3-4b-it", help="Base model name")
    parser.add_argument("--dataset_file", default="combined_dataset.jsonl", help="Dataset file")
    parser.add_argument("--output_dir", default="./gemma3-4b-kyrgyz-finetuned", help="Output directory")
    parser.add_argument("--max_length", type=int, default=2048, help="Maximum sequence length")
    parser.add_argument("--batch_size", type=int, default=4, help="Total batch size")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="Learning rate")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for distributed training")
    
    args = parser.parse_args()
    
    # Initialize DeepSpeed
    deepspeed.init_distributed()
    
    # Check if dataset file exists
    if not os.path.exists(args.dataset_file):
        logger.error(f"Dataset file {args.dataset_file} not found!")
        return
    
    logger.info("Setting up Gemma 3 4B model and tokenizer...")
    model, tokenizer = setup_model_and_tokenizer(args.model_name)
    
    logger.info("Setting up LoRA configuration...")
    lora_config = setup_lora_config()
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    model.print_trainable_parameters()
    
    logger.info("Loading dataset...")
    dataset = ConversationDataset(args.dataset_file, tokenizer, args.max_length)
    
    # Split dataset (80% train, 20% validation)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    logger.info(f"Train size: {len(train_dataset)}, Validation size: {len(val_dataset)}")
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Create DeepSpeed config
    deepspeed_config_path = create_deepspeed_config_gemma3(args.output_dir, args.batch_size)
    
    # Training arguments for DeepSpeed
# Training arguments for DeepSpeed
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=6,  # To get effective batch size of 12
        logging_steps=1,
        logging_first_step=True,
        eval_strategy="epoch",  # Валидация на каждой эпохе
        save_strategy="epoch",  # Сохранение на каждой эпохе
        save_total_limit=3,
        load_best_model_at_end=False,
        report_to=None,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        deepspeed=deepspeed_config_path,
        bf16=True,  # Более стабильно для больших моделей
        fp16=False,
        dataloader_drop_last=True,
        warmup_steps=10,
        learning_rate=args.learning_rate,
        adam_beta1=0.9,
        adam_beta2=0.95,  # Match DeepSpeed config
        weight_decay=0.01,
        max_grad_norm=1.0,
    )
    
    # Initialize trainer
    trainer = DeepSpeedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    
    logger.info("Starting training with DeepSpeed for Gemma 3 4B...")
    logger.info(f"Total training samples: {len(train_dataset)}")
    logger.info(f"Total validation samples: {len(val_dataset)}")
    
    # Start training
    trainer.train()
    
    logger.info("Saving model...")
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    
    # Save training info
    training_info = {
        "model_name": args.model_name,
        "dataset_size": len(dataset),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate
    }
    
    with open(os.path.join(args.output_dir, "training_info.json"), "w") as f:
        json.dump(training_info, f, indent=2)
    
    logger.info("Training completed successfully!")
    logger.info(f"Model saved to: {args.output_dir}")

if __name__ == "__main__":
    main()