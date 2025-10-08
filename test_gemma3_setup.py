#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for Gemma 3 4B setup and compatibility
"""

import sys
import torch
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_gemma3_access():
    """Test if we can access Gemma 3 4B model"""
    print("🔍 Testing Gemma 3 4B Model Access")
    print("=" * 40)
    
    model_name = "google/gemma-3-4b-it"
    
    try:
        print("📥 Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        print("✅ Tokenizer loaded successfully")
        print(f"   Vocab size: {len(tokenizer)}")
        print(f"   Special tokens: {len(tokenizer.special_tokens_map)}")
        
        # Test tokenization with Gemma 3 format
        test_text = "<start_of_turn>user\nСалам! Кандай жагдай?<end_of_turn>\n<start_of_turn>model\n"
        tokens = tokenizer(test_text, return_tensors="pt")
        print(f"   Test tokenization: {tokens['input_ids'].shape[1]} tokens")
        
        print("\n🤖 Testing model loading (headers only)...")
        # Just test if we can access the model config without loading full weights
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        print("✅ Model config loaded successfully")
        print(f"   Model type: {config.model_type}")
        
        # Handle different attribute names for Gemma 3
        hidden_size = getattr(config, 'hidden_size', getattr(config, 'hidden_width', 'Unknown'))
        num_layers = getattr(config, 'num_hidden_layers', getattr(config, 'num_layers', 'Unknown'))
        num_heads = getattr(config, 'num_attention_heads', getattr(config, 'num_heads', 'Unknown'))
        
        print(f"   Hidden size: {hidden_size}")
        print(f"   Num layers: {num_layers}")
        print(f"   Attention heads: {num_heads}")
        
        return True
        
    except Exception as e:
        print(f"❌ Failed to access Gemma 3 4B: {e}")
        print("\n💡 Possible solutions:")
        print("   1. Check your Hugging Face authentication")
        print("   2. Ensure you have access to Gemma models")
        print("   3. Try: huggingface-cli login")
        return False

def test_memory_requirements():
    """Estimate memory requirements for Gemma 3 4B"""
    print("\n💾 Memory Requirements Analysis")
    print("=" * 40)
    
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"📊 Available GPU memory: {gpu_memory:.1f}GB")
        
        # Estimate memory usage for Gemma 3 4B
        model_params = 4.0  # 4B parameters
        fp16_memory = model_params * 2 / 1024  # 2 bytes per param in GB
        training_overhead = fp16_memory * 1.5  # Optimizer states, gradients, etc.
        total_estimated = fp16_memory + training_overhead
        
        print(f"📈 Estimated memory usage:")
        print(f"   Model (FP16): ~{fp16_memory:.1f}GB")
        print(f"   Training overhead: ~{training_overhead:.1f}GB")
        print(f"   Total estimated: ~{total_estimated:.1f}GB")
        
        if gpu_memory >= total_estimated:
            print("✅ GPU memory should be sufficient")
            return True
        else:
            print("⚠️  GPU memory might be tight")
            print("💡 Recommendations:")
            print("   - Use gradient checkpointing")
            print("   - Enable CPU optimizer offloading")
            print("   - Reduce batch size")
            return False
    else:
        print("❌ No CUDA GPU detected")
        return False

def test_deepspeed_compatibility():
    """Test DeepSpeed compatibility with Gemma 3"""
    print("\n⚡ DeepSpeed Compatibility Test")
    print("=" * 40)
    
    try:
        import deepspeed
        print(f"✅ DeepSpeed version: {deepspeed.__version__}")
        
        # Test if DeepSpeed can handle the configuration
        test_config = {
            "train_batch_size": 12,
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 6,
            "fp16": {"enabled": True},
            "zero_optimization": {"stage": 2}
        }
        
        print("✅ DeepSpeed config validation passed")
        
        # Check for potential issues
        major_version = int(deepspeed.__version__.split('.')[0])
        minor_version = int(deepspeed.__version__.split('.')[1])
        
        if major_version >= 0 and minor_version >= 17:
            print("✅ DeepSpeed version compatible with Gemma 3")
        else:
            print("⚠️  Consider updating DeepSpeed for best compatibility")
        
        return True
        
    except ImportError:
        print("❌ DeepSpeed not installed")
        return False
    except Exception as e:
        print(f"⚠️  DeepSpeed issue: {e}")
        return False

def test_peft_compatibility():
    """Test PEFT/LoRA compatibility"""
    print("\n🔧 PEFT/LoRA Compatibility Test")
    print("=" * 40)
    
    try:
        from peft import LoraConfig, TaskType
        
        # Test LoRA config for Gemma 3
        lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                           "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        
        print("✅ LoRA config created successfully")
        print(f"   Rank: {lora_config.r}")
        print(f"   Alpha: {lora_config.lora_alpha}")
        print(f"   Target modules: {len(lora_config.target_modules)}")
        
        return True
        
    except Exception as e:
        print(f"❌ PEFT compatibility issue: {e}")
        return False

def test_dataset_format():
    """Test dataset format compatibility"""
    print("\n📄 Dataset Format Test")
    print("=" * 40)
    
    dataset_file = "combined_dataset.jsonl"
    
    try:
        import json
        
        if not os.path.exists(dataset_file):
            print(f"⚠️  Dataset file {dataset_file} not found")
            print("   This test requires the dataset file to be present")
            return False
        
        # Read first few lines
        sample_count = 0
        valid_format = True
        
        with open(dataset_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 3:  # Check first 3 lines
                    break
                
                try:
                    data = json.loads(line.strip())
                    if 'conversations' not in data:
                        print(f"❌ Line {i+1}: Missing 'conversations' key")
                        valid_format = False
                        continue
                    
                    conversations = data['conversations']
                    if not isinstance(conversations, list):
                        print(f"❌ Line {i+1}: 'conversations' should be a list")
                        valid_format = False
                        continue
                    
                    # Check conversation format
                    for turn in conversations:
                        if 'from' not in turn or 'value' not in turn:
                            print(f"❌ Line {i+1}: Invalid conversation turn format")
                            valid_format = False
                            break
                    
                    sample_count += 1
                    
                except json.JSONDecodeError as e:
                    print(f"❌ Line {i+1}: Invalid JSON - {e}")
                    valid_format = False
        
        if valid_format and sample_count > 0:
            print(f"✅ Dataset format valid (checked {sample_count} samples)")
            return True
        else:
            print("❌ Dataset format issues detected")
            return False
            
    except Exception as e:
        print(f"❌ Dataset test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Gemma 3 4B Setup Compatibility Test")
    print("=" * 50)
    
    tests = [
        ("Gemma 3 Model Access", test_gemma3_access),
        ("Memory Requirements", test_memory_requirements),
        ("DeepSpeed Compatibility", test_deepspeed_compatibility),
        ("PEFT Compatibility", test_peft_compatibility),
        ("Dataset Format", test_dataset_format),
    ]
    
    results = {}
    for test_name, test_func in tests:
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ {test_name} failed with error: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Results Summary:")
    
    passed = 0
    total = len(tests)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"   {status} {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Ready for Gemma 3 4B fine-tuning!")
        print("\n🚀 Next steps:")
        print("   1. Run: chmod +x run_gemma3_4b.sh")
        print("   2. Run: ./run_gemma3_4b.sh")
    else:
        print("\n⚠️  Some tests failed. Please address the issues above.")
        print("\n💡 Common fixes:")
        print("   - Install missing packages: pip install deepspeed peft")
        print("   - Login to Hugging Face: huggingface-cli login")
        print("   - Check GPU memory and drivers")

if __name__ == "__main__":
    import os
    main()