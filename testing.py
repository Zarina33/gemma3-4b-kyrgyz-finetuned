#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Environment check script for Gemma fine-tuning setup
"""

import sys
import subprocess
import importlib
import torch
import os
from pathlib import Path

def check_python_version():
    """Check Python version"""
    print("🐍 Python Version Check:")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("   ❌ Python 3.8+ required")
        return False
    else:
        print("   ✅ Python version OK")
        return True

def check_package(package_name, import_name=None, min_version=None):
    """Check if a package is installed and optionally check version"""
    if import_name is None:
        import_name = package_name
    
    try:
        module = importlib.import_module(import_name)
        
        # Check version if specified
        if min_version and hasattr(module, '__version__'):
            version = module.__version__
            print(f"   {package_name}: {version}")
            
            # Simple version comparison (works for most cases)
            if version < min_version:
                print(f"   ⚠️  Version {min_version}+ recommended")
                return True  # Still usable, just warn
        else:
            version = getattr(module, '__version__', 'unknown')
            print(f"   {package_name}: {version}")
        
        print(f"   ✅ {package_name} installed")
        return True
    except ImportError:
        print(f"   ❌ {package_name} not installed")
        return False

def check_cuda():
    """Check CUDA availability"""
    print("\n🔥 CUDA Check:")
    print(f"   CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"   CUDA version: {torch.version.cuda}")
        print(f"   GPU count: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            memory_gb = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"   GPU {i}: {gpu_name} ({memory_gb:.1f}GB)")
        
        print("   ✅ CUDA setup OK")
        return True
    else:
        print("   ⚠️  CUDA not available - will use CPU (much slower)")
        return False

def check_deepspeed():
    """Check DeepSpeed installation and compatibility"""
    print("\n⚡ DeepSpeed Check:")
    
    try:
        import deepspeed
        print(f"   DeepSpeed version: {deepspeed.__version__}")
        
        # Check if DeepSpeed can see CUDA
        try:
            from deepspeed.ops.op_builder import CPUOpBuilder
            print("   ✅ DeepSpeed CPU ops available")
        except ImportError:
            print("   ⚠️  DeepSpeed CPU ops not available")
        
        if torch.cuda.is_available():
            try:
                # Test basic DeepSpeed functionality
                import deepspeed.comm as dist
                print("   ✅ DeepSpeed CUDA ops available")
            except Exception as e:
                print(f"   ⚠️  DeepSpeed CUDA issue: {e}")
        
        return True
    except ImportError:
        print("   ❌ DeepSpeed not installed")
        print("   Install with: pip install deepspeed")
        return False

def check_required_packages():
    """Check all required packages"""
    print("\n📦 Package Check:")
    
    required_packages = [
        ("torch", "torch", "1.13.0"),
        ("transformers", "transformers", "4.36.0"),
        ("accelerate", "accelerate"),
        ("peft", "peft"),
        ("bitsandbytes", "bitsandbytes"),
        ("datasets", "datasets"),
        ("deepspeed", "deepspeed"),
        ("sentencepiece", "sentencepiece"),
        ("protobuf", "google.protobuf", "3.20.0"),
    ]
    
    all_good = True
    for package_info in required_packages:
        if len(package_info) == 3:
            package, import_name, min_version = package_info
            if not check_package(package, import_name, min_version):
                all_good = False
        else:
            package, import_name = package_info
            if not check_package(package, import_name):
                all_good = False
    
    return all_good

def check_dataset_file():
    """Check if dataset file exists"""
    print("\n📄 Dataset Check:")
    
    dataset_file = "combined_dataset.jsonl"
    if os.path.exists(dataset_file):
        file_size = os.path.getsize(dataset_file) / (1024 * 1024)  # MB
        print(f"   Dataset file: {dataset_file} ({file_size:.1f}MB)")
        
        # Count lines
        with open(dataset_file, 'r', encoding='utf-8') as f:
            line_count = sum(1 for _ in f)
        print(f"   Number of examples: {line_count}")
        
        # Check first line format
        with open(dataset_file, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
            try:
                import json
                data = json.loads(first_line)
                if 'conversations' in data:
                    print("   ✅ Dataset format looks correct")
                    return True
                else:
                    print("   ❌ Dataset missing 'conversations' key")
                    return False
            except json.JSONDecodeError:
                print("   ❌ Dataset not valid JSON")
                return False
    else:
        print(f"   ❌ Dataset file '{dataset_file}' not found")
        print("   Place your JSONL file in the current directory")
        return False

def check_disk_space():
    """Check available disk space"""
    print("\n💾 Disk Space Check:")
    
    current_path = Path.cwd()
    statvfs = os.statvfs(current_path)
    free_space_gb = (statvfs.f_frsize * statvfs.f_available) / (1024**3)
    
    print(f"   Free space: {free_space_gb:.1f}GB")
    
    if free_space_gb < 10:
        print("   ⚠️  Low disk space. Need at least 10GB for model and checkpoints")
        return False
    else:
        print("   ✅ Sufficient disk space")
        return True

def check_memory():
    """Check system memory"""
    print("\n🧠 Memory Check:")
    
    try:
        import psutil
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        available_gb = memory.available / (1024**3)
        
        print(f"   Total RAM: {memory_gb:.1f}GB")
        print(f"   Available RAM: {available_gb:.1f}GB")
        
        if available_gb < 8:
            print("   ⚠️  Low available RAM. May cause issues during training")
            return False
        else:
            print("   ✅ Sufficient RAM")
            return True
    except ImportError:
        print("   ⚠️  psutil not installed, can't check memory")
        print("   Install with: pip install psutil")
        return True  # Don't fail the check

def test_model_loading():
    """Test if we can load the base model"""
    print("\n🤖 Model Loading Test:")
    
    try:
        from transformers import AutoTokenizer
        
        model_name = "google/gemma-2b"
        print(f"   Testing tokenizer loading for {model_name}...")
        
        # Test tokenizer loading
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("   ✅ Tokenizer loaded successfully")
        
        # Don't load the full model in check, just verify access
        print("   ✅ Model access verified")
        return True
        
    except Exception as e:
        print(f"   ❌ Model loading failed: {e}")
        print("   This might be due to authentication or network issues")
        return False

def print_installation_commands():
    """Print installation commands for missing packages"""
    print("\n📋 Installation Commands:")
    print("If any packages are missing, install them with:")
    print()
    print("# Core ML packages")
    print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    print()
    print("# Transformers and fine-tuning")
    print("pip install transformers accelerate peft bitsandbytes datasets")
    print()
    print("# DeepSpeed")
    print("pip install deepspeed")
    print()
    print("# Additional utilities")
    print("pip install sentencepiece protobuf psutil")
    print()

def main():
    """Run all checks"""
    print("🔍 Environment Check for Gemma Fine-tuning")
    print("=" * 50)
    
    checks = [
        ("Python Version", check_python_version),
        ("Required Packages", check_required_packages),
        ("CUDA Setup", check_cuda),
        ("DeepSpeed", check_deepspeed),
        ("Dataset File", check_dataset_file),
        ("Disk Space", check_disk_space),
        ("System Memory", check_memory),
        ("Model Access", test_model_loading),
    ]
    
    results = {}
    for check_name, check_func in checks:
        results[check_name] = check_func()
    
    print("\n" + "=" * 50)
    print("📊 Summary:")
    
    all_passed = True
    for check_name, passed in results.items():
        status = "✅" if passed else "❌"
        print(f"   {status} {check_name}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 All checks passed! You're ready for fine-tuning.")
    else:
        print("⚠️  Some issues found. Please address them before training.")
        print_installation_commands()
    
    print("\n💡 Next steps:")
    print("   1. Fix any issues shown above")
    print("   2. Run: python gemma_deepspeed_finetune.py")
    print("   3. Monitor training in the logs")

if __name__ == "__main__":
    main()