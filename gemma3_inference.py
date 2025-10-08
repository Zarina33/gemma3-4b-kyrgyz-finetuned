#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Inference script for fine-tuned Gemma 3 4B model
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Gemma3Inference:
    def __init__(self, base_model_name: str = "google/gemma-3-4b-it", adapter_path: str = None):
        """
        Initialize the Gemma 3 4B inference pipeline
        
        Args:
            base_model_name: Name of the base Gemma 3 model
            adapter_path: Path to the fine-tuned LoRA adapter
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer
        logger.info("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name,
            trust_remote_code=True,
            use_fast=True
        )
        
        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load base model
        logger.info("Loading base model...")
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
            use_cache=True,
        )
        
        # Load LoRA adapter if provided
        if adapter_path:
            logger.info("Loading LoRA adapter...")
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            logger.info("LoRA adapter loaded successfully!")
        
        # Set to evaluation mode
        self.model.eval()
        
        logger.info("Gemma 3 4B model loaded successfully!")
    
    def format_prompt_gemma3(self, user_input: str) -> str:
        """Format user input with Gemma 3 conversation template"""
        return f"<start_of_turn>user\n{user_input}<end_of_turn>\n<start_of_turn>model\n"
    
    def generate_response(
        self, 
        prompt: str, 
        max_new_tokens: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        repetition_penalty: float = 1.1
    ) -> str:
        """
        Generate response for given prompt using Gemma 3 format
        
        Args:
            prompt: User input prompt
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more creative)
            top_p: Top-p sampling parameter
            top_k: Top-k sampling parameter
            do_sample: Whether to use sampling or greedy decoding
            repetition_penalty: Penalty for repetitive text
        
        Returns:
            Generated response
        """
        # Format prompt
        formatted_prompt = self.format_prompt_gemma3(prompt)
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024
        )
        
        if self.device == "cuda":
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                early_stopping=True,
                use_cache=True
            )
        
        # Decode response
        full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the model's response (after the last <start_of_turn>model)
        if "<start_of_turn>model\n" in full_response:
            response = full_response.split("<start_of_turn>model\n")[-1].strip()
            # Remove any trailing end_of_turn if present
            if "<end_of_turn>" in response:
                response = response.split("<end_of_turn>")[0].strip()
        else:
            # Fallback: remove the input prompt
            response = full_response[len(formatted_prompt):].strip()
        
        return response
    
    def chat(self):
        """Interactive chat mode"""
        print("\n🤖 Gemma 3 4B Kyrgyz Chat Bot Ready!")
        print("💬 Кыргызча сүйлөшүүгө даярмын! Type 'quit' to exit.\n")
        
        conversation_history = []
        
        while True:
            try:
                user_input = input("👤 You: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'q', 'чык', 'бүт']:
                    print("👋 Кош болуңуз! Goodbye!")
                    break
                
                if not user_input:
                    continue
                
                print("🤖 Gemma 3: ", end="", flush=True)
                response = self.generate_response(user_input)
                print(response)
                print()
                
                # Store conversation for context (optional enhancement)
                conversation_history.append({"user": user_input, "assistant": response})
                
            except KeyboardInterrupt:
                print("\n👋 Кош болуңуз! Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                continue
    
    def batch_test(self, test_prompts: list = None):
        """Test multiple prompts"""
        if test_prompts is None:
            test_prompts = [
                "Салам! Сиз кандай жардам бере аласыз?",
                "Python программасын жазуу үчүн кандай кадамдарды аткаруу керек?",
                "Кыргызстандын борбору кайсы шаар?",
                "Машина үйрөнүү деген эмне?",
                "Дүйнөдө канча өлкө бар?",
                "Көп жиптердүү программалоонун артыкчылыктары эмне?",
                "Искусственный интеллект кыргыз тилин үйрөнө алабы?",
                "Бул моделди кантип колдоно алам?"
            ]
        
        print("🧪 Testing Gemma 3 4B with sample prompts:\n")
        print("=" * 60)
        
        for i, prompt in enumerate(test_prompts, 1):
            print(f"\nTest {i}:")
            print(f"👤 Prompt: {prompt}")
            print("🤖 Response: ", end="", flush=True)
            
            try:
                response = self.generate_response(prompt)
                print(response)
            except Exception as e:
                print(f"Error generating response: {e}")
            
            print("-" * 60)

def main():
    parser = argparse.ArgumentParser(description="Inference with fine-tuned Gemma 3 4B model")
    parser.add_argument("--base_model", default="google/gemma-3-4b-it", help="Base model name")
    parser.add_argument("--adapter_path", default=None, help="Path to LoRA adapter")
    parser.add_argument("--prompt", type=str, help="Single prompt to generate response for")
    parser.add_argument("--chat", action="store_true", help="Start interactive chat mode")
    parser.add_argument("--test", action="store_true", help="Run batch test with sample prompts")
    parser.add_argument("--max_tokens", type=int, default=200, help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p sampling")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    
    args = parser.parse_args()
    
    # Initialize inference pipeline
    try:
        inference = Gemma3Inference(
            base_model_name=args.base_model,
            adapter_path=args.adapter_path
        )
    except Exception as e:
        logger.error(f"Failed to initialize model: {e}")
        return
    
    if args.chat:
        # Interactive chat mode
        inference.chat()
    elif args.test:
        # Batch test mode
        inference.batch_test()
    elif args.prompt:
        # Single prompt mode
        print(f"👤 Prompt: {args.prompt}")
        print("🤖 Response: ", end="", flush=True)
        try:
            response = inference.generate_response(
                args.prompt,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k
            )
            print(response)
        except Exception as e:
            print(f"Error: {e}")
    else:
        # Default: show help and run a quick test
        print("🤖 Gemma 3 4B Inference Tool")
        print("============================")
        print("\nUsage examples:")
        print("  python gemma3_inference.py --chat")
        print("  python gemma3_inference.py --test")
        print("  python gemma3_inference.py --prompt 'Салам!'")
        print("  python gemma3_inference.py --adapter_path ./gemma3-4b-kyrgyz-finetuned --chat")
        print("\nRunning quick test...")
        
        # Quick test
        test_prompt = "Салам! Сиз кандай жардам бере аласыз?"
        print(f"\n👤 Test prompt: {test_prompt}")
        print("🤖 Response: ", end="", flush=True)
        
        try:
            response = inference.generate_response(test_prompt)
            print(response)
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()