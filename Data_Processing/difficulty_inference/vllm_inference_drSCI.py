# This script generates model inference results using VLLM. 
#   Offline batched inference using vllm for Dr. SCI Dataset.
import os
import re
from vllm import LLM, SamplingParams
from constants import ANSWER_PATTERN_BOXED_SIMPLE,ANSWER_PATTERN_BOXED_SIMPLE_TEXT,equality_checker,QUERY_TEMPLATE_BOXED_withsubject
from utils import read_jsonl_data, write_jsonl_data,set_seed
import random
import argparse
import pandas as pd
from tqdm import tqdm
from datetime import datetime
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import datasets
import pickle
import numpy as np
import torch
import random as py_random



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, type=str, help="Path to parquet file")
    parser.add_argument("--data_name", default="processed_science", type=str)
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen3-32B", type=str)
    parser.add_argument("--output_dir", default="./output", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num_test_sample", default=-1, type=int) # -1 for full data
    parser.add_argument("--temperature", default=0, type=float)
    parser.add_argument("--top_p", default=1, type=float)
    parser.add_argument("--correct_k", default=8, type=int)
    parser.add_argument("--max_tokens_per_call", default=4096, type=int)
    parser.add_argument("--tp_size", default=1, type=int)
    parser.add_argument("--dp_size", default=1, type=int)
    parser.add_argument("--batch_size", default=10000, type=int, help="Batch size for checkpointing")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if available")
    args = parser.parse_args()
    args.top_p = 1 if args.temperature == 0 else args.top_p # top_p must be 1 when using greedy sampling (vllm)
    return args

def prepare_data(args):
    # Load parquet dataset
    print(f"Loading dataset from {args.data_path}...")
    dataset = datasets.load_dataset("parquet", data_files=args.data_path)["train"]
    examples = dataset.to_list()
    print(f"Loaded {len(examples)} examples")
    
    data_name = args.data_name

    # sample `num_test_sample` from dataset
    if args.num_test_sample > 0 and args.num_test_sample < len(examples):
        examples = random.sample(examples, args.num_test_sample)
        print(f"Sampled {len(examples)} examples")

    # get out_file name
    model_name = os.path.basename(args.model_name_or_path)
    out_file_prefix = f'{model_name}_seed{args.seed}'
    out_file = f'{args.output_dir}/{out_file_prefix}_vllm_genresult.jsonl'
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Output file: {out_file}")
    
    return examples, out_file

def extract_answer(solution_str: str) -> str:
    """Extract answer from solution string using regex patterns with proper brace matching."""
    
    def extract_boxed_content(text, pattern_start):
        """Extract content from \boxed{...} handling nested braces properly."""
        matches = list(re.finditer(pattern_start, text))
        if not matches:
            return None
            
        # Use the last match
        match = matches[-1]
        start_pos = match.end() - 1  # Position of the opening brace
        
        if start_pos >= len(text) or text[start_pos] != '{':
            return None
            
        # Count braces to find the matching closing brace
        brace_count = 0
        pos = start_pos
        
        while pos < len(text):
            if text[pos] == '{':
                brace_count += 1
            elif text[pos] == '}':
                brace_count -= 1
                if brace_count == 0:
                    # Found matching closing brace
                    return text[start_pos + 1:pos]
            pos += 1
        
        return None
    
    # Try to extract solution from boxed format with text
    boxed_text_pattern = r"\\boxed\{\\text\{"
    result = extract_boxed_content(solution_str, boxed_text_pattern)
    if result is not None:
        # For \boxed{\text{...}}, we need to extract the content inside \text{...}
        text_match = re.search(r'^\\text\{(.*)\}$', result)
        if text_match:
            return text_match.group(1)
        return result
    
    # Try simple boxed format if text format failed
    boxed_simple_pattern = r"\\boxed\{"
    result = extract_boxed_content(solution_str, boxed_simple_pattern)
    if result is not None:
        return result
    
    return None

def process_one_output(output, sample, check=False):
    outputs = [i.text for i in output.outputs]
    
    # 1. parse answer using extract_answer function
    answers = []
    for i in outputs:
        extracted = extract_answer(i)
        if extracted:
            answers.append(extracted)
        else:
            # Fallback to original regex patterns
            match = re.search(ANSWER_PATTERN_BOXED_SIMPLE_TEXT, i)
            if not match:
                match = re.search(ANSWER_PATTERN_BOXED_SIMPLE, i)
            if match:
                answers.append(match.group(1))
            else:
                answers.append("No answer found")
    
    # 2. check equality if requested
    assert len(answers) > 0
    if check:
        # question = sample['extra_info']['question']
        # ground_truth = sample['reward_model']['ground_truth']
        # correctness = [equality_checker(question, ground_truth, ans) for ans in answers]
        # score = 1 if len(answers) == 1 else sum(correctness) / len(answers)
        # difficulty = f'{sum(correctness)}/{len(answers)}'
        
        # # 4. prepare output
        # output_data = {
        #     'idx': sample['idx'],
        #     'question': question,
        #     'reference_answer': ground_truth,
        #     'subject': sample['extra_info']['subject'],
        #     'parsed_answers': answers,
        #     'difficulty': difficulty,
        #     'correctness': correctness,
        #     'score': score,
        #     'messages': sample['messages'],
        #     'prompt': sample['prompt'],
        #     'match_rule': sample['extra_info']['match_rule'],
        #     'verification_method': sample['extra_info']['verification_method'],
        #     'from': sample['extra_info']['from']
        # }
        pass
    else:
        output_data = {
            'idx': sample['idx'],
            'question': sample['extra_info']['question'],
            'reference_answer': sample['reward_model']['ground_truth'],
            'subject': sample['extra_info']['subject'],
            'parsed_answers': answers,
            'messages': sample['messages'],
            'prompt': sample['prompt'],
            'match_rule': sample['extra_info']['match_rule'],
            'verification_method': sample['extra_info']['verification_method'],
            'from': sample['extra_info']['from'],
            'extra_info': sample['extra_info'],
        }
    return output_data


def save_checkpoint(processed_indices, checkpoint_file):
    """Save processed record indices to checkpoint file"""
    with open(checkpoint_file, 'wb') as f:
        pickle.dump(processed_indices, f)

def load_checkpoint(checkpoint_file):
    """Load processed record indices from checkpoint file"""
    if os.path.exists(checkpoint_file):
        try:
            with open(checkpoint_file, 'rb') as f:
                return pickle.load(f)
        except:
            print("Warning: Could not load checkpoint file, starting fresh")
            return set()
    return set()

def append_to_jsonl(records, output_file):
    """Append records to JSONL file"""
    with open(output_file, 'a') as f:
        for record in records:
            f.write(json.dumps(record) + '\n')

def main(args):
    # Set seed
    py_random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # load model
    kwargs = {"pretrained_model_name_or_path": args.model_name_or_path, "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(**kwargs)
    
    model = LLM(model=args.model_name_or_path, 
                trust_remote_code=True, 
                data_parallel_size=args.dp_size, 
                tensor_parallel_size=args.tp_size,
                gpu_memory_utilization=0.92,
                enable_prefix_caching=True,
                seed=args.seed)  # Set seed at model level instead of per-request
    
    # infer & eval
    examples, out_file = prepare_data(args)
    
    # Setup checkpoint files
    checkpoint_file = os.path.join(args.output_dir, "inference_checkpoint.pkl")
    
    # Load checkpoint
    processed_indices = load_checkpoint(checkpoint_file) if args.resume else set()
    
    if processed_indices:
        print(f"Resuming: {len(processed_indices)} records already processed")
    else:
        print("Starting fresh processing")
        # Clear output file if starting fresh
        if os.path.exists(out_file):
            os.remove(out_file)
    
    print("=" * 50)
    print("data:", args.data_name, " ,samples:", len(examples))
    if len(examples) > 0:
        print(examples[0])

    # Process data in batches
    total_samples = len(examples)
    batch_size = args.batch_size
    
    for batch_start in range(0, total_samples, batch_size):
        batch_end = min(batch_start + batch_size, total_samples)
        print(f"\nProcessing batch {batch_start//batch_size + 1}: samples {batch_start} to {batch_end-1}")
        
        # Check if this batch was already processed
        batch_indices = set(range(batch_start, batch_end))
        if batch_indices.issubset(processed_indices):
            print(f"Batch {batch_start//batch_size + 1} already processed, skipping...")
            continue
        
        # Get unprocessed examples in this batch
        batch_examples = []
        batch_original_indices = []
        for i in range(batch_start, batch_end):
            if i not in processed_indices:
                batch_examples.append(examples[i])
                batch_original_indices.append(i)
        
        if not batch_examples:
            print(f"No unprocessed examples in batch {batch_start//batch_size + 1}")
            continue
        
        print(f"Processing {len(batch_examples)} unprocessed examples in this batch...")
        
        # Prepare samples for this batch
        samples = []
        for idx, example in enumerate(tqdm(batch_examples, desc="Preparing batch samples")):
            try:
                # Extract data from processed format
                question = example['extra_info']['question']
                ground_truth = example['reward_model']['ground_truth']
                subject = example['extra_info']['subject']
                
                # Use the existing prompt from the processed data
                messages = example['prompt']  # This should already be in the correct format
                
                # Apply chat template to get final prompt
                input_prompt = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False
                )
                
                sample = {
                    'idx': batch_original_indices[idx],  # Use original index
                    'messages': messages,
                    'prompt': input_prompt,
                    'extra_info': example['extra_info'],
                    'reward_model': example['reward_model']
                }
                samples.append(sample)
                
            except KeyError as e:
                print(f"Error processing example {batch_original_indices[idx]}: Missing key {e}")
                continue

        if not samples:
            print("No valid samples to process in this batch")
            continue
        
        # Run inference for this batch
        input_prompts = [sample['prompt'] for sample in samples]
        stop_words = ["</s>","<|im_end|>"]
        print("Starting inference for this batch...")
        
        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens_per_call,
            n=args.correct_k,
            # Remove seed parameter here to enable FlashInfer
            # seed=args.seed,
            stop=stop_words
        )
        
        outputs = model.generate(
            input_prompts,
            sampling_params
        )
        
        print("Inference finished for this batch, processing outputs...")
        batch_outputs = [process_one_output(output, sample) for output, sample in zip(outputs, samples)]
        
        # Save batch results
        append_to_jsonl(batch_outputs, out_file)
        print(f"Saved {len(batch_outputs)} results from batch {batch_start//batch_size + 1}")
        
        # Update processed indices
        for sample in samples:
            processed_indices.add(sample['idx'])
        
        # Save checkpoint
        save_checkpoint(processed_indices, checkpoint_file)
        print(f"Checkpoint saved: {len(processed_indices)} total samples processed")
    
    print("\nAll batches completed!")
    print(f"Total processed samples: {len(processed_indices)}")
    
    # Print final sample if any outputs exist
    if os.path.exists(out_file):
        with open(out_file, 'r') as f:
            lines = f.readlines()
            if lines:
                print("Sample output:")
                print(json.loads(lines[0]))


if __name__ == "__main__":
    args = parse_args()
    set_seed(args.seed)
    main(args)