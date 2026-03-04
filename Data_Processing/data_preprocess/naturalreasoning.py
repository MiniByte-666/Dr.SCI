# This script processes the NaturalReasoning dataset to Dr. SCI's format.
import os
import jsonlines
import argparse
import json
import datasets
from tqdm import tqdm
from openai import OpenAI
import multiprocessing as mp
from functools import partial
import time
import re
import pickle

SUBJECTS=['math', 'physics', 'chemistry', 'biology', 'cs', 'medicine', 'economics', 'science']

# Initialize OpenAI client
# Required packages, and environment variable OPENAI_API_KEY
client=OpenAI()
deployment_name = "gpt-4o"  # Change this to your actual deployment name

QUERY_TEMPLATE_BOXED="""
Solve the following {subject} problem step by step. The last line of your response should be of the form: 'The final answer is: $\\boxed{{$ANSWER}}$' (without quotes) where $ANSWER is your answer.

{Question}
""".strip()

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


def retry_openai_call(func, *args, **kwargs):
    """Retry OpenAI API calls with exponential backoff for timeout and rate limit errors"""
    timeout = 5
    while True:
        try:
            return func(*args, **kwargs)
        except Exception as e:
            print(f"Retrying after {timeout}s due to: {e}",flush=True)
            time.sleep(timeout)
            timeout += 5

def classify_subject(question):
    """Classify the subject of a question using GPT-4o"""
    try:
        def api_call():
            return client.chat.completions.create(
                model=deployment_name,
                messages=[
                    {"role": "system", "content": "You are a subject classifier. Given a question, classify it into one of these STEM subjects: math, physics, chemistry, biology, medicine, cs, economics. If the question belongs to STEM but cannot be confidently categorized into these specific subjects, respond with 'science'. If the question does not belong to STEM (such as history, literature, philosophy, ethics, social studies, etc.), respond with 'discard'. Respond with only the subject name in lowercase."},
                    {"role": "user", "content": f"Classify this question: {question}"}
                ],
                max_tokens=10,
                temperature=0
            )
        
        response = retry_openai_call(api_call)
        subject = response.choices[0].message.content.strip().lower()
        # Validate the response
        valid_subjects = ['math', 'physics', 'chemistry', 'biology', 'cs', 'medicine', 'economics', 'science']
        return subject if subject in valid_subjects else 'discard'
    except Exception as e:
        
        print(f"Error classifying subject: {e}")
        return 'discard'

def is_multiple_choice(question):
    """Check if a question is multiple choice using GPT-4o"""
    try:
        def api_call():
            return client.chat.completions.create(
                model=deployment_name,
                messages=[
                    {"role": "system", "content": "You are a question type classifier. Determine if the given question is a multiple choice question (has options like A, B, C, D or similar). Respond with only 'yes' or 'no'."},
                    {"role": "user", "content": f"Is this a multiple choice question? {question}"}
                ],
                max_tokens=5,
                temperature=0
            )
        
        response = retry_openai_call(api_call)
        result = response.choices[0].message.content.strip().lower()
        return result == 'yes'
    except Exception as e:
        
        print(f"Error checking if multiple choice: {e}")
        return False

def extract_answer_choice(question, reference_answer):
    """Extract the answer choice (A, B, C, D, etc.) from a multiple choice question using GPT-4o"""
    try:
        def api_call():
            return client.chat.completions.create(
                model=deployment_name,
                messages=[
                    {"role": "system", "content": "You are an answer extractor. Given a multiple choice question and its reference answer, extract only the choice letter (A, B, C, D, etc.). Respond with only the single letter."},
                    {"role": "user", "content": f"Question: {question}\n\nReference Answer: {reference_answer}\n\nWhat is the answer choice letter?"}
                ],
                max_tokens=5,
                temperature=0
            )
        
        response = retry_openai_call(api_call)
        choice = response.choices[0].message.content.strip().upper()
        # Validate it's a single letter
        if len(choice) == 1 and choice.isalpha():
            return choice
        return reference_answer
    except Exception as e:
        
        print(f"Error extracting answer choice: {e}")
        return reference_answer

def is_proof_question(question, subject):
    """Determine if a math question requires a proof"""
    if subject != 'math':
        return False
    
    try:
        def api_call():
            return client.chat.completions.create(
                model=deployment_name,
                messages=[
                    {"role": "system", "content": "You are analyzing a math question to determine if it requires a proof. Proof questions ask to prove, show, demonstrate, or establish the validity of a statement, theorem, or property. Respond with only 'yes' or 'no'."},
                    {"role": "user", "content": f"Does this math question require a proof? Question: {question}"}
                ],
                max_tokens=5,
                temperature=0
            )
        
        response = retry_openai_call(api_call)
        result = response.choices[0].message.content.strip().lower()
        return result == 'yes'
    except Exception as e:
        
        print(f"Error checking if proof question: {e}")
        return False

def can_rule_verify_answer(answer, subject):
    """Determine if a physics/math answer can be verified using rules vs needs model verification"""
    try:
        def api_call():
            return client.chat.completions.create(
                model=deployment_name,
                messages=[
                    {"role": "system", "content": f"You are analyzing a {subject} answer to determine if it can be verified using rule-based methods. Rule-verifiable answers are: pure numbers (e.g. '400', '3.14'), mathematical expressions without text (e.g. '\\frac{{3}}{{4}}', '8.00 \\times 10^{{-19}}'), mathematical equations. Model-verifiable answers contain: natural language explanations, descriptions, or answers with units in words (e.g. '108 square feet', '25 feet by 25 feet', 'joules'). Respond with only 'rule' or 'model'."},
                    {"role": "user", "content": f"Can this {subject} answer be verified by rules? Answer: {answer}"}
                ],
                max_tokens=10,
                temperature=0
            )
        
        response = retry_openai_call(api_call)
        result = response.choices[0].message.content.strip().lower()
        # print(f"RULE result: {result}",flush=True)
        return result == 'rule'
    except Exception as e:
        print(f"Error determining verification method: {e}")
        # Default to model verification for safety
        return False

def process_record(record):
    orig = record
    subject = orig.get("category", "unknown")
    # for data whose ground_truth is '', use \boxed{ans} to match the original response, if not matched, we discard the data by returning and empty dict
    if orig["reference_answer"].strip() == '':
        return {}
        ground_truth=ground_truth_extracted
        match_rule=False
        verification_method="model"
    # If subject is unknown, classify using OpenAI
    if subject == "unknown" or subject is None or subject.strip() == "" or subject.lower() not in SUBJECTS:
        subject = classify_subject(orig["question"])
        if subject == 'discard':
            return {}
    else:
        subject = subject.lower()

    # Determine match_rule and verification method
    if subject =='math':
        # For math: first check if it's a proof question
        gt=None
        if is_proof_question(orig["question"], subject):
            can_rule_verify = False
        elif is_multiple_choice(orig["question"]):
            can_rule_verify = True
            gt = extract_answer_choice(orig["question"], orig["reference_answer"])
        else: 
            can_rule_verify = can_rule_verify_answer(orig["reference_answer"], subject)
        
        match_rule = can_rule_verify
        verification_method = "rule" if can_rule_verify else "model"
        ground_truth = gt if gt is not None else orig["reference_answer"]
        
    else:
        is_mc = is_multiple_choice(orig["question"])
        if is_mc:
            match_rule = True
            verification_method = "rule" 
            # Determine ground truth
            ground_truth = orig["reference_answer"]
            ground_truth = extract_answer_choice(orig["question"], orig["reference_answer"])
        else:
            can_rule_verify = can_rule_verify_answer(orig["reference_answer"], subject)
            match_rule = can_rule_verify
            verification_method = "rule" if can_rule_verify else "model"
            ground_truth = orig["reference_answer"]

    extra_info = {
        "question": orig.get("question"),
        "reference_answer": orig.get("reference_answer"),
        "subject": subject,
        "match_rule": match_rule,
        "verification_method": verification_method,
        "from":"natural_reasoning"
    }

    return {
        "data_source": 'Dr. SCI',
        "prompt": [{"role": "user", "content": QUERY_TEMPLATE_BOXED.format(subject=subject, Question=orig["question"])}],
        "ability": subject,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": extra_info,
    }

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
    with jsonlines.open(output_file, 'a') as writer:
        writer.write_all(records)

def process_record_with_index(args):
    """Process record with index for checkpoint tracking"""
    index, record = args
    try:
        processed = process_record(record)
        return index, processed
    except Exception as e:
        print(f"Error processing record {index}: {e}")
        return index, {}

def main():
    parser = argparse.ArgumentParser(description="Process naturalreasoning dataset for VERL format")
    parser.add_argument("--input_path", required=True, help="Path to input naturalreasoning dataset")
    parser.add_argument("--output_dir", required=True, help="Directory to save output file")
    parser.add_argument("--output_filename", default="RaR_science_processed.jsonl", help="Output JSONL filename")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if available")
    
    args = parser.parse_args()
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Setup file paths
    output_file = os.path.join(output_dir, args.output_filename)
    checkpoint_file = os.path.join(output_dir, "ckpt.pkl")
    
    # Load data
    ds = datasets.load_dataset(args.input_path)
    all_records = ds['train']
    total_records = len(all_records)
    
    # Load checkpoint
    processed_indices = load_checkpoint(checkpoint_file) if args.resume else set()
    
    if processed_indices:
        print(f"Resuming: {len(processed_indices)} records already processed")
    else:
        print("Starting fresh processing")
        # Clear output file if starting fresh
        if os.path.exists(output_file):
            os.remove(output_file)
    
    # Prepare records to process (with indices)
    records_to_process = []
    for i in range(total_records):
        if i not in processed_indices:
            records_to_process.append((i, all_records[i]))
    
    if not records_to_process:
        print("All records already processed!")
        return
    
    print(f"Processing {len(records_to_process)} remaining records...")
    
    # Process records and save incrementally
    successful_count = 0
    record_buffer = []  # Buffer to accumulate records between checkpoints
    checkpoint_interval = 1000
    
    with mp.Pool(processes=32) as pool:
        # Use imap for streaming results
        for index, processed_record in tqdm(
            pool.imap(process_record_with_index, records_to_process),
            total=len(records_to_process),
            desc="Processing records"
        ):
            # Update checkpoint
            processed_indices.add(index)
            
            # Add non-empty records to buffer
            if processed_record:
                record_buffer.append(processed_record)
                successful_count += 1

            # Save checkpoint and buffered records every checkpoint_interval processed records
            if len(processed_indices) % checkpoint_interval == 0:
                print(f"Saving {len(record_buffer)} records and checkpoint at {len(processed_indices)} processed records...")
                # Write all buffered records to file
                append_to_jsonl(record_buffer, output_file)
                record_buffer = []  # Clear buffer
                save_checkpoint(processed_indices, checkpoint_file)
    
    # Save any remaining buffered records and final checkpoint
    if record_buffer:
        print(f"Saving final {len(record_buffer)} records...")
        append_to_jsonl(record_buffer, output_file)

    # Final checkpoint save
    save_checkpoint(processed_indices, checkpoint_file)
    
    print(f"Processing complete! {successful_count} records saved to {output_file}")
    print(f"Total processed: {len(processed_indices)}/{total_records}")
    
    # Optionally convert to parquet as well
    if successful_count > 0:
        print("Converting to parquet format...")
        # Read the JSONL file and convert to parquet
        processed_data = []
        with jsonlines.open(output_file, 'r') as reader:
            for record in reader:
                processed_data.append(record)
        
        dataset = datasets.Dataset.from_list(processed_data)
        parquet_file = os.path.join(output_dir, args.output_filename.replace('.jsonl', '.parquet'))
        dataset.to_parquet(parquet_file)
        print(f"Parquet file saved: {parquet_file}")

if __name__ == "__main__":
    main()
