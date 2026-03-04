# This script processes the WebInstruct-verified dataset to Dr. SCI's format.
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

SUBJECTS=['math', 'physics', 'chemistry', 'biology', 'cs', 'medicine', 'economics', 'science']

# Initialize OpenAI client
# Required packages, and your api key.
client = OpenAI()  
deployment_name = 'gpt-4o'  # Using gpt-4o 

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
            gt = extract_answer_choice(orig["question"], orig["answer"])
        else: 
            can_rule_verify = can_rule_verify_answer(orig["answer"], subject)
        
        match_rule = can_rule_verify
        verification_method = "rule" if can_rule_verify else "model"
        ground_truth = gt if gt is not None else orig["answer"]
        
    else:
        is_mc = is_multiple_choice(orig["question"])
        if is_mc:
            match_rule = True
            verification_method = "rule" 
            # Determine ground truth
            ground_truth = orig["answer"]
            ground_truth = extract_answer_choice(orig["question"], orig["answer"])
        else:
            can_rule_verify = can_rule_verify_answer(orig["answer"], subject)
            match_rule = can_rule_verify
            verification_method = "rule" if can_rule_verify else "model"
            ground_truth = orig["answer"]
    
    # for data whose ground_truth is '', use \boxed{ans} to match the original response, if not matched, we discard the data by returning and empty dict
    if ground_truth.strip() == '':
        return {}
        ground_truth=ground_truth_extracted
        match_rule=False
        verification_method="model"

    extra_info = {
        "question": orig.get("question"),
        "reference_answer": orig["answer"],
        "subject": subject,
        "match_rule": match_rule,
        "verification_method": verification_method,
        "from":"WebInstruct-Verified"
    }

    return {
        "data_source": 'Dr. SCI',
        "prompt": [{"role": "user", "content": QUERY_TEMPLATE_BOXED.format(subject=subject, Question=orig["question"])}],
        "ability": subject,
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": extra_info,
    }

def main():
    parser = argparse.ArgumentParser(description="Process RaR-Science dataset for VERL format")
    parser.add_argument("--input_path", required=True, help="Path to input webinstruct verified dataset")
    parser.add_argument("--output_dir", required=True, help="Directory to save output parquet file")
    parser.add_argument("--output_filename", default="RaR_science_processed.parquet", help="Output parquet filename")
    
    args = parser.parse_args()
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Load data and process
    
    # Read all lines first
    # Login using e.g. `huggingface-cli login` to access this dataset
    ds = datasets.load_dataset(args.input_path)
    all_records=ds['train']

    # Process in parallel using 4 processes
    with mp.Pool(processes=4) as pool:
        processed_data = list(tqdm(
            pool.imap(process_record, all_records),
            total=len(all_records),
            desc="Processing records"
        ))
    # Filter out empty dicts
    processed_data = [rec for rec in processed_data if rec]
    # Convert to HuggingFace dataset and save as parquet
    dataset = datasets.Dataset.from_list(processed_data)
    output_filename = args.output_filename
    dataset.to_parquet(os.path.join(output_dir, output_filename))

if __name__ == "__main__":
    main()
