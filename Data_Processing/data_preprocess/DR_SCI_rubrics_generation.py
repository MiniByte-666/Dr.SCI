# This script generates rubrics for open-ended samples in Dr. SCI dataset.
RUBRIC_GENERATION_PROMPT_TEMPLATE='''You are an expert rubric writer for science questions in the domains of Biology, Physics, and Chemistry. Your job is to generate a self-contained set of evaluation criteria (“rubrics”) for judging how good a response is to a given question in one of these domains. Rubrics can cover aspects such as factual correctness, depth of reasoning, clarity, completeness, style, helpfulness, and common pitfalls. Each rubric item must be fully self-contained so that non-expert readers need not consult any external information.

\\textbf{{Inputs:}}
\\begin{{itemize}}
  \\item \\texttt{{question}}: {Question}
  \\item \\texttt{{reference_answer}}: {Reference_Answer}
\\end{{itemize}}

\\textbf{{Total items:}}
\\begin{{itemize}}
  \\item Choose 7-20 rubric items based on question complexity.
\\end{{itemize}}

Each rubric item must include exactly three keys:
\\begin{{enumerate}}
  \\item \\textbf{{title}} (2-4 words)
  \\item \\textbf{{description}}: One sentence beginning with its category prefix, explicitly stating what to look for. For example:
    \\begin{{itemize}}
      \\item Essential Criteria: States that in the described closed system, the total mechanical energy (kinetic plus potential) before the event equals the total mechanical energy after the event.
      \\item Important Criteria: Breaks down numerical energy values for each stage, demonstrating that initial kinetic energy plus initial potential energy equals final kinetic energy plus final potential energy.
      \\item Optional Criteria: Provides a concrete example, such as a pendulum converting between kinetic and potential energy, to illustrate how energy shifts within the system.
      \\item Pitfall Criteria: Does not mention that frictional or air-resistance losses are assumed negligible when applying conservation of mechanical energy.
    \\end{{itemize}}
  \\item \\textbf{{weight}}: For Essential/Important/Optional, use 1-5 (5 = most important); for Pitfall, use -1 or -2.
\\end{{enumerate}}

\\textbf{{Category guidance:}}
\\begin{{itemize}}
  \\item Essential: Critical facts or safety checks; omission invalidates the response.
  \\item Important: Key reasoning or completeness; strongly affects quality.
  \\item Optional: Nice-to-have style or extra depth.
  \\item Pitfall: Common mistakes or omissions; highlight things often missed.
\\end{{itemize}}

\\textbf{{Format notes:}}
\\begin{{itemize}}
  \\item When referring to answer choices, explicitly say “Identifies (A)”, “Identifies (B)”, etc.
  \\item If a clear conclusion is required (e.g. “The final answer is (B)”), include an Essential Criteria for it.
  \\item If reasoning should precede the final answer, include an Important Criteria to that effect.
  \\item If brevity is valued, include an Optional Criteria about conciseness.
\\end{{itemize}}

\\textbf{{Output:}}  
Provide a JSON array of rubric objects. Each object must contain exactly three keys-title, description, and weight. Do not copy large blocks of the question or reference_answer into the text. Each description must begin with its category prefix, and no extra keys are allowed.

Now, given the question and reference_answer, generate the rubric as described. The reference answer is an ideal response but not necessarily exhaustive; use it only as guidance.'''



import os
import jsonlines
import re
import argparse
import datasets
from tqdm import tqdm
import multiprocessing as mp
import time
import json
import pickle

# Initialize OpenAI client
from openai import OpenAI
client = OpenAI()  # This will use the default Azure AD authentication flow
deployment_name = 'o3_2025-04-16'  # Using o3 model for rubric generation


# Constants
NUM_PROCESSES=50 # adjust based on your system and API rate limits

def retry_openai_call(func, *args, **kwargs):
    """Retry OpenAI API calls with exponential backoff for timeout and rate limit errors"""
    timeout = 10
    max_timeout = 60
    while True:
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if timeout > max_timeout:
                print(f"Max retries exceeded: {e}", flush=True)
                raise
            print(f"Retrying after {timeout}s due to: {e}", flush=True)
            time.sleep(timeout)
            timeout = min(timeout + 10, max_timeout)

def generate_rubric(question, reference_answer):
    """Generate rubric using o3 model"""
    try:
        def api_call():
            prompt = RUBRIC_GENERATION_PROMPT_TEMPLATE.format(
                Question=question,
                Reference_Answer=reference_answer
            )
            return client.chat.completions.create(
                model=deployment_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=1,
                max_completion_tokens=4000
            )
        
        response = retry_openai_call(api_call)
        content = response.choices[0].message.content.strip()
        
        # Extract JSON from response (handle markdown code blocks)
        json_match = re.search(r'```json\s*([\s\S]*?)\s*```', content)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find JSON array directly
            json_match = re.search(r'\[\s*\{[\s\S]*\}\s*\]', content)
            if json_match:
                json_str = json_match.group(0)
            else:
                json_str = content
        
        # Parse JSON
        rubrics = json.loads(json_str)
        
        # Validate rubric format
        if not isinstance(rubrics, list):
            raise ValueError("Rubrics must be a list")
        
        for rubric in rubrics:
            if not isinstance(rubric, dict):
                raise ValueError("Each rubric must be a dict")
            if set(rubric.keys()) != {'title', 'description', 'weight'}:
                raise ValueError(f"Rubric must have exactly 'title', 'description', and 'weight' keys. Got: {rubric.keys()}")
            if not isinstance(rubric['weight'], (int, float)):
                raise ValueError(f"Weight must be numeric, got: {type(rubric['weight'])}")
        
        return rubrics
    
    except Exception as e:
        print(f"Error generating rubric: {e}", flush=True)
        return None

def process_record_with_rubric(args):
    """Process record and generate rubric if match_rule is False"""
    index, record = args
    
    try:
        # Check if this record needs rubric generation
        match_rule = record['extra_info']['match_rule']
        
        if match_rule:
            # Skip records with rule-based verification
            # return index, None
            pass
        
        # Generate rubric for model-verified records
        question = record['extra_info']['question']
        reference_answer = record['extra_info']['reference_answer']
        
        rubrics = generate_rubric(question, reference_answer)
        
        if rubrics is None:
            print(f"Failed to generate rubric for record {index}", flush=True)
            return index, None
        
        # Add rubric to reward_model
        record_copy = record.copy()
        record_copy['reward_model'] = record['reward_model'].copy()
        record_copy['reward_model']['rubric'] = rubrics
        
        return index, record_copy
    
    except Exception as e:
        print(f"Error processing record {index}: {e}", flush=True)
        return index, None

def save_checkpoint(processed_indices, checkpoint_file):
    """Save processed record indices to checkpoint file (merging with existing)"""
    # Load existing checkpoint if it exists
    existing_indices = load_checkpoint(checkpoint_file)
    # Merge with new indices
    merged_indices = existing_indices.union(processed_indices)
    
    # Use atomic write
    temp_write_file = checkpoint_file + ".tmp"
    with open(temp_write_file, 'wb') as f:
        pickle.dump(merged_indices, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_write_file, checkpoint_file)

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

def save_processed_records_to_temp(processed_records, temp_file):
    """Save successfully processed records to temporary file (merging with existing)"""
    # Load existing processed records if they exist
    existing_records = load_processed_records_from_temp(temp_file)
    # Merge with new records (new records take precedence if there are duplicates)
    existing_records.update(processed_records)
    
    # Use atomic write: write to temp file, then rename
    temp_write_file = temp_file + ".tmp"
    with open(temp_write_file, 'wb') as f:
        pickle.dump(existing_records, f)
        f.flush()
        os.fsync(f.fileno())  # Ensure data is written to disk
    os.replace(temp_write_file, temp_file)  # Atomic rename

def load_processed_records_from_temp(temp_file):
    """Load successfully processed records from temporary file"""
    if os.path.exists(temp_file):
        try:
            with open(temp_file, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Warning: Could not load temporary processed records file dur to {e}")
            return {}
    return {}

def main():
    parser = argparse.ArgumentParser(description="Generate rubrics for model-verified samples")
    parser.add_argument("--input_path", required=True, help="Path to input parquet file")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if available")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_path):
        raise FileNotFoundError(f"Input file not found: {args.input_path}")
    
    # Setup output paths
    input_dir = os.path.dirname(args.input_path)
    input_filename = os.path.basename(args.input_path)
    name_without_ext = os.path.splitext(input_filename)[0]
    
    output_file = os.path.join(input_dir, f"{name_without_ext}_with_rubrics.parquet")
    checkpoint_file = os.path.join(input_dir, f"{name_without_ext}_rubric_ckpt.pkl")
    temp_records_file = os.path.join(input_dir, f"{name_without_ext}_rubric_temp.pkl")
    
    # Load dataset
    print(f"Loading dataset from {args.input_path}...")
    dataset = datasets.load_dataset("parquet", data_files=args.input_path)["train"]
    total_records = len(dataset)
    print(f"Total records: {total_records}")
    
    # Count records that need processing
    needs_processing = []
    for i in range(total_records):
        try:
            if not dataset[i]['extra_info']['match_rule']:
                needs_processing.append(i)
            else:
                needs_processing.append(i)
        except (KeyError, TypeError):
            pass
    
    print(f"Records needing rubric generation (match_rule=False): {len(needs_processing)}")
    
    # Load checkpoint and previously processed records
    if args.resume:
        processed_indices = load_checkpoint(checkpoint_file)
        processed_records = load_processed_records_from_temp(temp_records_file)
        print(f"Resuming: {len(processed_indices)} records already successfully processed")
    else:
        processed_indices = set()
        processed_records = {}
        print("Starting fresh processing")
        # Clear checkpoint and temp files if starting fresh
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
        if os.path.exists(temp_records_file):
            os.remove(temp_records_file)
    
    # Prepare records to process (only those not successfully processed)
    records_to_process = []
    for i in needs_processing:
        if i not in processed_indices:
            records_to_process.append((i, dataset[i]))
    
    if not records_to_process:
        print("All records already processed!")
        if os.path.exists(output_file):
            print(f"Output file already exists: {output_file}")
            return
    
    print(f"Processing {len(records_to_process)} remaining records...")
    
    # Process records with rubric generation
    checkpoint_interval = 1000
    records_processed_this_run = 0
    
    with mp.Pool(processes=NUM_PROCESSES) as pool:  # Use fewer processes for API calls
        for index, processed_record in tqdm(
            pool.imap(process_record_with_rubric, records_to_process),
            total=len(records_to_process),
            desc="Generating rubrics"
        ):
            # Only mark as processed if successful
            if processed_record is not None:
                processed_indices.add(index)
                processed_records[index] = processed_record
                records_processed_this_run += 1
            else:
                # Failed records are NOT added to processed_indices
                # They will be retried on next run
                print(f"\nRecord {index} failed, will retry on next run", flush=True)
            
            # Save checkpoint periodically (only successful records)
            if records_processed_this_run > 0 and records_processed_this_run % checkpoint_interval == 0:
                print(f"\nSaving checkpoint: {len(processed_indices)} successfully processed records...", flush=True)
                save_checkpoint(processed_indices, checkpoint_file)
                save_processed_records_to_temp(processed_records, temp_records_file)
    
    # Final checkpoint save
    print(f"\nSaving final checkpoint...", flush=True)
    save_checkpoint(processed_indices, checkpoint_file)
    save_processed_records_to_temp(processed_records, temp_records_file)
    
    # Build final dataset with rubrics
    print(f"\nBuilding final dataset with {len(processed_records)} rubric-enhanced records...")
    final_data = []
    
    for i in range(total_records):
        if i in processed_records:
            # Use the version with rubrics
            final_data.append(processed_records[i])
        else:
            # Use original record (either match_rule=True or failed to process)
            final_data.append(dataset[i])
    
    # Save final dataset
    print(f"Saving final dataset to {output_file}...")
    final_dataset = datasets.Dataset.from_list(final_data)
    final_dataset.to_parquet(output_file)
    
    print(f"\nProcessing complete!")
    print(f"Total records: {len(final_dataset)}")
    print(f"Records with rubrics: {len(processed_records)}")
    print(f"Records that need retry: {len(needs_processing) - len(processed_records)}")
    print(f"Output saved to: {output_file}")
    
    # Clean up temp file after successful completion
    if len(processed_records) == len(needs_processing):
        print("\nAll records successfully processed, cleaning up temporary files...")
        if os.path.exists(temp_records_file):
            os.remove(temp_records_file)
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)

if __name__ == "__main__":
    main()
