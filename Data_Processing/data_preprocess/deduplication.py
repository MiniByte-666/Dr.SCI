# Deduplicates a dataset.
import argparse
import datasets
from tqdm import tqdm
from collections import defaultdict, Counter
import jsonlines
import os

def normalize_question(question):
    """Normalize question by removing extra spaces and newlines"""
    return ' '.join(question.split())

def get_answer_from_record(record):
    """Extract answer from record, prioritizing ground_truth"""
    try:
        return record['reward_model']['ground_truth']
    except (KeyError, TypeError):
        try:
            return record['extra_info']['reference_answer']
        except (KeyError, TypeError):
            return ""

def deduplicate_strategy_1(grouped_records):
    """
    Strategy 1: For samples with same question, discard all if answers don't match, keep one if they match
    Returns: list of records to keep
    """
    result = []
    
    for question, records in tqdm(grouped_records.items(), desc="Deduplication Strategy 1"):
        if len(records) == 1:
            # Single record, keep it
            result.append(records[0])
            continue
        
        # Get all answers for this question
        answers = [get_answer_from_record(record) for record in records]
        
        # Check if all answers are the same
        unique_answers = set(answers)
        if len(unique_answers) == 1:
            # All answers match, keep only the first record
            result.append(records[0])
        else:
            # Answers don't match, discard all
            continue
    
    return result

def deduplicate_strategy_2(grouped_records):
    """
    Strategy 2: For samples with same question, keep one with majority answer; if no majority, keep one with shortest answer
    Returns: list of records to keep
    """
    result = []
    
    for question, records in tqdm(grouped_records.items(), desc="Deduplication Strategy 2"):
        if len(records) == 1:
            # Single record, keep it
            result.append(records[0])
            continue
        
        # Group records by answer
        answer_to_records = defaultdict(list)
        for record in records:
            answer = get_answer_from_record(record)
            answer_to_records[answer].append(record)
        
        # Find majority answer
        answer_counts = Counter(get_answer_from_record(record) for record in records)
        most_common = answer_counts.most_common()
        
        if len(most_common) == 1 or most_common[0][1] > most_common[1][1]:
            # Clear majority exists, keep one record with majority answer
            majority_answer = most_common[0][0]
            result.append(answer_to_records[majority_answer][0])
        else:
            # No clear majority, find shortest answer and keep one record with it
            shortest_answer = min(answer_to_records.keys(), key=len)
            result.append(answer_to_records[shortest_answer][0])
    
    return result

def main():
    parser = argparse.ArgumentParser(description="Deduplicate dataset based on question matching")
    parser.add_argument("--input_path", required=True, help="Path to input parquet file")
    parser.add_argument("--output_dir", required=True, help="Directory to save deduplicated results")
    parser.add_argument("--output_prefix", default="deduplicated", help="Prefix for output filenames")
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input_path):
        raise FileNotFoundError(f"Input file not found: {args.input_path}")
    
    # Create output directory
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset
    print(f"Loading dataset from {args.input_path}...")
    dataset = datasets.load_dataset("parquet", data_files=args.input_path)["train"]
    print(f"Loaded {len(dataset)} records")
    
    # Group records by normalized question
    print("Grouping records by question...")
    question_groups = defaultdict(list)
    
    for i, record in enumerate(tqdm(dataset, desc="Processing records")):
        try:
            # Extract question from prompt
            question = record['prompt'][0]['content'] if record['prompt'] else ""
            normalized_question = normalize_question(question)
            question_groups[normalized_question].append(record)
        except (KeyError, IndexError, TypeError) as e:
            print(f"Warning: Could not extract question from record {i}: {e}")
            continue
    
    print(f"Found {len(question_groups)} unique questions")
    
    # Calculate statistics
    duplicate_questions = {q: records for q, records in question_groups.items() if len(records) > 1}
    print(f"Questions with duplicates: {len(duplicate_questions)}")
    
    total_duplicates = sum(len(records) for records in duplicate_questions.values())
    unique_questions = len(question_groups) - len(duplicate_questions)
    print(f"Total duplicate records: {total_duplicates}")
    print(f"Unique questions: {unique_questions}")
    
    # Strategy 1: Discard all if answers don't match
    print("\nApplying Strategy 1: Discard all if answers don't match")
    strategy1_records = deduplicate_strategy_1(question_groups)
    print(f"Strategy 1 result: {len(strategy1_records)} records retained")
    
    
    # Save results
    output_name_base = os.path.splitext(os.path.basename(args.input_path))[0]
    
    # Save Strategy 1 results
    strategy1_output = os.path.join(output_dir, f"{args.output_prefix}_{output_name_base}.parquet")
    print(f"Saving Strategy 1 results to {strategy1_output}")
    strategy1_dataset = datasets.Dataset.from_list(strategy1_records)
    strategy1_dataset.to_parquet(strategy1_output)
    
    
    # Save statistics
    stats_output = os.path.join(output_dir, f"{args.output_prefix}_stats_{output_name_base}.json")
    stats = {
        "original_records": len(dataset),
        "unique_questions": len(question_groups),
        "questions_with_duplicates": len(duplicate_questions),
        "total_duplicate_records": total_duplicates,
        "records_retained": len(strategy1_records),
        "reduction_rate": (len(dataset) - len(strategy1_records)) / len(dataset),
    }
    
    import json
    with open(stats_output, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"\nDeduplication complete!")
    print(f"Original: {len(dataset)} records")
    print(f"Strategy 1: {len(strategy1_records)} records ({len(strategy1_records)/len(dataset)*100:.2f}% retained)")
    print(f"Strategy 2: {len(strategy2_records)} records ({len(strategy2_records)/len(dataset)*100:.2f}% retained)")
    print(f"Statistics saved to: {stats_output}")

if __name__ == "__main__":
    main()
