# This script converts a JSONL file to Parquet format, processing each sample to fit a specific schema for use in a dataset.
import os
import sys
from pathlib import Path
from datasets import Dataset
import jsonlines

def read_jsonl_data(path_and_name):
    data = []
    with open(path_and_name, 'r', encoding="utf-8") as fd:
        for l in jsonlines.Reader(fd):
            data.append(l)
    return data
def process_sample(sample):

    extra_info = {
        "question": sample['question'],
        "reference_answer": sample['reference_answer'],
        "subject": sample['subject'],
        "match_rule": sample['match_rule'],
        "verification_method": sample['verification_method'],
        "from":sample['from'],
        "difficulty":sample['score'], 
    }

    return {
        "data_source": 'Dr. SCI',
        "prompt": sample['messages'],
        "ability": sample['subject'],
        "reward_model": {"style": "rule", "ground_truth": sample['reference_answer']},
        "extra_info": extra_info,
    }



def convert_jsonl_to_parquet(input_path,output_path):
    """Convert JSONL file to Parquet format."""
    input_path = input_path
    
    if not os.path.isfile(input_path):
        print(f"Error: File {input_path} not found")
        sys.exit(1)
    
    # Read JSONL file
    data = read_jsonl_data(input_path)
    
    # Convert to dataset and save as parquet
    dataset = Dataset.from_list([process_sample(sample) for sample in data])
    
    dataset.to_parquet(str(output_path))
    print(f"Successfully saved to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python jsonl_to_parquet.py <input_jsonl_path> <output_parquet_path>")
        sys.exit(1)
    
    convert_jsonl_to_parquet(sys.argv[1],sys.argv[2])