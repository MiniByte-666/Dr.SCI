# Utility script: split dataset by verification method (rule vs general)
import argparse
import os
import datasets
import jsonlines

def read_jsonl_data(path_and_name):
    """Read JSONL file and return list of records"""
    data = []
    with open(path_and_name, 'r', encoding="utf-8") as fd:
        for l in jsonlines.Reader(fd):
            data.append(l)
    return data

def split_by_verification(input_path, save=False):
    """
    Split dataset by verification method based on match_rule field
    match_rule=True -> rule verification
    match_rule=False -> general (model) verification
    """
    # Detect file format and load dataset
    print(f"Loading dataset from {input_path}...")
    file_ext = os.path.splitext(input_path)[1].lower()
    
    if file_ext == '.jsonl':
        print("Detected JSONL format, reading data...")
        data_list = read_jsonl_data(input_path)
        dataset = datasets.Dataset.from_list(data_list)
        print(f"Loaded {len(dataset)} records from JSONL")
    elif file_ext == '.parquet':
        dataset = datasets.load_dataset("parquet", data_files=input_path)["train"]
    else:
        raise ValueError(f"Unsupported file format: {file_ext}. Supported formats: .jsonl, .parquet")
    
    print(f"Original dataset size: {len(dataset)}")
    
    # Separate indices for rule and general verification
    rule_indices = []
    general_indices = []
    missing_match_rule = 0
    
    print("\nAnalyzing verification methods...")
    for i in range(len(dataset)):
        try:
            match_rule = dataset[i]['extra_info']['match_rule']
            
            if isinstance(match_rule, bool):
                if match_rule:
                    rule_indices.append(i)
                else:
                    general_indices.append(i)
            else:
                # Treat non-boolean as general verification
                general_indices.append(i)
                missing_match_rule += 1
        except (KeyError, TypeError):
            # If match_rule field is missing, treat as general verification
            general_indices.append(i)
            missing_match_rule += 1
    
    print(f"Rule verification samples: {len(rule_indices)} ({len(rule_indices)/len(dataset)*100:.2f}%)")
    print(f"General verification samples: {len(general_indices)} ({len(general_indices)/len(dataset)*100:.2f}%)")
    if missing_match_rule > 0:
        print(f"Samples with missing/invalid match_rule: {missing_match_rule}")
    
    # Create subsets
    print("\nCreating subsets...")
    rule_dataset = dataset.select(rule_indices)
    general_dataset = dataset.select(general_indices)
    
    # Generate output filenames
    input_dir = os.path.dirname(input_path)
    input_filename = os.path.basename(input_path)
    name_without_ext = os.path.splitext(input_filename)[0]
    
    # Always save as parquet
    rule_output = os.path.join(input_dir, f"{name_without_ext}_rule.parquet")
    general_output = os.path.join(input_dir, f"{name_without_ext}_general.parquet")
    
    # Save subsets only if --save is specified
    if save:
        print(f"\nSaving rule verification subset to {rule_output}...")
        rule_dataset.to_parquet(rule_output)
        print(f"Rule subset saved: {len(rule_dataset)} samples")
        
        print(f"\nSaving general verification subset to {general_output}...")
        general_dataset.to_parquet(general_output)
        print(f"General subset saved: {len(general_dataset)} samples")
    
    # Print statistics for each subset
    print("\n" + "="*60)
    print("RULE VERIFICATION SUBSET STATISTICS")
    print("="*60)
    print_subset_stats(rule_dataset, "rule")
    
    print("\n" + "="*60)
    print("GENERAL VERIFICATION SUBSET STATISTICS")
    print("="*60)
    print_subset_stats(general_dataset, "general")
    
    return rule_output, general_output, save

def print_subset_stats(dataset, verification_type):
    """Print statistics for a dataset subset"""
    print(f"Total samples: {len(dataset)}")
    
    # Analyze subject distribution
    subject_counts = {}
    missing_subject_count = 0
    
    for i in range(len(dataset)):
        try:
            subject = dataset[i]['extra_info']['subject']
            if subject in subject_counts:
                subject_counts[subject] += 1
            else:
                subject_counts[subject] = 1
        except (KeyError, TypeError):
            missing_subject_count += 1
    
    if subject_counts:
        print(f"\nSubject distribution:")
        for subject, count in sorted(subject_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = count / len(dataset) * 100
            print(f"  {subject}: {count} samples ({percentage:.2f}%)")
    
    if missing_subject_count > 0:
        print(f"  Missing subject info: {missing_subject_count} samples ({missing_subject_count/len(dataset)*100:.2f}%)")

def main():
    parser = argparse.ArgumentParser(description="Split dataset by verification method (rule vs general)")
    parser.add_argument("--input_path", required=True, help="Path to input parquet file")
    parser.add_argument("--save", action="store_true", help="Save split files to local (default: only print statistics)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_path):
        raise FileNotFoundError(f"Input file not found: {args.input_path}")
    
    rule_path, general_path, saved = split_by_verification(args.input_path, save=args.save)
    
    print("\n" + "="*60)
    print("SPLIT COMPLETE")
    print("="*60)
    if saved:
        print(f"Rule verification subset: {rule_path}")
        print(f"General verification subset: {general_path}")
    else:
        print("Statistics printed above. Use --save to save split files to local.")

if __name__ == "__main__":
    main()
