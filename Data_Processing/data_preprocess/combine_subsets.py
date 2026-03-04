# Combines multiple parquet files into a single dataset, with options for output format and statistics.
import os
import argparse
import datasets
from tqdm import tqdm
import glob

def main():
    parser = argparse.ArgumentParser(description="Combine multiple parquet files into a single dataset")
    parser.add_argument("--input_files", nargs="+", required=True, help="List of input parquet files to combine")
    parser.add_argument("--input_pattern", type=str, help="Glob pattern to match input files (alternative to --input_files)")
    parser.add_argument("--output_dir", required=True, help="Directory to save combined dataset")
    parser.add_argument("--output_filename", default="combined_dataset.parquet", help="Output filename")
    parser.add_argument("--save_format", choices=["parquet", "jsonl"], default="parquet", help="Output format")
    
    args = parser.parse_args()
    
    # Determine input files
    if args.input_pattern:
        input_files = glob.glob(args.input_pattern)
        if not input_files:
            raise ValueError(f"No files found matching pattern: {args.input_pattern}")
    else:
        input_files = args.input_files
    
    # Validate input files exist
    for file_path in input_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Input file not found: {file_path}")
    
    print(f"Found {len(input_files)} files to combine:")
    for file_path in input_files:
        print(f"  - {file_path}")
    
    # Create output directory
    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Load and combine datasets
    print("Loading datasets...")
    all_data = []
    
    for file_path in tqdm(input_files, desc="Loading files"):
        try:
            # Load parquet file
            dataset = datasets.load_dataset("parquet", data_files=file_path)["train"]
            
            # Convert to list and extend
            data_list = dataset.to_list()
            all_data.extend(data_list)
            
            print(f"Loaded {len(data_list)} records from {file_path}")
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue
    
    if not all_data:
        raise ValueError("No data loaded from input files")
    
    print(f"Total records combined: {len(all_data)}")
    
    # Create combined dataset
    print("Creating combined dataset...")
    combined_dataset = datasets.Dataset.from_list(all_data)
    
    # Save combined dataset
    output_path = os.path.join(output_dir, args.output_filename)
    
    if args.save_format == "parquet":
        print(f"Saving combined dataset to {output_path}")
        combined_dataset.to_parquet(output_path)
    elif args.save_format == "jsonl":
        output_path = output_path.replace('.parquet', '.jsonl')
        print(f"Saving combined dataset to {output_path}")
        combined_dataset.to_json(output_path)
    
    print(f"Successfully combined {len(input_files)} files into {output_path}")
    print(f"Final dataset contains {len(combined_dataset)} records")
    
    # Print some statistics
    if len(combined_dataset) > 0:
        print("\nDataset statistics:")
        
        # Check if 'extra_info' and 'subject' exist
        sample = combined_dataset[0]
        if 'extra_info' in sample and 'subject' in sample['extra_info']:
            subjects = [record['extra_info']['subject'] for record in combined_dataset]
            subject_counts = {}
            for subject in subjects:
                subject_counts[subject] = subject_counts.get(subject, 0) + 1
            
            print("Subject distribution:")
            for subject, count in sorted(subject_counts.items()):
                percentage = count / len(combined_dataset) * 100
                print(f"  {subject}: {count} records ({percentage:.2f}%)")

if __name__ == "__main__":
    main()
