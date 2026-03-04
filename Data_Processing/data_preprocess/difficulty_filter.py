# Filters a parquet dataset by difficulty score threshold, keeping only samples with score below the specified threshold.
import argparse
import os
from datasets import load_dataset
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Filter parquet dataset by difficulty score threshold")
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to input parquet file"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save filtered parquet file"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        required=True,
        help="Difficulty score threshold (0.0 to 1.0). Keep data with score < threshold"
    )
    
    args = parser.parse_args()
    
    # Validate threshold
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError(f"Threshold must be between 0.0 and 1.0, got {args.threshold}")
    
    # Read parquet file
    print(f"Reading parquet file from {args.input_path}...")
    dataset = load_dataset('parquet', data_files=args.input_path)['train']
    print(f"Loaded {len(dataset)} rows")
    
    # Filter by difficulty score threshold
    print(f"Filtering by difficulty threshold < {args.threshold}...")
    indices = [i for i, sample in tqdm(enumerate(dataset), total=len(dataset), desc="Filtering samples") if sample['extra_info']['difficulty'] < args.threshold]
    dataset_filtered = dataset.select(indices)
    print(f"Filtered to {len(dataset_filtered)} rows")
    
    # Save filtered dataset
    print(f"Saving filtered data to {args.output_path}...")
    output_dir = os.path.dirname(args.output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")
    dataset_filtered.to_parquet(args.output_path)
    print("Done!")


if __name__ == "__main__":
    main()
