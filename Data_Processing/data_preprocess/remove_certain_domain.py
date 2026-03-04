# Utility script: remove certain domain from a dataset. 
import argparse
from pathlib import Path
from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description='Remove samples with a specific domain/subject from dataset')
    parser.add_argument('--input_path', type=str, required=True, 
                        help='Path to input parquet file')
    parser.add_argument('--domain', type=str, required=True,
                        help='Domain/subject value to remove (e.g., math)')
    parser.add_argument('--output_path', type=str, default=None,
                        help='Path to output parquet file (default: auto-generated)')
    args = parser.parse_args()
    
    # Load dataset
    input_path = Path(args.input_path)
    dataset = load_dataset('parquet', data_files=str(input_path), split='train')
    
    original_size = len(dataset)
    print(f"Original dataset size: {original_size}")
    
    # Filter out samples with the specified domain
    def should_keep(example):
        if 'extra_info' not in example:
            return True
        if not isinstance(example['extra_info'], dict):
            return True
        return example['extra_info'].get('subject') != args.domain
    
    filtered_dataset = dataset.filter(should_keep)
    
    filtered_size = len(filtered_dataset)
    removed_count = original_size - filtered_size
    print(f"Removed {removed_count} samples with domain '{args.domain}'")
    print(f"Filtered dataset size: {filtered_size}")
    
    # Generate output path if not specified
    if args.output_path:
        output_path = Path(args.output_path)
    else:
        output_path = input_path.parent / f"{input_path.stem}_no_{args.domain}{input_path.suffix}"
    
    # Save filtered dataset
    filtered_dataset.to_parquet(str(output_path))
    print(f"Filtered dataset saved to: {output_path}")


if __name__ == "__main__":
    main()
