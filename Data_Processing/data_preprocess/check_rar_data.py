import os
import datasets
import argparse

def check_rubric(rubric):
    if not isinstance(rubric, dict):
        return False
    if 'description' not in rubric or 'title' not in rubric or 'weight' not in rubric:
        return False
    if not isinstance(rubric['description'], str) :
        return False
    if not isinstance(rubric['title'], str):
        return False
    if not isinstance(rubric['weight'], (int, float)):
        return False
    return True

def check_sample(sample):
    reward_model=sample.get("reward_model", None)
    if reward_model is None:
        return False
    if not isinstance(reward_model, dict):
        return False
    rubric=reward_model.get("rubric", None)
    if rubric is None:
        return False
    if not isinstance(rubric, list):
        return False
    for item in rubric:
        if not check_rubric(item):
            return False
    return True

def filter_invalid_samples(dataset):
    valid_indices = []
    for idx, sample in enumerate(dataset):
        if check_sample(sample):
            valid_indices.append(idx)
    return valid_indices


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Split dataset by verification method (rule vs general)")
    parser.add_argument("--input_path", required=True, help="Path to input parquet file")
    parser.add_argument("--output_path", required=True, help="Path to output parquet file")
    parser.add_argument("--save", action="store_true", help="Save filtered file to local (default: only print statistics)")
    
    args = parser.parse_args()
    ds=datasets.load_dataset('parquet',data_files=args.input_path)
    
    # Get valid indices from the dataset
    valid_indices = filter_invalid_samples(ds['train'])
    
    # Filter dataset to keep only valid samples
    filtered_ds = ds['train'].select(valid_indices)
    
    # Save to new parquet file
    if args.save:
        filtered_ds.to_parquet(args.output_path)
        print(f"Filtered dataset: {len(filtered_ds)} valid samples out of {len(ds['train'])} total samples")
        print(f"Saved to {args.output_path}")
    else:
        print(f"Filtered dataset: {len(filtered_ds)} valid samples out of {len(ds['train'])} total samples")
        print("Not saved to file (use --save to save the filtered dataset)")
