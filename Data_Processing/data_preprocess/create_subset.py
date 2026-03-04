# Creates a random subset from a parquet dataset with reproducible seeding, analyzes subject distribution and match_rule statistics, and optionally saves the subset to disk.
import argparse
import os
import random
import datasets

def create_subset(input_path, size, seed,save=True):
    """
    Create a random subset from input parquet file with reproducible seeding
    """
    # Load the dataset
    print(f"Loading dataset from {input_path}...")
    dataset = datasets.load_dataset("parquet", data_files=input_path)["train"]
    
    # Analyze subject distribution
    print("\nAnalyzing subject distribution...")
    subject_counts = {}
    missing_subject_count = 0
    
    # Track match_rule statistics
    total_match_rule_true = 0
    total_match_rule_false = 0
    total_match_rule_missing = 0
    subject_match_rule = {}
    
    for i in range(len(dataset)):
        try:
            subject = dataset[i]['extra_info']['subject']
            match_rule = dataset[i]['extra_info']['match_rule']
            
            # Count subjects
            if subject in subject_counts:
                subject_counts[subject] += 1
            else:
                subject_counts[subject] = 1
                subject_match_rule[subject] = {'true': 0, 'false': 0, 'missing': 0}
            
            # Count match_rule per subject and total
            if isinstance(match_rule, bool):
                if match_rule:
                    total_match_rule_true += 1
                    subject_match_rule[subject]['true'] += 1
                else:
                    total_match_rule_false += 1
                    subject_match_rule[subject]['false'] += 1
            else:
                total_match_rule_missing += 1
                subject_match_rule[subject]['missing'] += 1
                
        except KeyError:
            # Handle missing subject or match_rule
            try:
                subject = dataset[i]['extra_info']['subject']
                if subject in subject_counts:
                    subject_counts[subject] += 1
                else:
                    subject_counts[subject] = 1
                    subject_match_rule[subject] = {'true': 0, 'false': 0, 'missing': 0}
                total_match_rule_missing += 1
                subject_match_rule[subject]['missing'] += 1
            except KeyError:
                missing_subject_count += 1
                total_match_rule_missing += 1
                continue
        except TypeError:
            missing_subject_count += 1
            total_match_rule_missing += 1
            continue
    
    print(f"Subject distribution in the dataset:")
    for subject, count in sorted(subject_counts.items()):
        percentage = count / len(dataset) * 100
        true_count = subject_match_rule[subject]['true']
        false_count = subject_match_rule[subject]['false']
        missing_count = subject_match_rule[subject]['missing']
        print(f"  {subject}: {count} samples ({percentage:.2f}%)")
        print(f"    match_rule True: {true_count} ({true_count/count*100:.1f}%)")
        print(f"    match_rule False: {false_count} ({false_count/count*100:.1f}%)")
        if missing_count > 0:
            print(f"    match_rule Missing: {missing_count} ({missing_count/count*100:.1f}%)")
    
    if missing_subject_count > 0:
        print(f"  Missing subject info: {missing_subject_count} samples ({missing_subject_count/len(dataset)*100:.2f}%)")
    
    print(f"Total subjects found: {len(subject_counts)}")
    
    print(f"\nOverall match_rule distribution:")
    print(f"  match_rule True: {total_match_rule_true} samples ({total_match_rule_true/len(dataset)*100:.2f}%)")
    print(f"  match_rule False: {total_match_rule_false} samples ({total_match_rule_false/len(dataset)*100:.2f}%)")
    if total_match_rule_missing > 0:
        print(f"  match_rule Missing: {total_match_rule_missing} samples ({total_match_rule_missing/len(dataset)*100:.2f}%)")
    
    
    # Check for mismatched ground truth and reference answers
    mismatched_count = 0
    for i in range(len(dataset)):
        try:
            ground_truth = dataset[i]['reward_model']['ground_truth']
            reference_answer = dataset[i]['extra_info']['reference_answer']
            if ground_truth != reference_answer:
                mismatched_count += 1
        except (KeyError, TypeError):
            # Skip if keys don't exist or data structure is unexpected
            continue

    print(f"Number of samples where ground_truth != reference_answer: {mismatched_count}")
    if mismatched_count > 0:
        print(f"Mismatch rate: {mismatched_count/len(dataset)*100:.2f}%")
    total_size = len(dataset)
    print(f"Original dataset size: {total_size}")
    
    if size >= total_size:
        print(f"Requested size ({size}) >= dataset size ({total_size}), returning full dataset")
        subset_dataset = dataset
    else:
        # Set seed for reproducibility
        random.seed(seed)
        
        # Create random indices
        indices = list(range(total_size))
        random.shuffle(indices)
        selected_indices = sorted(indices[:size])
        
        # Select subset
        print(f"Selecting {size} samples with seed {seed}...")
        subset_dataset = dataset.select(selected_indices)
    
    # Generate output filename
    input_dir = os.path.dirname(input_path)
    input_filename = os.path.basename(input_path)
    name_without_ext = os.path.splitext(input_filename)[0]
    
    output_filename = f"{name_without_ext}_subset_{size/1000}k_seed_{seed}.parquet"
    output_path = os.path.join(input_dir, output_filename)
    
    # Save subset
    if save:
        print(f"Saving subset to {output_path}...")
        subset_dataset.to_parquet(output_path)

    print(f"Successfully created subset with {len(subset_dataset)} samples")
    print(f"Saved to: {output_path}")
    # Print an example from the subset
    # if len(subset_dataset) > 0:
    #     print(f"\nExample data from subset:")
    #     print(subset_dataset[0])
    #     # Print a random sample from the subset
    #     random_idx = random.randint(1, len(subset_dataset) - 1)
    #     print(f"\nRandom sample (index {random_idx}) from subset:")
    #     print(subset_dataset[random_idx])
    
    return output_path

def main():
    parser = argparse.ArgumentParser(description="Create reproducible random subset from parquet dataset")
    parser.add_argument("--input_path", required=True, help="Path to input parquet file")
    parser.add_argument("--size", type=int, required=True, help="Size of subset to create")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--save", action="store_true", help="Flag to save the subset to disk")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_path):
        raise FileNotFoundError(f"Input file not found: {args.input_path}")
    
    if args.size <= 0:
        raise ValueError("Size must be positive")
    
    create_subset(
        input_path=args.input_path,
        size=args.size,
        seed=args.seed,
        save=args.save
    )

if __name__ == "__main__":
    main()
