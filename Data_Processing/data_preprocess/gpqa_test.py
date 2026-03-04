# This script processes the GPQA dataset for the verl format.
import argparse
import json
import os
import datasets
from tqdm import tqdm

QUERY_TEMPLATE_MULTICHOICE_BOXED = """
Solve the following multiple choice question step by step. The last line of your response should be of the following format: 'The final answer is: $\\boxed{{$ANSWER}}$' (without quotes) where $ANSWER is one of A, B, C, or D.

{Question}
""".strip()

def process_gpqa_diamond(output_dir, subset="gpqa_diamond", replicate_times=10):
    """
    Process GPQA dataset for verl format with replication for avg@10 evaluation
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the GPQA dataset
    print(f"Loading GPQA dataset ({subset}) from huggingface...", flush=True)
    dataset = datasets.load_dataset("Idavidrein/gpqa", subset)
    
    # Only train split contains data
    test_dataset = dataset["train"]
    
    processed_data = []
    
    # Process each problem
    for idx, example in enumerate(tqdm(test_dataset, desc=f"Processing GPQA {subset} problems")):
        question = example["Question"].strip()
        correct_answer = example["Correct Answer"]
        incorrect_answers = [example["Incorrect Answer 1"], example["Incorrect Answer 2"], example["Incorrect Answer 3"]]
        
        # Format the multiple choice question
        choices = [correct_answer] + incorrect_answers
        
        # Shuffle to randomize answer position, but keep track of correct answer
        import random
        random.seed(42 + idx)  # Deterministic shuffle
        random.shuffle(choices)
        choice_labels = ["A", "B", "C", "D"]
        labeled_choices = list(zip(choice_labels, choices))
        
        # Find the correct answer label after shuffling
        correct_label = None
        for label, choice in labeled_choices:
            if choice == correct_answer:
                correct_label = label
                break
        
        # Format the question with choices
        choices_text = "\n".join([f"{label}) {choice.strip()}" for label, choice in labeled_choices])
        prompt_content = f"{question}\n\n{choices_text}"
        prompt_content=QUERY_TEMPLATE_MULTICHOICE_BOXED.format(Question=prompt_content)
        
        base_record = {
            "data_source": f"GPQA_{subset}",
            "prompt": [{"role": "user", "content": prompt_content}],
            "ability": "science",
            "reward_model": {"style": "rule", "ground_truth": correct_label},
            "extra_info": {
                "original_index": idx,
                "problem": question,  # Changed from "question" to "problem"
                "answer": correct_answer,  # Changed from "correct_answer" to "answer"
                
                "split": "test"
            }
        }
        
        # Replicate the problem for avg@10 evaluation
        for rep_idx in range(replicate_times):
            record = base_record.copy()
            record["extra_info"] = base_record["extra_info"].copy()
            record["extra_info"]["replica_index"] = rep_idx
            record["extra_info"]["unique_id"] = f"{idx}_{rep_idx}"
            processed_data.append(record)
    
    # Convert to HuggingFace dataset and save
    dataset = datasets.Dataset.from_list(processed_data)
    dataset.to_parquet(os.path.join(output_dir, f"{subset}_test.parquet"))
    
    print(f"Processed {len(test_dataset)} GPQA {subset} problems into {len(processed_data)} records")
    print(f"Dataset saved to {output_dir}/{subset}_test.parquet")
    print(f"For avg@{replicate_times} evaluation: accuracy on this dataset = avg@{replicate_times}")

def main():
    parser = argparse.ArgumentParser(description="Process GPQA dataset for VERL format")
    parser.add_argument("--output_dir", required=True, help="Directory to save processed dataset")
    parser.add_argument("--subset", default="gpqa_diamond", choices=["gpqa_diamond", "gpqa_main", "gpqa_extended"], 
                        help="GPQA subset to process")
    parser.add_argument("--replicate_times", type=int, default=10, help="Number of replications for avg@N evaluation")
    
    args = parser.parse_args()
    
    process_gpqa_diamond(
        output_dir=os.path.expanduser(args.output_dir),
        subset=args.subset,
        replicate_times=args.replicate_times
    )

if __name__ == "__main__":
    main()
