# This script creates GPQA-General dataset by converting multiple-choice questions into open-ended questions, classifies them based on answer criteria, and prepares them for evaluation in a specific format.
import argparse
import json
import os
import datasets
from tqdm import tqdm

QUERY_TEMPLATE_BOXED = """
Solve the following science problem step by step. The last line of your response should be of the form: 'The final answer is: $\\boxed{{$ANSWER}}$' (without quotes) where $ANSWER is your answer.

{Question}
""".strip()

# Initialize OpenAI client
# Required package openai, and your key
from openai import OpenAI
client=OpenAI()  # Make sure to set OPENAI_API_KEY in your environment
deployment_name = "gpt-4o"  # Use gpt-4o for question rewriting and classification tasks


def change_question_type(question):
    """
    Convert a multiple-choice question stem into an open-ended question format.
    """
    system_prompt = """You are a helpful assistant that rewrites multiple-choice science questions into open-ended questions.

Your task:
1. Remove any references to "which of the following" or similar phrases that indicate multiple choices
2. Convert the question into a direct, open-ended format asking "what", "how", "why", etc.
3. Keep all the factual content, context, and scientific details unchanged
4. Maintain the same difficulty level and scope
5. Output ONLY the rewritten question, without any explanations or additional text

Example:
Input: "Two quantum states with energies E1 and E2 have a lifetime of 10^-9 sec and 10^-8 sec, respectively. We want to clearly distinguish these two energy levels. Which one of the following options could be their energy difference so that they can be clearly resolved?"
Output: "Two quantum states with energies E1 and E2 have a lifetime of 10^-9 sec and 10^-8 sec, respectively. We want to clearly distinguish these two energy levels. What could be their energy difference so that they can be clearly resolved?"
"""

    try:
        response = client.chat.completions.create(
            model=deployment_name,  # Use gpt-4o model for this task
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            temperature=0.3,  # Lower temperature for consistent rewrites
            max_tokens=1000
        )
        
        rewritten_question = response.choices[0].message.content.strip()
        return rewritten_question
    
    except Exception as e:
        print(f"Error rewriting question: {e}")
        # Fallback: return original question if API call fails
        raise e
        return question


def classify_question_type(question, answer, explanation):
    """
    Classify whether a question requires strict exact matching or flexible criteria.
    Returns 'strict' or 'flexible'.
    """
    classification_prompt = """You are analyzing a science question to determine if it has a unique correct answer or if multiple answers could be correct based on certain criteria.

Analyze the question, answer, and explanation to determine:

Type 1 (Strict): The question has ONE specific correct answer. Any other answer would be incorrect.
Type 2 (Flexible): The question allows MULTIPLE valid answers as long as they satisfy certain criteria or conditions explained in the solution.

Examples:
- "What is 2+2?" -> Strict (only "4" is correct)
- "Name a prime number greater than 10" -> Flexible (13, 17, 19, etc. are all correct)
- "What could be a value significantly greater than 10^-7?" -> Flexible (10^-6, 10^-5, 10^-4 all satisfy the criteria)

<Question>
{question}
</Question>

<Answer>
{answer}
</Answer>

<Explanation>
{explanation}
</Explanation>

Analyze the question and explanation carefully. Does the explanation indicate that multiple answers could be correct if they meet certain criteria (like "greater than", "approximately", "any value that satisfies", etc.)? Or is there only one specific correct answer?

Respond with ONLY one word: "strict" or "flexible"
"""

    try:
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "user", "content": classification_prompt.format(
                    question=question,
                    answer=answer,
                    explanation=explanation
                )}
            ],
            temperature=0.0,  # Deterministic classification
            max_tokens=10
        )
        
        classification = response.choices[0].message.content.strip().lower()
        if 'flexible' in classification:
            return 'flexible'
        else:
            return 'strict'
    
    except Exception as e:
        print(f"Error classifying question type: {e}. Defaulting to strict.")
        return 'strict'


def process_gpqa_general(output_dir, subset="gpqa_diamond", replicate_times=10):
    """
    Process GPQA dataset as open-ended questions (not multiple choice)
    Only the correct answer is kept as ground truth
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
        
        # Rewrite the question to open-ended format
        question = change_question_type(question)
        
        correct_answer = example["Correct Answer"].strip()
        
        # Get the full explanation (if available in the dataset)
        explanation = example.get("Explanation", "")
        if not explanation:
            # Try to construct explanation from available fields
            explanation = correct_answer
        
        # Classify question type
        question_type = classify_question_type(question, correct_answer, explanation)
        
        # Use the question directly without multiple choice options
        prompt_content = QUERY_TEMPLATE_BOXED.format(Question=question)
        
        # Prepare extra_info based on question type
        if question_type == 'strict':
            # Type 1: Strict matching - answer field only contains the correct answer
            extra_info_answer = correct_answer
        else:
            # Type 2: Flexible criteria - answer field contains answer + explanation
            extra_info_answer = f"{correct_answer}\n{explanation}".strip()
        
        base_record = {
            "data_source": f"GPQA_{subset}_general",
            "prompt": [{"role": "user", "content": prompt_content}],
            "ability": "science",
            "reward_model": {"style": "rule", "ground_truth": correct_answer},
            "extra_info": {
                "answer": extra_info_answer,
                "original_index": idx,
                "problem": question,
                "split": "test",
                "question_type": question_type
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
    output_filename = f"{subset}_general.parquet"
    output_path = os.path.join(output_dir, output_filename)
    dataset.to_parquet(output_path)
    
    # Print statistics
    strict_count = sum(1 for r in processed_data if r["extra_info"].get("question_type") == "strict")
    flexible_count = sum(1 for r in processed_data if r["extra_info"].get("question_type") == "flexible")
    
    print(f"Processed {len(test_dataset)} GPQA {subset} problems into {len(processed_data)} records")
    print(f"Question types: {strict_count // replicate_times} strict, {flexible_count // replicate_times} flexible")
    print(f"Dataset saved to {output_path}")
    print(f"For avg@{replicate_times} evaluation: accuracy on this dataset = avg@{replicate_times}")
    print(f"Note: Questions are treated as open-ended (not multiple choice)")

def main():
    parser = argparse.ArgumentParser(description="Process GPQA dataset for VERL format")
    parser.add_argument("--output_dir", required=True, help="Directory to save processed dataset")
    parser.add_argument("--subset", default="gpqa_diamond", choices=["gpqa_diamond", "gpqa_main", "gpqa_extended"], 
                        help="GPQA subset to process")
    parser.add_argument("--replicate_times", type=int, default=10, help="Number of replications for avg@N evaluation")
    parser.add_argument("--mode", default="general", choices=["general", "multichoice"],
                        help="Processing mode: 'general' for open-ended questions, 'multichoice' for multiple choice")
    
    args = parser.parse_args()
    
    if args.mode == "general":
        process_gpqa_general(
            output_dir=os.path.expanduser(args.output_dir),
            subset=args.subset,
            replicate_times=args.replicate_times
        )
    else:
        pass

if __name__ == "__main__":
    main()
