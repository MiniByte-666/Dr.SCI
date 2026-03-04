# Self implemented rule-based judge that uses exact match and math verification to score the answer.
import re
# from . import math_verify
from .import math_verify_verl
import nltk
from nltk.tokenize import word_tokenize
from .util_func import remove_after_boxed,extract_answer,extract_solution_string
import os

# Answer extraction patterns
ANSWER_PATTERN_BOXED_SIMPLE = r".*\\boxed\{\s*(.*?)\s*\}.*"
ANSWER_PATTERN_BOXED_SIMPLE_TEXT = r"\\boxed\{\\text\{(.*?)\}\}"
ANSWER_PATTERN_TEXT = r"\\text\{(.*?)\}"


def compute_score(solution_str: str, ground_truth: str, **kwargs) -> float:
    """
    Compute score using cascading evaluation methods.
    
    Args:
        solution_str: The model's solution string
        ground_truth: The correct answer
        **kwargs: Additional arguments (e.g., question for OpenAI judge)
    
    Returns:
        float: Score between 0.0 and 1.0
    """
    # Step 0: Acquire subject
    subject = kwargs.get("subject", "math")
    
    
    
    # Step 1: Extract answer
    #   add: Remove content after first boxed pattern to avoid multiple boxed answers
    solution_str = extract_solution_string(solution_str) # keep only content after </think>
    solution_str = remove_after_boxed(solution_str) # make sure only one \boxed answer is valid
    extracted_answer = extract_answer(solution_str)
    extra_info=kwargs.get("extra_info", {})
    match_rule=extra_info.get("match_rule", False)
    
    # Step 2: If no answer extracted, return 0.0
    if extracted_answer == '' or extracted_answer is None:
        return 0.0
    
    # Step 3: Try scoring methods in order
    
    # Method 1: Exact match
    try:
        if extracted_answer.strip().lower() == ground_truth.strip().lower():
            return 1.0
    except Exception as e:
        print(f"Error in exact match scoring: {e}, extracted_answer: {extracted_answer}, ground_truth: {ground_truth}",flush=True)

    # Method 2: Check if ground truth is a math expression and judge accordingly
    if match_rule:
        # Use math verification for mathematical answers
        if len(extracted_answer)>=300 or len(extracted_answer)-len(ground_truth)>=150:
            return 0.0
        try:
            math_score = math_verify_verl.compute_score(extracted_answer, ground_truth)
            return math_score['score']
        except Exception:
            return 0.0
    else:
        # For ground_truth tokenizer length < 10, use exact match only
        return 0.0
    
    # Step 3: If none returns 1, return 0.0
    return 0.0

