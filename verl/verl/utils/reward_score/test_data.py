# Verification method used for test data: AIME (rule) and GPQA-diamond (rule) and GPQA-General (API-based)
import re
from . import math_verify
import os
import requests
import json
import time
from .util_func import remove_after_boxed

# Answer extraction patterns
ANSWER_PATTERN_BOXED_SIMPLE = r".*\\boxed\{\s*(.*?)\s*\}.*"
ANSWER_PATTERN_BOXED_SIMPLE_TEXT = r"\\boxed\{\\text\{(.*?)\}\}"

from openai import OpenAI # openai==1.14.0

client = OpenAI()
deployment_name = "gpt-4o"
# Prompt

VERIFICATION_SYSTEM_PROMPT = '''You are an academic evaluator. Judge if the candidate answer is correct and provide your decision directly.

Evaluation criteria:
1. Validity: The candidate answer must be complete and meaningful (not placeholder like "$ANSWER", "X", "$", empty, or whitespace)
2. Correctness: The answer matches the reference answer through:
   - Exact match (same text/value), OR
   - Semantic equivalence (same concept/value, e.g., "0.01" = "10^-2", "2/3" = "0.667"), OR
   - Numerical equality within reasonable precision, OR
   - Equivalent meaning despite different wording
3. Criteria satisfaction (if explanation provided): The answer satisfies the criteria/conditions in the explanation (e.g., "greater than X", "approximately Y", "any value satisfying Z")

Provide your decision directly without explanation.

Format: Final Decision: \\boxed{{Yes}} or Final Decision: \\boxed{{No}}
'''

VERIFICATION_PROMPT_TEMPLATE = """Given the following Question, Reference Answer, and Candidate Answer, please judge if the candidate answer is equivalent with the reference answer in correctness and completeness.

<Question>
{question}
</Question>

<Reference Answer>
{ground_truth}
</Reference Answer>

{explanation_section}

<Candidate Answer>
{extracted_answer}
</Candidate Answer>
"""

VERIFICATION_PROMPT_WITH_EXPLANATION = """<Reference Explanation>
The reference answer is derived from the following explanation:
{explanation}

Use this explanation to understand the reasoning and criteria for correctness. The candidate answer should be considered correct if it satisfies the same criteria or reasoning presented in the explanation, even if the exact numerical value differs slightly but still meets the requirements.
</Reference Explanation>

"""

def extract_answer(solution_str: str) -> str:
    """Extract answer from solution string using regex patterns."""
    solution_str = remove_after_boxed(solution_str)
    # Try to extract solution from boxed format with text
    match = re.search(ANSWER_PATTERN_BOXED_SIMPLE_TEXT, solution_str)
    if match:
        return match.group(1)
    
    # Try simple boxed format if text format failed
    match = re.search(ANSWER_PATTERN_BOXED_SIMPLE, solution_str)
    if match:
        return match.group(1)
    
    return None


def compute_score_gpqa(solution_str: str, ground_truth: str, **kwargs) -> float:
    # Step 1: Extract answer
    extracted_answer = extract_answer(solution_str)
    
    # Step 2: If no answer extracted, return 0.0
    if extracted_answer is None:
        return 0.0
    
    # Step 3: Try scoring methods in order
    
    # Method 1: Exact match
    try:
        if extracted_answer.strip().upper() == ground_truth.strip().upper():
            return 1.0
        else:
            return 0.0
    except:
        #print(f"value {extracted_answer} from {solution_str} cannot be judged with answer {ground_truth}",flush=True)
        
        return 0.0

def call_azure_openai_verification_api(extracted_answer: str, ground_truth: str, question: str, explanation: str = "", api_key: str = None, **kwargs) -> dict:
    """
    Call  OpenAI to verify if extracted answer matches ground truth.
    """
    try:
        # Prepare explanation section if available
        explanation = kwargs.get('explanation', explanation)
        explanation_section = ""
        if explanation and explanation.strip():
            explanation_section = VERIFICATION_PROMPT_WITH_EXPLANATION.format(explanation=explanation)
        
        # Prepare the verification prompt
        user_content = VERIFICATION_PROMPT_TEMPLATE.format(
            ground_truth=ground_truth,
            extracted_answer=extracted_answer,
            question=question,
            explanation_section=explanation_section
        )
        
        response = client.chat.completions.create(
            model=deployment_name,
            messages=[
                {"role": "system", "content": VERIFICATION_SYSTEM_PROMPT},
                {"role": "user", "content": user_content}
            ],
            max_tokens=10,
            temperature=0
        )
        
        verification_text = response.choices[0].message.content.strip()
        
        # Extract decision from boxed format
        boxed_match = re.search(r'Final Decision:\s*\\boxed\{(Yes|No)\}', verification_text, re.IGNORECASE)
        if boxed_match:
            decision = boxed_match.group(1).strip().lower()
            return {"decision": decision == 'yes', "response": verification_text}
        else:
            # Fallback: look for yes/no in the response
            if 'yes' in verification_text.lower() and 'no' not in verification_text.lower():
                return {"decision": True, "response": verification_text}
            return {"decision": False, "response": verification_text}

    except Exception as e:
        print(f"OpenAI verification failed: {e}", flush=True)
        return {"decision": False, "response": f"Error: {e}"}

def compute_score_gpqa_general(solution_str: str, ground_truth: str, **kwargs) -> float:
    """
    Compute score for GPQA general questions using API-based verification.
    
    First tries exact matching, then falls back to API-based semantic verification.
    """
    # Note: currently don't eval online for safety
    # return 0.0
    # Step 1: Extract answer
    from .util_func import extract_answer as extract_answer_general
    extracted_answer = extract_answer_general(solution_str)
    # print(kwargs)
    if "extra_info" in kwargs:
        extra_info = kwargs.get("extra_info", {})
    # print(extra_info)
    if 'problem' not in extra_info:
        print(111)
        return 0.0
    question = extra_info['problem']
    explaination = extra_info.get('answer', ground_truth)
    if explaination.strip()==ground_truth.strip():
        explaination=""
    else:
        explaination=explaination.replace(ground_truth,"").strip()
    

    # Step 2: If no answer extracted, return 0.0
    if extracted_answer is None:
        return 0.0

    # Step 3: Try exact match first (faster)
    try:
        if extracted_answer.strip().upper() == ground_truth.strip().upper():
            return 1.0
    except:
        pass
    
    # Step 4: Use API for semantic verification with explanation
    try:
        api_key = kwargs.get('api_key', '')
        is_correct = call_azure_openai_verification_api(extracted_answer, ground_truth, question, explaination, api_key)['decision']
        return 1.0 if is_correct else 0.0
    except Exception as e:
        print(f"API verification failed for answer '{extracted_answer}' vs ground truth '{ground_truth}': {e}", flush=True)
        # raise e
        return 0.0

def compute_score_aime(solution_str: str, ground_truth: str, **kwargs) -> float:
    # Step 1: Extract answer
    extracted_answer = extract_answer(solution_str)

    # Step 2: If no answer extracted, return 0.0
    if extracted_answer is None:
        return 0.0

    # Step 3: Try scoring methods in order

    # Method 1: Exact match
    try:
        if int(extracted_answer.strip()) == int(ground_truth.strip()):
            return 1.0
        else:
            return 0.0
    except:
        #print(f"value {extracted_answer} from {solution_str} cannot be judged with answer {ground_truth}",flush=True)
        return 0.0