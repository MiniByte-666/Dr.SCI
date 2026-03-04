# Constants used in model inference
# Includes: Prompt Template, Answer Parser, Equality Checker, and other constants
import os
import re
import time
from openai import OpenAI
client = OpenAI()

# answer parse patterns
ANSWER_PATTERN_BOXED_SIMPLE = r".*\\boxed\{\s*(.*?)\s*\}.*"
ANSWER_PATTERN_BOXED_SIMPLE_TEXT = r"\\boxed\{\\text\{(.*?)\}\}"
ANSWER_PATTERN_TEXT=r"\\text\{(.*?)\}"

QUERY_TEMPLATE_BOXED_withsubject="""
Solve the following {subject} problem step by step. The last line of your response should be of the form: 'The final answer is: $\\boxed{{$ANSWER}}$' (without quotes) where $ANSWER is your answer

{Question}
""".strip()

EQUALITY_CHECKER_TEMPLATE = '''
Look at the question (a science domain question) and two answers for this question. Judge whether the answers are equivalent. Only perform trivial simplifications. Just answer "Yes" or "No". Do not explain your reasoning.
Question: {question}
Answer 1: {answer1}
Answer 2: {answer2}
Answer (Yes or No):'''
VERIFIER_PROMPT_TEMPLATE = '''You are a strict academic evaluator. Compare the candidate answer with the reference answer to determine if they are equivalent in correctness and completeness.

First, analyze the answers step by step:
1. Check if the candidate answer is complete and meaningful (not just placeholders, variables, or incomplete expressions)
2. Identify the key points in the reference answer
3. Check if the candidate answer contains all these key points
4. Verify the factual accuracy of the candidate answer
5. Assess whether the candidate answer adequately addresses the question

The candidate answer should be considered correct ONLY if:
- It is a complete, meaningful answer (not just placeholders like "$ANSWER", "X", "$", or similar)
- It contains all the key points from the reference answer
- The information is factually accurate
- It adequately addresses the question asked

Answer "No" if the candidate answer:
- Is just a placeholder, variable, or incomplete expression (e.g., "$ANSWER", "X", "$", "ANSWER", etc.)
- Is missing important key points from the reference answer
- Contains factual errors or inaccuracies
- Is significantly incomplete compared to the reference
- Uses different terminology that changes the meaning
- Only partially addresses the question
- Is empty, contains only whitespace, or is clearly malformed

Be strict in your evaluation. When in doubt, answer "No". Pay special attention to placeholder-like answers that appear to be formatting artifacts rather than actual solutions.

After your analysis, provide your final decision in the format: Final Decision: \\boxed{{Yes}} or Final Decision: \\boxed{{No}}

## Question:
{question}

## Reference Answer: 
{answer1}

## Candidate Answer: 
{answer2}
'''
VERIFIER_PROMPT_TEMPLATE_SIMPLE = '''You are a strict academic evaluator. Compare the candidate answer with the reference answer to determine if they are equivalent in correctness and completeness.

The candidate answer should be considered correct ONLY if:
- It is a complete, meaningful answer (not just placeholders like "$ANSWER", "X", "$", or similar)
- It contains all the key points from the reference answer
- The information is factually accurate
- It adequately addresses the question asked

Answer "No" if the candidate answer:
- Is just a placeholder, variable, or incomplete expression (e.g., "$ANSWER", "X", "$", "ANSWER", etc.)
- Is missing important key points from the reference answer
- Contains factual errors or inaccuracies
- Is significantly incomplete compared to the reference
- Uses different terminology that changes the meaning
- Only partially addresses the question
- Is empty, contains only whitespace, or is clearly malformed

Be strict in your evaluation. When in doubt, answer "No". Just answer "Yes" or "No". Do not explain your reasoning.

## Question:
{question}

## Reference Answer: 
{answer1}

## Candidate Answer: 
{answer2}

## Answer (Yes or No):
'''

REF_CORRECTNESS_TEMPLATE = '''Look at two answers to a science question, 1 is the reference answer, 1 is a candidate answer. Judge whether candidate answer is correct (equivalent with reference answer). Just answer "Yes" or "No". Do not explain your reasoning.
## Reference Answer: 
{answer1}

## Candidate Answer: 
{answer2}

## Answer (Yes or No):
'''
# utility functions
def equality_checker(question: str, answer1: str, answer2: str, model='gpt-4o'):
    prompt = EQUALITY_CHECKER_TEMPLATE.format(
        question=question,
        answer1=answer1,
        answer2=answer2,
    )
    
    max_retries = 10
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            content = response.choices[0].message.content.strip().lower()
            return content == "yes"
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2*attempt)
            else:
                print(f"equality checker failed due to {e}, during checking\n{answer1} and \n{answer2}.")
                return answer1==answer2

def get_equality_check_prompt(question: str, answer1: str, answer2: str) -> str:
    prompt = VERIFIER_PROMPT_TEMPLATE_SIMPLE.format(
        question=question,
        answer1=answer1,
        answer2=answer2,
    )
    return prompt

def get_ref_correctness_prompt( answer1: str, answer2: str) -> str:
    prompt = REF_CORRECTNESS_TEMPLATE.format(
        answer1=answer1,
        answer2=answer2,
    )
    return prompt