from openai import OpenAI
import re
import time
# answer parse patterns
ANSWER_PATTERN_BOXED_SIMPLE = r".*\\boxed\{\s*(.*?)\s*\}.*"
ANSWER_PATTERN_BOXED_SIMPLE_TEXT = r"\\boxed\{\\text\{(.*?)\}\}"
ANSWER_PATTERN_TEXT=r"\\text\{(.*?)\}"
Client=OpenAI() # initialize OpenAI client. Be sure to set api key and base url in environment variables or config.

EQUALITY_CHECKER_TEMPLATE = '''
Look at the question (a science domain question) and two answers for this question. Judge whether the answers are equivalent. Only perform trivial simplifications. Just answer "Yes" or "No". Do not explain your reasoning.
Question: {question}
Answer 1: {answer1}
Answer 2: {answer2}
Answer (Yes or No):'''

EQUALITY_CHECKER_TEMPLATE_ALTERNATIV='''Look at two answers for a science domain question. Judge whether the answers are equivalent. Only perform trivial simplifications. Just answer "Yes" or "No". Do not explain your reasoning.
Answer 1: {answer1}
Answer 2: {answer2}
Answer (Yes or No):'''

# utility functions
def equality_checker( answer1: str, answer2: str, model='gpt-4o',**kwargs):
    if 'question' in kwargs:
        prompt = EQUALITY_CHECKER_TEMPLATE.format(
            question=kwargs['question'],
            answer1=answer1,
            answer2=answer2,
        )
    else:
        prompt = EQUALITY_CHECKER_TEMPLATE_ALTERNATIV.format(
            answer1=answer1,
            answer2=answer2,
        )
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = Client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            content = response.choices[0].message.content.strip().lower()
            return content == "yes"
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(attempt+1)
            else:
                print(f"equality checker failed due to {e}, during checking\n{answer1} and \n{answer2}.")
                return answer1==answer2


def compute_score(solution_str, ground_truth,**kwargs) -> float:
    retval = 0.0
    try:
        # Parse solution using the defined patterns
        parsed_solution = None

        # Try to extract solution from boxed format
        # Try to extract solution from boxed format with text
        match = re.search(ANSWER_PATTERN_BOXED_SIMPLE_TEXT, solution_str)
        if match:
            parsed_solution = match.group(1)
        else:
            # Try simple boxed format if text format failed
            match = re.search(ANSWER_PATTERN_BOXED_SIMPLE, solution_str)
            if match:
                parsed_solution = match.group(1)
            else:
                parsed_solution = None

        # Use equality checker to judge if answers are equivalent
        if parsed_solution is None:
            retval=0.0
        elif parsed_solution==ground_truth:
            retval=1.0
        else:
            correctness=equality_checker(parsed_solution, ground_truth, **kwargs)
            retval = 1.0 if correctness else 0.1
    except Exception as e:
        print(e)

    return retval