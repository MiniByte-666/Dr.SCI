# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hendrycks_math/utils.py
from math_verify.metric import math_metric
from math_verify import parse, verify
from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig, StringExtractionConfig
# from math_verify.utils import timeout
import multiprocessing
import functools

# Optional imports from sympy for safer string conversion (guarded so absence won't break code)
try:
    from sympy import Basic, sstr  # sstr gives a structural string without forcing high-precision eval
    from sympy.core.evalf import PrecisionExhausted
except Exception:  # pragma: no cover
    Basic = tuple()  # empty tuple so isinstance(x, Basic) is always False
    PrecisionExhausted = Exception
    def sstr(x, **kwargs):  # fallback
        return str(x)

class TimeoutError(Exception):
    """Custom timeout exception"""
    pass

def timeout_with_process(seconds):
    """Cross-platform timeout using multiprocessing"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            def target(queue, *args, **kwargs):
                try:
                    result = func(*args, **kwargs)
                    queue.put(('success', result))
                except Exception as e:
                    queue.put(('error', e))
            
            queue = multiprocessing.Queue()
            process = multiprocessing.Process(target=target, args=(queue,) + args, kwargs=kwargs)
            process.start()
            process.join(timeout=seconds)
            
            if process.is_alive():
                process.terminate()
                process.join()
                raise TimeoutError(f"Function {func.__name__} timed out after {seconds} seconds")
            
            if queue.empty():
                raise TimeoutError(f"Function {func.__name__} failed to return result")
                
            status, result = queue.get()
            if status == 'error':
                raise result
            return result
        return wrapper
    return decorator

@timeout_with_process(15)
def verify_wrapper(gold_answers, extracted_answers, **kwargs) -> dict:
    return verify(gold_answers, extracted_answers, **kwargs)

def compute_score(solution_str, ground_truth, **kwargs) -> float:
    retval = 0.0
    
    try:
        if len(solution_str)>300 or len(solution_str)-len(ground_truth)>150:
            raise ValueError("Solution string too long or too different from ground truth.")
        gold_answers = parse('$' + ground_truth + '$', extraction_config=[LatexExtractionConfig()])
        extracted_answers = parse(solution_str, extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()])
        extracted_answers.extend(parse('$' +solution_str+'$', extraction_config=[LatexExtractionConfig(), LatexExtractionConfig()]))
        if verify_wrapper(gold_answers,extracted_answers,timeout_seconds=3):
            retval = 1.0
        else:
            retval = 0.0
    except (TimeoutError, Exception) as e:
        print(f"Error in compute_score: {e}")
        gold_answers = '<errors>'
        extracted_answers = '<error>'

    # Convert answer lists / sympy expressions to safe strings for logging/output
    def _safe_atom_to_str(obj):
        """Best-effort, side-effect-free conversion of a single object to string.

        Avoids triggering Sympy high-precision eval that can raise PrecisionExhausted.
        """
        # Sympy expression
        if Basic and isinstance(obj, Basic):
            try:
                # sstr avoids some heavy numeric distinction logic
                return sstr(obj, order='lex')
            except PrecisionExhausted:
                return '<sympy:precision_exhausted>'
            except Exception:
                try:
                    return repr(obj)
                except Exception:
                    return '<sympy:repr_error>'
        # Fallback for non-sympy
        try:
            return str(obj)
        except Exception:
            try:
                return repr(obj)
            except Exception:
                return '<unprintable>'

    def _to_str(x):
        if isinstance(x, (list, tuple)):
            parts = []
            for item in x:
                parts.append(_safe_atom_to_str(item))
            return ' | '.join(parts)
        return _safe_atom_to_str(x)

    extracted_answers = _to_str(extracted_answers)
    gold_answers = _to_str(gold_answers)
    return {
        "extracted_answer": extracted_answers,
        "ground_truth": ground_truth,
        "extracted_gold": gold_answers,
        "score": retval,
    }