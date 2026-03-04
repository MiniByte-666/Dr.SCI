# Modified script for rule-based verification
#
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
import re
from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig, StringExtractionConfig
import signal
from contextlib import contextmanager

# Optional imports from sympy for safer string conversion (guarded so absence won't break code)
try:
    from sympy import Basic, sstr  # sstr gives a structural string without forcing high-precision eval
    from sympy.core.evalf import PrecisionExhausted
except Exception:  # pragma: no cover
    Basic = tuple()  # empty tuple so isinstance(x, Basic) is always False
    PrecisionExhausted = Exception
    def sstr(x, **kwargs):  # fallback
        return str(x)


# Timeout decorator using signal (works in single-process context)
@contextmanager
def time_limit(seconds):
    """Context manager for timeout using signal alarm.
    
    Args:
        seconds: Maximum execution time in seconds
        
    Raises:
        TimeoutError: If execution exceeds the time limit
    """
    def signal_handler(signum, frame):
        raise TimeoutError(f"Timeout during comparison after {seconds} seconds")
    
    # Set the signal handler and alarm
    old_handler = signal.signal(signal.SIGALRM, signal_handler)
    signal.alarm(seconds)
    
    try:
        yield
    finally:
        # Restore the old handler and cancel the alarm
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

def safe_parse(text, extraction_config, timeout_seconds=5, max_length=5000):
    """Safely parse mathematical expressions with timeout and length limits.
    
    Args:
        text: Input text to parse
        extraction_config: Configuration for extraction
        timeout_seconds: Maximum time allowed for parsing
        max_length: Maximum text length to process
        
    Returns:
        Parsed result or error string
    """
    # Truncate overly long inputs to prevent memory issues
    if len(text) > max_length:
        print(f"Warning: Input truncated from {len(text)} to {max_length} characters")
        text = text[:max_length]
    
    try:
        with time_limit(timeout_seconds):
            return parse(text, extraction_config=extraction_config)
    except TimeoutError as e:
        print(f"Timeout during parse: {str(e)[:200]}")
        return '<timeout_error>'
    except Exception as e:
        print(f"Parse error: {type(e).__name__}: {str(e)[:200]}")
        return '<parse_error>'


def safe_verify(extracted_answers, gold_answers, timeout_seconds=5):
    """Safely verify answers with timeout protection.
    
    Args:
        extracted_answers: Extracted answer from model output
        gold_answers: Ground truth answer
        timeout_seconds: Maximum time allowed for verification
        
    Returns:
        bool: True if verified, False otherwise
    """
    try:
        with time_limit(timeout_seconds):
            return verify(extracted_answers, gold_answers)
    except TimeoutError as e:
        print(f"Timeout during comparison: {str(e)[:200]}")
        return False
    except Exception as e:
        print(f"Verify error: {type(e).__name__}: {str(e)[:200]}")
        return False


def compute_score(data_source, solution_str, ground_truth, ability=None, extra_info=None) -> float:
    # Configuration: adjust these timeouts as needed
    PARSE_TIMEOUT = 30  # seconds for parsing operations
    VERIFY_TIMEOUT = 30  # seconds for verification operations
    MAX_INPUT_LENGTH = 5000  # maximum characters to process
    
    
    retval = 0.0
    try:
        gold_answers = safe_parse('$' + ground_truth + '$', 
            extraction_config=[LatexExtractionConfig()],
            timeout_seconds=PARSE_TIMEOUT,
            max_length=MAX_INPUT_LENGTH)
        
        extracted_answers = safe_parse(solution_str, 
            extraction_config=[ExprExtractionConfig(), LatexExtractionConfig()],
            timeout_seconds=PARSE_TIMEOUT,
            max_length=MAX_INPUT_LENGTH)
        extracted_answers.extend(safe_parse('$' +solution_str+'$', 
            extraction_config=[LatexExtractionConfig(), LatexExtractionConfig()],
            timeout_seconds=PARSE_TIMEOUT,
            max_length=MAX_INPUT_LENGTH))
    
        
        # Check if parsing failed
        if isinstance(gold_answers, str) and gold_answers.startswith('<'):
            raise ValueError(f"Gold answer parsing failed: {gold_answers}")
        if isinstance(extracted_answers, str) and extracted_answers.startswith('<'):
            raise ValueError(f"Extracted answer parsing failed: {extracted_answers}")
        
        if safe_verify(extracted_answers, gold_answers, timeout_seconds=VERIFY_TIMEOUT):
            retval = 1.0
    except Exception as e:
        print(f"Science scoring error: {type(e).__name__}: {str(e)[:200]}")
        gold_answers = '<error>'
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
    return retval