# some utility functions used. 
# Note: Some of these functions are deprecated and not used. 
import re

def remove_after_eos(text: str) -> str:
    """Remove everything after the first <|im_start|> token."""
    if "<|im_start|>" in text:
        text=text.split("<|im_start|>")[0].strip()
    if "<|endoftext|>" in text:
        text=text.split("<|endoftext|>")[0].strip()
    if "<|im_end|>" in text:
        text=text.split("<|im_end|>")[0].strip()
    return text


def extract_solution_string(solution_str: str) -> str:
    """Extract solution from the solution string."""
    if "</think>" in solution_str:
        s=solution_str.split("</think>")[-1].strip()
        if "<think>" in s:
            s=s.split("<think>")[0].strip()
        return s
    return ''


def remove_after_boxed(text: str) -> str:
    """
    Remove everything after the first \\boxed{} pattern.
    
    Handles both \\boxed{<ans>} and \\boxed{\\text{<ans>}} patterns.
    If no pattern is found, returns the original string.
    
    Args:
        text: Input string potentially containing \\boxed{} patterns
    
    Returns:
        String truncated after the first complete \\boxed{} pattern,
        or original string if no pattern found
    """
    # Find the first occurrence of \boxed{
    boxed_pattern = r"\\boxed\{"
    match = re.search(boxed_pattern, text)
    
    if not match:
        return text
    
    start_pos = match.end() - 1  # Position of the opening brace
    
    if start_pos >= len(text) or text[start_pos] != '{':
        return text
    
    # Count braces to find the matching closing brace
    brace_count = 0
    pos = start_pos
    
    while pos < len(text):
        if text[pos] == '{':
            brace_count += 1
        elif text[pos] == '}':
            brace_count -= 1
            if brace_count == 0:
                # Found matching closing brace, truncate after it
                return text[:pos + 1]
        pos += 1
    
    # If we didn't find a matching closing brace, return original
    return text


def extract_answer(solution_str: str) -> str:
    """Extract answer from solution string using regex patterns with proper brace matching."""
    
    def extract_boxed_content(text, pattern_start):
        """Extract content from \boxed{...} handling nested braces properly."""
        matches = list(re.finditer(pattern_start, text))
        if not matches:
            return None
            
        # Use the last match
        match = matches[-1]
        start_pos = match.end() - 1  # Position of the opening brace
        
        if start_pos >= len(text) or text[start_pos] != '{':
            return None
            
        # Count braces to find the matching closing brace
        brace_count = 0
        pos = start_pos
        
        while pos < len(text):
            if text[pos] == '{':
                brace_count += 1
            elif text[pos] == '}':
                brace_count -= 1
                if brace_count == 0:
                    # Found matching closing brace
                    return text[start_pos + 1:pos]
            pos += 1
        
        return None
    
    # Try to extract solution from boxed format with text
    boxed_text_pattern = r"\\boxed\{\\text\{"
    result = extract_boxed_content(solution_str, boxed_text_pattern)
    if result is not None:
        # For \boxed{\text{...}}, we need to extract the content inside \text{...}
        text_match = re.search(r'^\\text\{(.*)\}$', result)
        if text_match:
            return text_match.group(1)
        return result
    
    # Try simple boxed format if text format failed
    boxed_simple_pattern = r"\\boxed\{"
    result = extract_boxed_content(solution_str, boxed_simple_pattern)
    if result is not None:
        return result
    
    return None