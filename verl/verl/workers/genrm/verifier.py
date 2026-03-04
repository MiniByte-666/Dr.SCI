import logging
import os
import re
import datetime

import torch
from vllm import LLM, SamplingParams
from vllm.distributed import parallel_state as vllm_ps
from verl.single_controller.base import Worker
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.rollout_worker import RolloutWorker
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout
from verl.single_controller.base.decorator import register, Dispatch
from verl.utils.profiler import DistProfiler, DistProfilerExtension, ProfilerConfig, log_gpu_memory_usage, simple_timer, GPUMemoryLogger
from verl.utils import hf_tokenizer
from verl import DataProto
from verl.third_party.vllm import VLLM_SLEEP_LEVEL
from tensordict import TensorDict
from verl.utils.device import (
    get_device_name,
    get_nccl_backend,
)
from verl.utils.reward_score import default_compute_score

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_PPO_LOGGING_LEVEL", "WARN"))

VERIFIER_PROMPT_TEMPLATE = '''You are a strict academic evaluator. Compare the candidate answer with the reference answer to determine if they are equivalent in correctness and completeness.

The candidate answer should be considered correct (Yes) ONLY if:
1. It contains all the key points from the reference answer
2. The information is factually accurate
3. It adequately addresses the question asked

Answer "No" if the candidate answer:
- Missing important key points from the reference answer
- Contains factual errors or inaccuracies
- Is significantly incomplete compared to the reference
- Uses different terminology that changes the meaning
- Only partially addresses the question

Be strict in your evaluation. When in doubt, answer "No".

## Question:
{question}

## Reference Answer: 
{ground_truth}

## Candidate Answer: 
{solution_str}

## Is the candidate answer correct and complete? (Yes or No):
'''

# Answer extraction patterns
ANSWER_PATTERN_BOXED_SIMPLE = r".*\\boxed\{\s*(.*?)\s*\}.*"
ANSWER_PATTERN_BOXED_SIMPLE_TEXT = r"\\boxed\{\\text\{(.*?)\}\}"
ANSWER_PATTERN_TEXT = r"\\text\{(.*?)\}"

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


def extract_solution(solution_str: str) -> str:
    boxed_answer = extract_answer(solution_str)
    if boxed_answer:
        return boxed_answer
    return None


class RewardModelWorker(Worker):
    def __init__(self, config):
        """
        Initializes the reward model worker with its configuration and sampling parameters.
        """
        super().__init__()
        
        self.device_name = get_device_name()

        self.config = config
        self.sampling_params = SamplingParams(temperature=0, max_tokens=8, top_p=1.0, top_k=-1)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """
        Initialize the language model and tokenizer.
        """
        self.llm = LLM(model=self.config.model.path, gpu_memory_utilization=0.5)
        self.tokenizer = hf_tokenizer(
            self.config.model.path,
            trust_remote_code=self.config.model.get("trust_remote_code", False)
        )
        self.llm.sleep(2)
        torch.cuda.empty_cache()

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_rm_score(self, data: DataProto) -> DataProto:
        """
        Compute the reward model score for each data item with memory optimization.
        """
        torch.cuda.empty_cache()
        self.llm.wake_up()
        
        sequence_strs = []
        ground_truths = []
        questions = []
        valid_response_lengths = []
        use_rule_based = []

        # Process each data item to create a sequence string and extract necessary fields.
        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = int(data_item.batch["attention_mask"][:prompt_length].sum())
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            response_ids = data_item.batch["responses"]
            valid_response_length = int(data_item.batch["attention_mask"][prompt_length:].sum())
            valid_response_lengths.append(valid_response_length)

            # Concatenate valid prompt and response tokens.
            sequence = torch.cat((valid_prompt_ids, response_ids[:valid_response_length]))
            sequence_str = self.tokenizer.decode(sequence)
            sequence_strs.append(sequence_str)

            # Extract question and ground truth from non-tensor batch.
            question = data_item.non_tensor_batch["extra_info"]["question"]
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            questions.append(question)
            gt=extract_solution(ground_truth)
            if gt is None:
                gt = ground_truth
            ground_truths.append(gt)
            
            # Check if we should use rule-based scoring
            match_rule = data_item.non_tensor_batch["extra_info"].get("match_rule", False)
            use_rule_based.append(match_rule)

        # Extract solutions from the decoded sequences.
        solutions = [extract_solution(seq) for seq in sequence_strs]

        # Initialize reward tensor with the same shape as responses.
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

        # Separate rule-based and verification-based items
        verification_indices = []
        verification_messages = []
        
        for i in range(len(data)):
            if use_rule_based[i]:
                # Use rule-based scoring
                data_item = data[i]
                data_source = data_item.non_tensor_batch.get("data_source", "MegaScience")
                extra_info = data_item.non_tensor_batch.get("extra_info", {})
                
                try:
                    score = default_compute_score(
                        data_source=data_source,
                        solution_str=sequence_strs[i],
                        ground_truth=ground_truths[i],
                        extra_info=extra_info
                    )
                    if isinstance(score, dict):
                        score = score.get("score", 0.0)
                except Exception as e:
                    logger.warning(f"Rule-based scoring failed: {e}, falling back to 0.0")
                    score = 0.0
                
                reward_tensor[i, valid_response_lengths[i] - 1] = float(score)
            else:
                # Prepare for verification-based scoring
                verification_indices.append(i)
                verification_messages.append(
                    VERIFIER_PROMPT_TEMPLATE.format(
                        question=questions[i], 
                        ground_truth=ground_truths[i], 
                        solution_str=solutions[i]
                    )
                )

        # Process verification-based items if any
        if verification_messages:
            outputs = self.llm.generate(verification_messages, self.sampling_params)
            responses = [output.outputs[0].text.strip() for output in outputs]

            # Compute verification scores
            for idx, (i, verification, valid_response_length) in enumerate(
                zip(verification_indices, responses, [valid_response_lengths[j] for j in verification_indices])
            ):
                score = 0.0
                first_word = verification.split()[0] if verification.split() else verification
                if first_word.lower().strip() == "yes":
                    score = 1.0
                    # add a log for ground_truth>10 token and verifier gives 1 as reward
                    if len(ground_truths[i].split()) > 10:
                        logger.warning(f"######\nExample Question: {questions[i]}\nSolution: {solutions[i]}\nGround truth: {ground_truths[i]}\nVerification: {verification}\n############")
                # Record the score at the final valid response token index.
                reward_tensor[i, valid_response_length - 1] = score

        batch = TensorDict({"rm_scores": reward_tensor}, batch_size=reward_tensor.shape[0])
        
        self.llm.sleep(2)
        torch.cuda.empty_cache()
        return DataProto(batch=batch)


    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        return prompts