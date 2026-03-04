# Implemented GenRM as GeneralReasoner. See original: https://github.com/TIGER-AI-Lab/General-Reasoner/blob/main/verifier.py
import logging
import os
import re

import torch
from vllm import LLM, SamplingParams
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import register, Dispatch
from verl.utils import hf_tokenizer
from verl import DataProto
from tensordict import TensorDict

import datetime
import json
import threading
from pathlib import Path

from vllm.distributed import parallel_state as vllm_ps
from verl.workers.rollout.base import BaseRollout
from verl.workers.rollout.rollout_worker import RolloutWorker
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout
from verl.utils.profiler import DistProfiler, DistProfilerExtension, ProfilerConfig, log_gpu_memory_usage, simple_timer, GPUMemoryLogger
from verl.third_party.vllm import VLLM_SLEEP_LEVEL
from verl.utils.device import (
    get_device_name,
    get_nccl_backend,
)
from verl.utils.reward_score import default_compute_score

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_PPO_LOGGING_LEVEL", "WARN"))

VERIFIER_PROMPT_TEMPLATE = (
    "User: ### Question: {question}\n\n"
    "### Ground Truth Answer: {ground_truth}\n\n"
    "### Student Answer: {solution_str}\n\n"
    "For the above question, please verify if the student's answer is equivalent to the ground truth answer.\n"
    "Do not solve the question by yourself; just check if the student's answer is equivalent to the ground truth answer.\n"
    "If the student's answer is correct, output \"Final Decision: Yes\". If the student's answer is incorrect, output \"Final Decision: No\". Assistant:"
)

VERIFIER_PASS_TAG = "Final Decision: Yes"


# def extract_last_boxed(text: str) -> str:
#     """
#     Extract the last occurrence of a boxed answer from the input text.
    
#     Returns:
#         The content inside the last \boxed{...} or None if not found.
#     """
#     pattern = r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}"
#     matches = list(re.finditer(pattern, text))
#     if matches:
#         return matches[-1].group(1)
#     return None


# def extract_last_final_answer(text: str) -> str:
#     """
#     Try to extract the final answer from the text using several candidate patterns.
    
#     Returns:
#         The extracted answer as a string, or None if none of the patterns match.
#     """
#     candidate_patterns = [
#         r"Final Answer:\s*((?:[^<]|<[^<])*?)\n",
#         r"Final Answer is:\s*((?:[^<]|<[^<])*?)\n",
#         r"The answer is:\s*((?:[^<]|<[^<])*?)\n",
#         r"Answer:\s*((?:[^<]|<[^<])*?)\n",
#         r"Solution:\s*((?:[^<]|<[^<])*?)\n",
#         r"The solution is:\s*((?:[^<]|<[^<])*?)\n",
#     ]
    
#     last_match = None
#     last_position = -1
#     for pattern in candidate_patterns:
#         for match in re.finditer(pattern, text, flags=re.IGNORECASE):
#             if match.start() > last_position:
#                 last_position = match.start()
#                 last_match = match.group(1).strip()

#     stop_words = ["</s>", "<|im_end|>", "<|endoftext|>"]
#     for stop_word in stop_words:
#         if last_match and last_match.endswith(stop_word):
#             last_match = last_match[:-len(stop_word)].strip()
    
#     return last_match


# def extract_solution(solution_str: str) -> str:
#     boxed_answer = extract_last_boxed(solution_str)
#     if boxed_answer:
#         return boxed_answer
#     return extract_last_final_answer(solution_str)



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
        self.config = config
        self.sampling_params = SamplingParams(temperature=0, max_tokens=2048)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """
        Initialize the language model and tokenizer.
        """
        gpu_utils=self.config.get("gpu_memory_utilization", 0.4)
        self.llm = LLM(model=self.config.model.path, gpu_memory_utilization=gpu_utils)
        self.tokenizer = hf_tokenizer(
            self.config.model.path,
            trust_remote_code=self.config.model.get("trust_remote_code", False)
        )
        self.llm.sleep(2)
        torch.cuda.empty_cache()

    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)
    def compute_rm_score(self, data: DataProto) -> DataProto:
        """
        Compute the reward model score for each data item.
        
        For every data instance, the function decodes the sequence of prompt and response
        tokens, extracts the solution, and then uses a language model to verify the answer.
        A reward score is then computed based on whether the verified answer is correct and the
        token length difference from the ground truth.
        
        Returns:
            A DataProto object containing the computed reward scores.
        """
        torch.cuda.empty_cache()
        self.llm.wake_up()
        
        sequence_strs = []
        ground_truths = []
        questions = []
        valid_response_lengths = []
        use_rule_based = []
        # log_entries = []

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
                    
                    # Log entry for rule-based scoring
                    log_entry = {
                        "timestamp": datetime.datetime.now().isoformat(),
                        "method": "rule_based",
                        "question": questions[i],
                        "solution": solutions[i],
                        "ground_truth": ground_truths[i],
                        "score": float(score),
                        "data_source": data_source,
                        "extra_info": extra_info
                    }
                    # log_entries.append(log_entry)
                    
                    # print(f"######Example Rule-based Question: {questions[i]}\nSolution: {solutions[i]}\nGround truth: {ground_truths[i]}\nScore: {score}\n############",flush=True)
                except Exception as e:
                    logger.warning(f"Rule-based scoring failed: {e}, falling back to 0.0")
                    score = 0.0
                    
                    # Log entry for failed rule-based scoring
                    log_entry = {
                        "timestamp": datetime.datetime.now().isoformat(),
                        "method": "rule_based",
                        "question": questions[i],
                        "solution": solutions[i],
                        "ground_truth": ground_truths[i],
                        "score": 0.0,
                        "error": str(e),
                        "data_source": data_source,
                        "extra_info": extra_info
                    }
                    # log_entries.append(log_entry)
                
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
            # Apply chat template to verification messages
            chat_messages = []
            for msg in verification_messages:
                chat_msg = [{"role": "user", "content": msg}]
                if 'Qwen3' in self.config.model.path:
                    formatted_msg = self.tokenizer.apply_chat_template(
                        chat_msg, 
                        tokenize=False, 
                        add_generation_prompt=True,
                        enable_thinking=False
                    )
                else:
                    formatted_msg = self.tokenizer.apply_chat_template(
                        chat_msg, 
                        tokenize=False, 
                        add_generation_prompt=True
                    )
                chat_messages.append(formatted_msg)
            
            outputs = self.llm.generate(chat_messages, self.sampling_params)
            responses = [output.outputs[0].text.strip() for output in outputs]

            # Compute verification scores
            for idx, (i, verification, valid_response_length) in enumerate(
                zip(verification_indices, responses, [valid_response_lengths[j] for j in verification_indices])
            ):
                score = 0.0
                # Extract decision from boxed format
                boxed_match = re.search(r'Final Decision:\s*(Yes|No)', verification, re.IGNORECASE)
                decision = None
                if boxed_match:
                    decision = boxed_match.group(1).lower()
                    if decision == "yes":
                        score = 1.0
                else:
                    score=0.0
                data_item=data[i]
                # Log entry for verification-based scoring
                log_entry = {
                    "timestamp": datetime.datetime.now().isoformat(),
                    "method": "verification_based",
                    "question": questions[i],
                    "solution": solutions[i],
                    "ground_truth": ground_truths[i],
                    "verification_response": verification,
                    "decision": decision,
                    "score": float(score),
                    "extra_info": data_item.non_tensor_batch.get("extra_info", {})
                }
                # log_entries.append(log_entry)

                # print(f"######\nExample Question: {questions[i]}\nSolution: {solutions[i]}\nGround truth: {ground_truths[i]}\nVerification: {verification}\nScore: {score}\n############",flush=True)

                # Record the score at the final valid response token index.
                reward_tensor[i, valid_response_length - 1] = score

        # Write all log entries to file
        # if log_entries:
        #     self._write_reward_logs(log_entries)

        batch = TensorDict({"rm_scores": reward_tensor}, batch_size=reward_tensor.shape[0])
        
        self.llm.sleep(2)
        torch.cuda.empty_cache()
        return DataProto(batch=batch)


    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        return prompts