# Implemented GenRM
#  - Used for Ablation Studies
#  - See verl/verl/trainer/main_ppo.py Line 184~204 for more supported reward models
import logging
import os
import re
import datetime
import json
import threading
from pathlib import Path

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
from verl.utils.reward_score.util_func import extract_answer,extract_solution_string,remove_after_eos

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_PPO_LOGGING_LEVEL", "WARN"))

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
{ground_truth}

## Candidate Answer: 
{solution_str}
'''




# Answer extraction patterns
ANSWER_PATTERN_BOXED_SIMPLE = r".*\\boxed\{\s*(.*?)\s*\}.*"
ANSWER_PATTERN_BOXED_SIMPLE_TEXT = r"\\boxed\{\\text\{(.*?)\}\}"
ANSWER_PATTERN_TEXT = r"\\text\{(.*?)\}"




def extract_solution(solution_str: str) -> str:
    """Extract solution from the solution string."""
    solution_str = remove_after_eos(solution_str)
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
        self.sampling_params = SamplingParams(temperature=0, max_tokens=2048, top_p=1.0, top_k=-1)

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

    def _write_reward_logs(self, log_entries):
        """Thread-safe writing of reward logs to jsonlines file."""
        log_file_path = os.getenv("REWARD_LOG_FILE_NAME")
        if not log_file_path:
            return
        
        # Ensure directory exists
        Path(log_file_path).parent.mkdir(parents=True, exist_ok=True)
        
        with self._log_lock:
            try:
                with open(log_file_path, 'a', encoding='utf-8') as f:
                    for entry in log_entries:
                        f.write(json.dumps(entry) + '\n')
            except Exception as e:
                logger.warning(f"Failed to write reward logs: {e}")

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
            

            # decode response tokens.
            sequence_str = self.tokenizer.decode(response_ids[:valid_response_length], skip_special_tokens=True)
            sequence_strs.append(sequence_str)
            valid_response_lengths.append(valid_response_length)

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
                boxed_match = re.search(r'Final Decision:\s*\\boxed\{(Yes|No)\}', verification, re.IGNORECASE)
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