# Implemented Rubric Based verifier for SciRubric-Guided RL
#  - Explicit rubric weighted aggregation with model based final answer verification.
#  - Supports both explicit and implicit rubric aggregation (Rubric-as-Reward https://arxiv.org/pdf/2507.17746)
import logging
import os
import re
import datetime
import json
import threading
import random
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

### PROMPTS
EXPLICIT_SYSTEM_PROMPT = '''You are an academic evaluator verifying whether a candidate response meets a specific rubric criterion.

**Task**: Provide a binary verification (Yes/No) on whether the response satisfies the given rubric item.

**Rubric Criterion Types**:
1. **Essential**: Critical requirements that must be present for a good response
2. **Important**: Significant requirements that should be present for quality
3. **Optional**: Nice-to-have requirements that enhance response quality
4. **Pitfall**: Common mistakes or faults that should NOT be present in the response

**Evaluation Instructions by Type**:
- **For Essential/Important/Optional criteria**: Check if the response demonstrates the required positive behavior or includes the specified element. Output "Yes" if the good behavior is present, "No" if absent.
- **For Pitfall criteria**: Check if the response contains the specified fault or bad behavior. Output "Yes" if the fault EXISTS (response fails this criterion), "No" if the fault does NOT exist (response passes this criterion).

**Evaluation Guidelines**:
1. **Focus**: Only evaluate the specific rubric criterion - not overall correctness or other aspects
2. **Evidence Required**: Look for explicit evidence that demonstrates compliance with the rubric requirement
3. **Standards**: The response must explicitly demonstrate the required element (for positive criteria) or explicitly avoid the specified fault (for pitfall criteria)
4. **Quality Indicators**: Clear reasoning, proper application of specified approaches, conscious addressing of the criterion

**Response Format**:
- Brief analysis of how the response meets (or fails to meet) the rubric criterion
- For Pitfall criteria: Clearly state whether the specified fault is present or absent
- Focus only on the specified rubric item
- Conclude with: Final Decision: \\boxed{{Yes}} or Final Decision: \\boxed{{No}}
'''

EXPLICIT_PROMPT_TEMPLATE = '''Given the following prompt, rubric criterion, and candidate response, please rate whether the response satisfies the rubric criterion with a binary decision (Yes/No).

<prompt>
{question}
</prompt>

<rubric>
{rubric_item}
</rubric>

<response>
{solution_str}
</response>
'''
EXPLICIT_AGGREGATION_MESSAGES=[
    {"role": "system", "content": EXPLICIT_SYSTEM_PROMPT},
    {"role": "user", "content": ''}
]

IMPLICIT_AGGREGATION_PROMPT_TEMPLATE='''Given the following prompt, response, and rubrics, please rate the overall quality of the response on a scale of 1 to 10 based on how well it satisfies the rubrics.

<prompt>
{question}
</prompt>

<response>
{solution_str}
</response>

<rubrics>
{rubric_list_string}
</rubrics>

Please evaluate each rubric individually first, then provide your overall analysis and final rating:'''

IMPLICIT_AGGREGATION_SYSTEM_PROMPT='''You are an expert evaluator. Given a user prompt, a generated response, and a list of quality rubrics, please rate the overall quality of the response on a scale of 1 to 10 based on how well it satisfies the rubrics.

**Evaluation Process**:
1. First, evaluate the response against each individual rubric criterion
2. For each rubric, determine if the response satisfies it (Yes/No) and provide brief reasoning
3. Consider the importance level of each rubric (Essential/Important/Optional/Pitfall)
4. Based on your individual rubric assessments, determine the overall rating

**Rubric Importance Weights**:
- Essential: Critical requirements that significantly impact the score
- Important: Significant requirements that moderately impact the score  
- Optional: Nice-to-have requirements with minor impact on the score
- Pitfall: Common mistakes that should be avoided, penalties if violated

**Scoring Guidelines**:
- Essential rubrics not satisfied should result in lower scores
- Important rubrics not satisfied should moderately reduce scores
- Optional rubrics enhance good responses
- Pitfall violations should penalize the score regardless of other factors

**Response Format**:
- For each rubric: State whether it's satisfied (Yes/No) and provide brief reasoning
- Then provide overall analysis considering rubric importance
- Conclude with your final rating in the format: Final Rating: \\boxed{X} where X is an integer between 1 and 10'''
IMPLICIT_AGGREGATION_MESSAGES=[
    {"role": "system", "content": IMPLICIT_AGGREGATION_SYSTEM_PROMPT},
    {"role": "user", "content": ''}
]

### End of PROMPTS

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


def flatten_list(twod_list):
    """Flatten a 2D list into a 1D list. 
    Also return a list of size of sublists"""
    flattened = [item for sublist in twod_list for item in sublist]
    sizes = [len(sublist) for sublist in twod_list]
    return flattened, sizes

def reshape_list(flattened_list, sizes):
    """Reshape a flattened list into a 2D list based on sizes of sublists"""
    reshaped = []
    index = 0
    for size in sizes:
        reshaped.append(flattened_list[index:index + size])
        index += size
    return reshaped


class RewardModelWorker(Worker):
    def __init__(self, config):
        """
        Initializes the reward model worker with its configuration and sampling parameters.
        """
        super().__init__()
        self.config = config
        self.always_rubrics=self.config.get("always_rubrics", False) # False if we use rule based verification for some questions
        self.explicit_rubrics=self.config.get("explicit_rubrics", False) # True if we always provide rubrics in the prompt
        self.serious_essential_rubrics=self.config.get("serious_essential_rubrics", False) # True if we want to weight essential rubrics more seriously
        if self.serious_essential_rubrics=='True' or self.serious_essential_rubrics is True:
            self.serious_essential_rubrics=True
        else:
            self.serious_essential_rubrics=False
        self.requires_answer_verify=self.config.get("requires_answer_verify", False) # True if we need to verify the answer format
        if self.requires_answer_verify=='True' or self.requires_answer_verify is True:
            self.requires_answer_verify=True
        else:
            self.requires_answer_verify=False
        self.weights={"Essential": 1.0, "Important": 0.7, "Optional": 0.3, "Pitfall": 0.9,"Answer": 4.0}
        self.sampling_params = SamplingParams(temperature=0, max_tokens=2048, top_p=1.0, top_k=-1)
        self._log_lock = threading.Lock()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """
        Initialize the language model and tokenizer.
        """
        gpu_utils=self.config.model.get("gpu_memory_utilization", 0.4)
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

        For implicit: all rubric items are aggregated in one prompt.
        For explicit: each rubric item is evaluated separately and then aggregated with weights.
                      - each item is formatted with EXPLICIT_PROMPT_TEMPLATE
                      - final score is weighted average based on rubric importance.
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
            # valid_prompt_length = int(data_item.batch["attention_mask"][:prompt_length].sum())
            # valid_prompt_ids = prompt_ids[-valid_prompt_length:]
            response_ids = data_item.batch["responses"]
            valid_response_length = int(data_item.batch["attention_mask"][prompt_length:].sum())
            

            # Concatenate valid prompt and response tokens.
            sequence_str = self.tokenizer.decode(response_ids[:valid_response_length], skip_special_tokens=True)
            sequence_str=remove_after_eos(sequence_str)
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
        explicit_weights=[]
        explicit_rubric_categories=[]
        explicit_rubric_descriptions=[]
        explicit_shape=None
        log_entries = []
        
        for i in range(len(data)):
            data_item = data[i]
            data_source = data_item.non_tensor_batch.get("data_source", "MegaScience")
            extra_info = data_item.non_tensor_batch.get("extra_info", {})
            if use_rule_based[i] and (not self.always_rubrics):
                # Use rule-based scoring
                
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
                
                # Log rule-based entry
                log_entry = {
                    "question": questions[i],
                    "ground_truth": ground_truths[i],
                    "solution": solutions[i],
                    "full_sequence": sequence_strs[i],
                    "verification_type": "rule_based",
                    "score": float(score),
                    "timestamp": datetime.datetime.now().isoformat()
                }
                log_entries.append(log_entry)
            else:
                # Prepare for verification-based scoring
                if not self.explicit_rubrics:
                    # implicit RaR aggregation
                    rubrics=data_item.non_tensor_batch["reward_model"].get("rubric", [])
                    rubrics=[r['description'] for r in rubrics]
                    verification_indices.append(i)
                    verification_messages.append(
                        IMPLICIT_AGGREGATION_PROMPT_TEMPLATE.format(
                            question=questions[i], 
                            rubric_list_string='\n- '.join(rubrics), 
                            solution_str=extract_solution_string(sequence_strs[i])
                        )
                    )
                else:
                    # explicit RaR aggregation
                    verification_indices.append(i)
                    
                    rubrics=data_item.non_tensor_batch["reward_model"].get("rubric", [])
                    rubrics=[r['description'] for r in rubrics]
                    tmp_rubric_categories = [r.split()[0] for r in rubrics]
                    importance=[r.split(' ')[0] for r in rubrics]
                    importance_weights=[self.weights.get(imp, 1.0) for imp in importance]
                    tmp_messages=[EXPLICIT_PROMPT_TEMPLATE.format(
                        question=questions[i],
                        rubric_item=r,
                        solution_str=extract_solution_string(sequence_strs[i])
                    ) for r in rubrics]
                    # if requires_answer_verify: we need to check if the answer format is correct using GenRM
                    answer_verify_message=None
                    if self.requires_answer_verify:
                        from .cot_verifier import VERIFIER_PROMPT_TEMPLATE
                        answer_verify_message = VERIFIER_PROMPT_TEMPLATE.format(
                            question=questions[i], 
                            ground_truth=ground_truths[i],
                            solution_str=extract_solution_string(sequence_strs[i]) if extra_info.get('subject','') == "math" else extract_solution(sequence_strs[i]) # general math problems are prove problems, while others are QA
                        )
                        rubrics.append("GenRM Answer Verification")
                        tmp_rubric_categories.append("Answer")
                        importance_weights.append(self.weights.get("Answer", 4.0))
                        tmp_messages.append(answer_verify_message)
                    # 
                    explicit_rubric_categories.append(tmp_rubric_categories)  # Store categories
                    explicit_rubric_descriptions.append(rubrics)  # Store full descriptions              
                    explicit_weights.append(importance_weights)
                    verification_messages.extend(tmp_messages)

        # Process verification-based items if any
        if verification_messages:
            # Apply chat template to verification messages
            if self.explicit_rubrics:
                # Reshape explicit weights
                _, explicit_shape = flatten_list(explicit_weights)
            chat_messages = []
            for msg in verification_messages:
                if self.explicit_rubrics:
                    chat_msg = EXPLICIT_AGGREGATION_MESSAGES
                    chat_msg[1]["content"] = msg
                else:
                    chat_msg = IMPLICIT_AGGREGATION_MESSAGES
                    chat_msg[1]["content"] = msg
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

            if self.explicit_rubrics:
                # Reshape responses back to per-data item
                responses = reshape_list(responses, explicit_shape)
                for idx, (i, verification_list, valid_response_length, weights, categories, descriptions) in enumerate(
                    zip(verification_indices, responses, [valid_response_lengths[j] for j in verification_indices], explicit_weights, explicit_rubric_categories, explicit_rubric_descriptions)
                ):
                    score = 0.0
                    total_weight = 0.0
                    rubric_decisions = []
                    
                    # Compute weighted score across all rubric items
                    for verification, weight, category, description in zip(verification_list, weights, categories, descriptions):
                        # Extract decision from boxed format (flexible pattern)
                        boxed_match = re.search(r'\*{0,2}Final Decision\*{0,2}:\s*\\boxed\{(.*?)\}', verification, re.IGNORECASE)
                        if boxed_match:
                            decision_str = clean_decision_string(boxed_match.group(1)).lower()
                            rubric_decisions.append({
                                "category": category,
                                "description": description,
                                "decision": decision_str,
                                "weight": weight,
                                "verification_text": verification
                            })
                            if category == "Pitfall":
                                if decision_str == 'yes':
                                    score += 0.0
                                elif decision_str == 'no':
                                    score += 1.0 * weight
                                else:
                                    score += 0.0
                                total_weight += weight
                            elif decision_str == 'yes':
                                score += 1.0 * weight
                            elif self.serious_essential_rubrics and category == "Essential":
                                score=0.0
                                total_weight=1.0
                                break
                            elif decision_str == 'no':
                                score += 0.0 * weight
                            else:
                                score += 0.0
                        else:
                            rubric_decisions.append({
                                "category": category,
                                "description": description,
                                "decision": "parse_failed",
                                "weight": weight,
                                "verification_text": verification
                            })
                            score += 0.0
                        total_weight += 0.0 if category=='Pitfall' else weight
                    
                    # Normalize score by total weight
                    if total_weight > 0:
                        score /= total_weight
                    else:
                        score = 0.0
                    
                    data_item=data[i]
                    reward_tensor[i, valid_response_length - 1] = score
                    
                    # Log explicit rubric entry
                    log_entry = {
                        "question": questions[i],
                        "ground_truth": ground_truths[i],
                        "solution": solutions[i],
                        "full_sequence": sequence_strs[i],
                        "verification_type": "explicit_rubric",
                        "rubric_decisions": rubric_decisions,
                        "score": float(score),
                        "total_weight": float(total_weight),
                        "timestamp": datetime.datetime.now().isoformat()
                    }
                    log_entries.append(log_entry)
            else:
                # Compute verification scores
                for idx, (i, verification, valid_response_length) in enumerate(
                    zip(verification_indices, responses, [valid_response_lengths[j] for j in verification_indices])
                ):
                    score = 0.0
                    # Extract decision from boxed format
                    boxed_match = re.search(r'Final Rating:\s*\\boxed\{(\d+)\}', verification, re.IGNORECASE)
                    if boxed_match:
                        rating_str = boxed_match.group(1)
                        try:
                            rating = int(rating_str)
                            if 1 <= rating <= 10:
                                score = rating / 10.0  # Normalize to 0-1 scale
                            else:
                                score = 0.0
                        except:
                            score = 0.0
                    else:
                        score = 0.0
                    data_item=data[i]
                    reward_tensor[i, valid_response_length - 1] = score
                    
                    # Log implicit rubric entry
                    log_entry = {
                        "question": questions[i],
                        "ground_truth": ground_truths[i],
                        "solution": solutions[i],
                        "full_sequence": sequence_strs[i],
                        "verification_type": "implicit_rubric",
                        "verification_response": verification,
                        "final_rating_extracted": boxed_match.group(1) if boxed_match else None,
                        "score": float(score),
                        "timestamp": datetime.datetime.now().isoformat()
                    }
                    log_entries.append(log_entry)

        batch = TensorDict({"rm_scores": reward_tensor}, batch_size=reward_tensor.shape[0])
        
        # Write all log entries
        if log_entries:
            # Randomly select up to 16 entries to write
            if len(log_entries) > 16:
                log_entries = random.sample(log_entries, 16)
            log_entries.append({})  # Add a blank line for separation
            self._write_reward_logs(log_entries)

        self.llm.sleep(2)
        torch.cuda.empty_cache()
        return DataProto(batch=batch)


    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        return prompts

def clean_decision_string(decision_str):
    """Remove redundant brackets from decision string."""
    decision_str = decision_str.strip()
    # Remove leading/trailing curly brackets
    while decision_str.startswith('{') or decision_str.startswith('}'):
        decision_str = decision_str[1:].strip()
    while decision_str.endswith('{') or decision_str.endswith('}'):
        decision_str = decision_str[:-1].strip()
    return decision_str.strip()