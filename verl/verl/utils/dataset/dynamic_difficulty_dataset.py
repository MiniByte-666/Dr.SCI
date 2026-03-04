# Dynamic Difficulty Dataset for Dr. SCI training
#  - requires a 0~1 value for difficulty in extra_info of each train sample
#  - hyperparmeters should be set in config or run script.
import copy
import logging
import os
import re
from collections import defaultdict
from typing import Optional

import datasets
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin

from verl.utils.dataset.difficulty_tracker import DifficultyTracker
import verl.utils.torch_functional as verl_F
from verl.utils.model import compute_position_id_with_mask
from verl.utils.dataset.rl_dataset import RLHFDataset

logger = logging.getLogger(__name__)


class RLHFDiffDataset(RLHFDataset):
    """
    Load and preprocess RLHF data from Parquet files with dynamic difficulty filtering.

    - Caches files locally.
    - Reads into a HuggingFace Dataset and tokenizes prompts.
    - Optionally handles images/videos via a ProcessorMixin.
    - Filters prompts over a max length.
    - Supports resuming from checkpoints.
    - Supports dynamic difficulty-based curriculum learning.

    Args:
        data_files (str or list): Path(s) to Parquet file(s).
        tokenizer (PreTrainedTokenizer): For the tokenization of text to token IDs.
        config (DictConfig): Options like cache_dir, prompt_key, max_prompt_length, truncation, etc.
        processor (ProcessorMixin, optional): Multimodal preprocessor for images/videos.
    """

    def __init__(
        self,
        data_files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        processor: Optional[ProcessorMixin] = None,
    ):
        super().__init__(data_files, tokenizer, config, processor)
        # self modified properties
        self.difficulty_high_threshold = config.get("difficulty_high_threshold", 0.51)  # keep samples with low < d(s) < high
        self.difficulty_low_threshold = config.get("difficulty_low_threshold", 0.99)
        self.mastery_threshold = config.get("mastery_threshold", 0.9)  # accuracy threshold for mastery in current step
        self.correctness_threshold = config.get("correctness_threshold", 0.5)  # threshold to consider a rollout correct

        self.dynamic_finished=False
        
        # Initialize difficulty tracker
        self.difficulty_tracker = DifficultyTracker(
            mastery_threshold=self.mastery_threshold,
        )
        
        # end self modified properties
        # self add code
        self._filter_by_difficulty()
        # end self add code

    #### self defined functions
    def _filter_by_difficulty(self):
        """
        Filter samples based on difficulty thresholds.
        Samples with difficulty between low and high thresholds stay in self.dataframe.
        Samples with difficulty below high threshold go to self.pending_dataframe.
        Samples with difficulty >= low threshold go to self.mastered_dataframe.
        """
        if not hasattr(self, 'dataframe') or len(self.dataframe) == 0:
            return
        
        filtered_dataframe = []
        pending_dataframe = []
        mastered_dataframe = []
        selected_indexes = []
        pending_indexes = []
        mastered_indexes = []
        idx = 0
        for sample in self.dataframe:
            difficulty = sample.get('extra_info', {}).get('difficulty', 0.0)
            sample['extra_info']['original_index'] = idx
            if self.difficulty_high_threshold < difficulty < self.difficulty_low_threshold:
                filtered_dataframe.append(sample)
                selected_indexes.append(idx)
            elif difficulty <= self.difficulty_high_threshold:
                pending_dataframe.append(sample)
                pending_indexes.append(idx)
            else:  # difficulty >= low_threshold
                mastered_dataframe.append(sample)
                mastered_indexes.append(idx)
            
            idx += 1
        
        self.selected_indexes = selected_indexes
        self.pending_indexes = pending_indexes
        self.mastered_indexes = mastered_indexes
        # Convert to datasets
        self.dataframe = datasets.Dataset.from_list(filtered_dataframe)
        self.pending_dataframe = datasets.Dataset.from_list(pending_dataframe)
        self.mastered_dataframe = datasets.Dataset.from_list(mastered_dataframe)
        
        logger.info(f"Difficulty filtering: {len(filtered_dataframe)} samples in training set, "
                   f"{len(pending_dataframe)} samples in pending set, "
                   f"{len(mastered_dataframe)} samples in mastered set")

    def _replace_marked_samples(self):
        """
        Replace samples marked for replacement with new samples from pending.
        Called at the end of each epoch.
        """
        marked_indices = self.difficulty_tracker.get_marked_indices()
        
        if len(marked_indices) == 0:
            return
        # Convert to list for manipulation
        dataframe_list = list(self.dataframe)
        
        # Remove samples from self.dataframe and collect them for mastered_dataframe
        remaining_dataframe = []
        removed_samples = []
        removed_count = 0
        for sample in dataframe_list:
            original_index = sample.get('extra_info', {}).get('original_index', -1)
            if original_index not in marked_indices:
                remaining_dataframe.append(sample)
            else:
                removed_samples.append(sample)
                removed_count += 1
        
        # Append removed samples to mastered_dataframe
        if removed_samples:
            mastered_list = list(self.mastered_dataframe) if hasattr(self, 'mastered_dataframe') else []
            mastered_list.extend(removed_samples)
            self.mastered_dataframe = datasets.Dataset.from_list(mastered_list)
        
        # Randomly sample same number of samples from self.pending_dataframe to add to self.dataframe
        num_to_add = removed_count
        pending_list = list(self.pending_dataframe)
        if len(pending_list) == 0:
            logger.info("No samples in pending set to add.")
            num_to_add = 0
            self.dynamic_finished=True
            return
        
        if num_to_add > len(pending_list):
            num_to_add = len(pending_list)
        
        samples_to_add = []
        if num_to_add > 0:
            sampled_indices = np.random.choice(len(pending_list), size=num_to_add, replace=False)
            samples_to_add = [pending_list[i] for i in sampled_indices]
            
            # Update pending_dataframe by removing the added samples
            remaining_pending = [pending_list[i] for i in range(len(pending_list)) if i not in sampled_indices]
            self.pending_dataframe = datasets.Dataset.from_list(remaining_pending)
            
            # Add sampled samples to dataframe
            remaining_dataframe.extend(samples_to_add)
        
        # Convert to datasets
        self.dataframe = datasets.Dataset.from_list(remaining_dataframe)
        
        # Record statistics and clear marked indices
        self.difficulty_tracker.record_replacement(removed_count)
        self.difficulty_tracker.clear_marked()
        
        logger.info(f"Epoch end replacement: removed {removed_count} mastered samples, "
                   f"added {len(samples_to_add)} new samples from pending. "
                   f"Training set: {len(self.dataframe)}, Pending set: {len(self.pending_dataframe)}, "
                   f"Mastered set: {len(self.mastered_dataframe)}")

    def remove_and_add_sample(self, selected_indexes: list[int]):
        """
        Remove samples from self.dataframe and random sample same number of samples from self.pending_dataframe to add to self.dataframe.
        Removed samples are appended to self.mastered_dataframe.
        Args:
            selected_indexes (list[int]): List of original indexes to remove from self.dataframe.
        """
        if not hasattr(self, 'dataframe') or len(self.dataframe) == 0:
            return
        
        if len(selected_indexes) == 0:
            return
        
        # Convert to list for manipulation
        dataframe_list = list(self.dataframe)
        
        # Remove samples from self.dataframe and collect them for mastered_dataframe
        remaining_dataframe = []
        removed_samples = []
        removed_count = 0
        for sample in dataframe_list:
            original_index = sample.get('extra_info', {}).get('original_index', -1)
            if original_index not in selected_indexes:
                remaining_dataframe.append(sample)
            else:
                removed_samples.append(sample)
                removed_count += 1
        
        # Append removed samples to mastered_dataframe
        if removed_samples:
            mastered_list = list(self.mastered_dataframe) if hasattr(self, 'mastered_dataframe') else []
            mastered_list.extend(removed_samples)
            self.mastered_dataframe = datasets.Dataset.from_list(mastered_list)
        
        # Randomly sample same number of samples from self.pending_dataframe to add to self.dataframe
        num_to_add = removed_count
        pending_list = list(self.pending_dataframe)
        
        if num_to_add > len(pending_list):
            num_to_add = len(pending_list)
        
        samples_to_add = []
        if num_to_add > 0:
            sampled_indices = np.random.choice(len(pending_list), size=num_to_add, replace=False)
            samples_to_add = [pending_list[i] for i in sampled_indices]
            
            # Update pending_dataframe by removing the added samples
            remaining_pending = [pending_list[i] for i in range(len(pending_list)) if i not in sampled_indices]
            self.pending_dataframe = datasets.Dataset.from_list(remaining_pending)
            
            # Add sampled samples to dataframe
            remaining_dataframe.extend(samples_to_add)
        
        # Convert to datasets
        self.dataframe = datasets.Dataset.from_list(remaining_dataframe)
        
        # Remove from tracker
        self.difficulty_tracker.remove_indices(selected_indexes)
        
        logger.info(f"Dynamic difficulty: removed {removed_count} mastered samples, "
                   f"added {len(samples_to_add)} new samples from pending. "
                   f"Training set: {len(self.dataframe)}, Pending set: {len(self.pending_dataframe)}, "
                   f"Mastered set: {len(self.mastered_dataframe)}")

    def on_batch_end(self, batch):
        """
        Called after each training batch to check current step accuracy and mark samples for replacement.
        Samples are marked but not replaced until the end of the epoch.
        
        Args:
            batch: The DataProto batch that was just processed
        """
        if self.dynamic_finished:
            return
        # Get the reward scores to determine correctness
        if "token_level_scores" in batch.batch:
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
        elif "rm_scores" in batch.batch:
            scores = batch.batch["rm_scores"].sum(-1).cpu().tolist()
        else:
            # No scores available, skip update
            return
        
        global_step = batch.meta_info.get("global_steps", 0)
        
        # Group scores by original_index to compute per-sample accuracy in this step
        index_to_scores: dict[int, list[float]] = defaultdict(list)
        
        for i, item in enumerate(batch):
            extra_info = item.non_tensor_batch.get("extra_info", {})
            original_index = extra_info.get("original_index", None)
            
            if original_index is not None:
                index_to_scores[original_index].append(scores[i])
        
        if len(index_to_scores) == 0:
            return
        
        # Check each sample's accuracy in this step and mark if above threshold
        newly_marked = []
        for original_index, score_list in index_to_scores.items():
            # Compute accuracy for this sample in current step
            correct_count = sum(1 for s in score_list if s > self.correctness_threshold)
            accuracy = correct_count / len(score_list)
            
            # If accuracy >= mastery_threshold, mark for replacement
            if accuracy >= self.mastery_threshold:
                self.difficulty_tracker.mark_for_replacement(original_index)
                newly_marked.append(original_index)
        
        if len(newly_marked) > 0:
            logger.info(f"Step {global_step}: marked {len(newly_marked)} samples for replacement "
                       f"(total marked this epoch: {len(self.difficulty_tracker.marked_for_replacement)})")

    def on_epoch_end(self):
        """
        Called at the end of each epoch to replace marked samples.
        """
        if self.dynamic_finished:
            return
        num_marked = len(self.difficulty_tracker.marked_for_replacement)
        if num_marked > 0:
            logger.info(f"Epoch end: replacing {num_marked} marked samples")
            self._replace_marked_samples()
        else:
            logger.info("Epoch end: no samples marked for replacement")

    def get_tracker_statistics(self) -> dict:
        """Get current statistics from the difficulty tracker."""
        stats = self.difficulty_tracker.get_statistics()
        stats.update({
            "training_set_size": len(self.dataframe),
            "pending_set_size": len(self.pending_dataframe),
            "mastered_set_size": len(self.mastered_dataframe),
        })
        return stats

    def save_tracker_state(self, path: str):
        """Save the difficulty tracker state."""
        self.difficulty_tracker.save(path)

    def load_tracker_state(self, path: str):
        """Load the difficulty tracker state."""
        return self.difficulty_tracker.load(path)

    #### end self defined functions
    
    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        return len(self.dataframe)

    def _total_len(self):
        return len(self.dataframe)+len(self.pending_dataframe)+len(self.mastered_dataframe)
    
    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict: dict = self.dataframe[item]
        messages = self._build_messages(row_dict)
        model_inputs = {}

        if self.processor is not None:
            from verl.utils.dataset.vision_utils import process_image, process_video

            raw_prompt = self.processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, **self.apply_chat_template_kwargs
            )
            multi_modal_data = {}

            images = None
            if self.image_key in row_dict and row_dict.get(self.image_key, None) is not None:
                images = [process_image(image) for image in row_dict.pop(self.image_key)]

                # due to the image key is "image" instead of "images" in vllm, we need to use "image" here
                # link: https://github.com/vllm-project/vllm/blob/3c545c0c3b98ee642373a308197d750d0e449403/vllm/multimodal/parse.py#L205
                multi_modal_data["image"] = images

            videos = None
            if self.video_key in row_dict and row_dict.get(self.video_key, None) is not None:
                videos = [process_video(video) for video in row_dict.pop(self.video_key)]

                # due to the video key is "video" instead of "videos" in vllm, we need to use "video" here
                # link: https://github.com/vllm-project/vllm/blob/3c545c0c3b98ee642373a308197d750d0e449403/vllm/multimodal/parse.py#L205
                multi_modal_data["video"] = [video.numpy() for video in videos]

            model_inputs = self.processor(text=[raw_prompt], images=images, videos=videos, return_tensors="pt")

            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

            if "second_per_grid_ts" in model_inputs:
                model_inputs.pop("second_per_grid_ts")

            # There's a trap here, multi_modal_inputs has to be a dict, not BatchFeature
            row_dict["multi_modal_data"] = multi_modal_data

            # We will do batch.union() in the trainer,
            # so we cannot have "multi_modal_inputs" in row_dict if rollout generates new multi_modal_inputs
            if self.return_multi_modal_inputs:
                row_dict["multi_modal_inputs"] = dict(model_inputs)

                # second_per_grid_ts isn't used for training, just for mrope
                row_dict["multi_modal_inputs"].pop("second_per_grid_ts", None)

        else:
            raw_prompt = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, **self.apply_chat_template_kwargs
            )
            model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "middle":
                left_half = self.max_prompt_length // 2
                right_half = self.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        # get prompts with chat template
        if self.return_full_prompt:
            row_dict["full_prompts"] = raw_prompt  # array of strings

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        tools_kwargs = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        interaction_kwargs = row_dict.get("extra_info", {}).get("interaction_kwargs", {})
        need_tools_kwargs = row_dict.get("extra_info", {}).get("need_tools_kwargs", self.need_tools_kwargs)
        if need_tools_kwargs and not tools_kwargs:
            logger.warning("tools_kwargs is empty for index {}, data source: {}", index, row_dict["data_source"])
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["interaction_kwargs"] = interaction_kwargs
        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()
