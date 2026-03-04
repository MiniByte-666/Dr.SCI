# Difficulty Tracker for Dynamic Difficulty-Based Curriculum Learning
#  - Tracks which samples need to be replaced based on current step accuracy
#  - Works together with DynamicDifficultyDataset to implement curriculum learning
import os
import pickle
from typing import Optional


class DifficultyTracker:
    """
    Track samples that need to be replaced based on current step accuracy.
    Used for dynamic difficulty-based curriculum learning.
    """
    
    def __init__(
        self,
        mastery_threshold: float = 0.9,
        save_path: Optional[str] = None,
    ):
        """
        Args:
            mastery_threshold: Accuracy threshold above which a sample is considered mastered
            save_path: Path to save/load tracker state
        """
        self.mastery_threshold = mastery_threshold
        self.save_path = save_path
        
        # Track indices marked for replacement (will be replaced at epoch end)
        self.marked_for_replacement: set[int] = set()
        
        # Statistics
        self.total_marked = 0
        self.total_replaced = 0
    
    def mark_for_replacement(self, original_index: int):
        """
        Mark a sample for replacement at the end of the epoch.
        
        Args:
            original_index: The unique identifier for the sample
        """
        self.marked_for_replacement.add(original_index)
    
    def batch_mark_for_replacement(self, original_indices: list[int]):
        """
        Mark multiple samples for replacement.
        
        Args:
            original_indices: List of original indices to mark
        """
        for idx in original_indices:
            self.mark_for_replacement(idx)
    
    def get_marked_indices(self) -> list[int]:
        """
        Get list of indices marked for replacement.
        
        Returns:
            List of original_indices marked for replacement
        """
        return list(self.marked_for_replacement)
    
    def clear_marked(self):
        """
        Clear the marked indices after replacement is done.
        """
        self.total_marked += len(self.marked_for_replacement)
        self.marked_for_replacement.clear()
    
    def record_replacement(self, num_replaced: int):
        """Record the number of samples that were actually replaced."""
        self.total_replaced += num_replaced
    
    def get_statistics(self) -> dict:
        """Get statistics about the tracked samples."""
        return {
            "num_currently_marked": len(self.marked_for_replacement),
            "total_marked": self.total_marked + len(self.marked_for_replacement),
            "total_replaced": self.total_replaced,
        }
    
    def save(self, path: Optional[str] = None):
        """Save tracker state to disk."""
        save_path = path or self.save_path
        if save_path is None:
            return
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        state = {
            "marked_for_replacement": self.marked_for_replacement,
            "mastery_threshold": self.mastery_threshold,
            "total_marked": self.total_marked,
            "total_replaced": self.total_replaced,
        }
        with open(save_path, 'wb') as f:
            pickle.dump(state, f)
    
    def load(self, path: Optional[str] = None):
        """Load tracker state from disk."""
        load_path = path or self.save_path
        if load_path is None or not os.path.exists(load_path):
            return False
        
        with open(load_path, 'rb') as f:
            state = pickle.load(f)
        
        self.marked_for_replacement = state.get("marked_for_replacement", set())
        self.mastery_threshold = state.get("mastery_threshold", self.mastery_threshold)
        self.total_marked = state.get("total_marked", 0)
        self.total_replaced = state.get("total_replaced", 0)
        return True
    
    def __len__(self):
        return len(self.marked_for_replacement)
