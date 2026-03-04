# This script implements a chunked version to select SFT data for Exploration Expanding SFT:
#  - Process data in chunks to save memory
#  - Within each chunk, select samples that introduce the most novel n-grams compared to previously selected data
#  - Include an early stopping mechanism if no more novel n-grams can be introduced
from typing import List, Dict, Set
import numpy as np
from tqdm import tqdm
import os
import datasets
from datasets import load_dataset
import jsonlines
import random
import nltk
import argparse
import gc
import pickle

def read_jsonl_data(path_and_name):
    data = []
    with open(path_and_name, 'r', encoding="utf-8") as fd:
        for l in jsonlines.Reader(fd):
            data.append(l)
    return data

def write_jsonl_data(items, path_and_name):
    with jsonlines.open(path_and_name, 'w') as writer:
        writer.write_all(items)

def extract_content(messages, role):
    """Extract content from messages based on role."""
    for msg in messages:
        if msg['role']==role:
            return msg['content']
    assert False, "Role not found"


def get_ngrams(text: str, n: int = 4) -> Set[str]:
    """Extract n-grams from text using nltk word_tokenize (word-based, not token ids)."""
    words = nltk.word_tokenize(text.lower())
    return set(' '.join(words[i:i+n]) for i in range(len(words)-n+1))


def select_diverse_samples_from_chunk(
    data: List[str], 
    target_size: int, 
    n_gram: int = 4,
    global_seen_ngrams: Set[str] = None
) -> (List[int], Set[str]):
    """
    Select diverse samples from a single chunk.
    
    Args:
        data: List of text samples in this chunk
        target_size: Number of samples to select from this chunk
        n_gram: N-gram size
        global_seen_ngrams: N-grams already seen from previous chunks
    
    Returns:
        selected_indices: Indices of selected samples within this chunk
        newly_seen_ngrams: All n-grams covered by selected samples
    """
    if global_seen_ngrams is None:
        global_seen_ngrams = set()
    
    print(f"Processing chunk with {len(data)} samples to select {target_size} diverse ones...")
    
    # 1. Extract n-grams for all samples in this chunk
    sample_ngrams = []
    for i, text in enumerate(tqdm(data, desc="Extracting n-grams")):
        ngrams = get_ngrams(text, n_gram)
        sample_ngrams.append(ngrams)
    
    # 2. Calculate initial novelty scores (excluding globally seen n-grams)
    novelty_scores = []
    for ngrams in tqdm(sample_ngrams, desc="Calculating novelty scores"):
        novel_ngrams = ngrams - global_seen_ngrams
        novelty_scores.append(len(novel_ngrams))
    
    is_selected = [False] * len(data)
    selected_indices = []
    local_seen_ngrams = set()  # Track n-grams covered in this chunk
    
    pbar = tqdm(total=target_size, desc="Selecting diverse samples")
    while len(selected_indices) < target_size:
        # Find the unselected sample with the highest novelty score
        best_sample_idx = -1
        max_novelty = -1
        for i in range(len(data)):
            if not is_selected[i] and novelty_scores[i] > max_novelty:
                max_novelty = novelty_scores[i]
                best_sample_idx = i
        
        if best_sample_idx == -1 or max_novelty <= 0:
            print(f"\nEarly stopping: No more novel {n_gram}-grams can be introduced.")
            print(f"Selected {len(selected_indices)} samples before reaching target size of {target_size}")
            break

        # Select the best sample
        selected_indices.append(best_sample_idx)
        is_selected[best_sample_idx] = True
        pbar.update(1)

        # Update seen n-grams
        newly_covered = sample_ngrams[best_sample_idx] - global_seen_ngrams - local_seen_ngrams
        local_seen_ngrams.update(newly_covered)
        
        # Recalculate novelty scores periodically
        if len(selected_indices) % 100 == 0:
            combined_seen = global_seen_ngrams | local_seen_ngrams
            for i in range(len(data)):
                if not is_selected[i]:
                    novel_ngrams = sample_ngrams[i] - combined_seen
                    novelty_scores[i] = len(novel_ngrams)

    pbar.close()
    
    print(f"  Selected {len(selected_indices)} samples from this chunk")
    print(f"  New n-grams covered: {len(local_seen_ngrams)}")
    
    # Clean up
    del sample_ngrams
    del novelty_scores
    gc.collect()
    
    return selected_indices, local_seen_ngrams


def visualize_ngram_progress(chunk_stats: List[Dict], target_size: int):
    """
    Visualize the progress of novel n-gram discovery across chunks.
    
    Args:
        chunk_stats: List of dictionaries containing statistics for each chunk
        target_size: Target number of samples to select
    """
    print("\n" + "="*70)
    print("N-GRAM DIVERSITY PROGRESS VISUALIZATION")
    print("="*70)
    
    # Find max value for scaling
    max_ngrams = max(stat['novel_ngrams'] for stat in chunk_stats)
    max_bar_width = 50
    
    print(f"\nNovel n-grams discovered per chunk:")
    print("-" * 70)
    
    for i, stat in enumerate(chunk_stats):
        chunk_num = i + 1
        novel_count = stat['novel_ngrams']
        selected_count = stat['selected_samples']
        repetition_rate = stat['repetition_rate']
        
        # Calculate bar length
        if max_ngrams > 0:
            bar_length = int((novel_count / max_ngrams) * max_bar_width)
        else:
            bar_length = 0
        
        bar = "█" * bar_length
        
        print(f"Chunk {chunk_num:2d}: {bar} {novel_count:,} n-grams ({selected_count:,} samples, rep: {repetition_rate:.2%})")
    
    print("-" * 70)
    
    # Summary statistics
    total_novel = sum(stat['novel_ngrams'] for stat in chunk_stats)
    total_selected = sum(stat['selected_samples'] for stat in chunk_stats)
    avg_novel_per_chunk = total_novel / len(chunk_stats)
    avg_repetition_rate = sum(stat['repetition_rate'] for stat in chunk_stats) / len(chunk_stats)
    
    print(f"\nSummary:")
    print(f"  Total unique n-grams discovered: {total_novel:,}")
    print(f"  Average n-grams per chunk: {avg_novel_per_chunk:,.1f}")
    print(f"  Total samples selected: {total_selected:,} / {target_size:,}")
    print(f"  Selection coverage: {total_selected/target_size*100:.1f}%")
    print(f"  Average repetition rate: {avg_repetition_rate:.2%}")
    
    # Diminishing returns analysis
    print(f"\nDiminishing returns analysis:")
    for i, stat in enumerate(chunk_stats):
        chunk_num = i + 1
        ngrams_per_sample = stat['novel_ngrams'] / stat['selected_samples'] if stat['selected_samples'] > 0 else 0
        print(f"  Chunk {chunk_num}: {ngrams_per_sample:.1f} novel n-grams per sample")
    
    # Repetition rate progression
    print(f"\nRepetition rate progression:")
    for i, stat in enumerate(chunk_stats):
        chunk_num = i + 1
        repetition_rate = stat['repetition_rate']
        bar_length = int(repetition_rate * 50)
        bar = "▓" * bar_length
        print(f"  Chunk {chunk_num}: {bar} {repetition_rate:.2%}")
    
    print("="*70 + "\n")


def select_diverse_samples_chunked(
    data: List[str], 
    target_size: int = 10000, 
    n_gram: int = 4,
    num_chunks: int = 4,
    checkpoint_dir: str = None
) -> List[int]:
    """
    Select diverse samples by processing data in chunks to save memory.
    
    Args:
        data: Full list of text samples
        target_size: Total number of samples to select
        n_gram: N-gram size
        num_chunks: Number of chunks to split data into
        checkpoint_dir: Directory to save intermediate results
    
    Returns:
        List of selected indices (in original data indexing)
    """
    print(f"Chunked diversity selection: {len(data)} samples -> {target_size} diverse samples")
    print(f"Splitting into {num_chunks} chunks")
    
    # Create checkpoint directory if specified
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Calculate chunk sizes and target sizes per chunk
    chunk_size = len(data) // num_chunks
    target_per_chunk = target_size // num_chunks
    
    all_selected_indices = []
    global_seen_ngrams = set()
    chunk_stats = []  # Track statistics for visualization
    
    for chunk_idx in range(num_chunks):
        print(f"\n{'='*50}")
        print(f"Processing chunk {chunk_idx + 1}/{num_chunks}")
        print(f"{'='*50}")
        
        # Determine chunk boundaries
        start_idx = chunk_idx * chunk_size
        if chunk_idx == num_chunks - 1:
            # Last chunk takes all remaining data
            end_idx = len(data)
            # Last chunk may need to select more to reach target
            remaining_target = target_size - len(all_selected_indices)
            chunk_target = remaining_target
        else:
            end_idx = start_idx + chunk_size
            chunk_target = target_per_chunk
        
        chunk_data = data[start_idx:end_idx]
        print(f"Chunk range: [{start_idx}, {end_idx}), size: {len(chunk_data)}")
        print(f"Target for this chunk: {chunk_target}")
        print(f"Global seen n-grams so far: {len(global_seen_ngrams)}")
        
        # Process this chunk
        chunk_selected_indices, chunk_seen_ngrams = select_diverse_samples_from_chunk(
            data=chunk_data,
            target_size=chunk_target,
            n_gram=n_gram,
            global_seen_ngrams=global_seen_ngrams
        )
        
        # Convert chunk-local indices to global indices
        global_indices = [start_idx + idx for idx in chunk_selected_indices]
        all_selected_indices.extend(global_indices)
        
        # Calculate repetition rate for selected samples in this chunk
        print(f"Calculating repetition rate for selected samples...")
        total_ngrams_count = 0
        novel_ngrams_in_selected = set()
        
        for local_idx in chunk_selected_indices:
            sample_ngrams = get_ngrams(chunk_data[local_idx], n_gram)
            total_ngrams_count += len(sample_ngrams)
            # Only count n-grams that are novel (not in global_seen_ngrams before this chunk)
            novel_in_sample = sample_ngrams - global_seen_ngrams
            novel_ngrams_in_selected.update(novel_in_sample)
        
        novel_count_in_selected = len(novel_ngrams_in_selected)
        repetition_rate = 1 - (novel_count_in_selected / total_ngrams_count) if total_ngrams_count > 0 else 0
        
        print(f"  Total n-grams in selected samples: {total_ngrams_count:,}")
        print(f"  Novel n-grams in selected samples: {novel_count_in_selected:,}")
        print(f"  Repetition rate: {repetition_rate:.2%}")
        
        # Update global seen n-grams
        prev_ngram_count = len(global_seen_ngrams)
        global_seen_ngrams.update(chunk_seen_ngrams)
        novel_ngrams_in_chunk = len(global_seen_ngrams) - prev_ngram_count
        
        # Store chunk statistics
        chunk_stats.append({
            'chunk_idx': chunk_idx,
            'selected_samples': len(chunk_selected_indices),
            'novel_ngrams': novel_ngrams_in_chunk,
            'cumulative_ngrams': len(global_seen_ngrams),
            'repetition_rate': repetition_rate,
            'total_ngrams_in_selected': total_ngrams_count,
            'novel_ngrams_in_selected': novel_count_in_selected
        })
        
        # Save checkpoint
        if checkpoint_dir:
            checkpoint_path = os.path.join(checkpoint_dir, f"chunk_{chunk_idx}_checkpoint.pkl")
            with open(checkpoint_path, 'wb') as f:
                pickle.dump({
                    'chunk_idx': chunk_idx,
                    'selected_indices': global_indices,
                    'num_seen_ngrams': len(global_seen_ngrams)
                }, f)
            print(f"Checkpoint saved to {checkpoint_path}")
        
        # Force garbage collection between chunks
        del chunk_data
        del chunk_selected_indices
        del chunk_seen_ngrams
        gc.collect()
        
        print(f"Total selected so far: {len(all_selected_indices)}")
        print(f"Novel n-grams in this chunk: {novel_ngrams_in_chunk:,}")
    
    print(f"\n{'='*50}")
    print(f"Final statistics:")
    print(f"  Requested target size: {target_size}")
    print(f"  Actually selected: {len(all_selected_indices)}")
    print(f"  Coverage: {len(all_selected_indices)/target_size*100:.1f}%")
    print(f"  Total unique n-grams covered: {len(global_seen_ngrams)}")
    print(f"{'='*50}")
    
    return all_selected_indices, chunk_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="4-gram diversity filtering (chunked version)")
    parser.add_argument("--role", type=str, default="user", choices=["user", "assistant"], 
                        help="'user' for question, 'assistant' for answer")
    parser.add_argument("--target_size", type=int, default=10000, 
                        help="Number of diverse samples to select")
    parser.add_argument("--n_gram", type=int, default=4, 
                        help="N-gram size for diversity filtering")
    parser.add_argument("--num_chunks", type=int, default=4, 
                        help="Number of chunks to split data into")
    parser.add_argument("--input_path", type=str,
                        help="Input JSONL file path")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                        help="Directory to save intermediate checkpoints")
    args = parser.parse_args()

    role = args.role
    target_size = args.target_size
    n_gram = args.n_gram
    num_chunks = args.num_chunks
    input_path = args.input_path

    # Load your dataset
    print(f"Loading dataset from {input_path}...")
    datasetlines = read_jsonl_data(input_path)
    print(f"Loaded {len(datasetlines)} samples")
    
    data = [extract_content(line['messages'], role) for line in datasetlines]

    # Set up checkpoint directory
    checkpoint_dir = args.checkpoint_dir
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(os.path.dirname(input_path), "diversity_checkpoints")

    # Select diverse samples using chunked processing
    diverse_indices, chunk_stats = select_diverse_samples_chunked(
        data=data, 
        target_size=target_size, 
        n_gram=n_gram,
        num_chunks=num_chunks,
        checkpoint_dir=checkpoint_dir
    )
    
    # Save results
    print(f"\nWriting {len(diverse_indices)} selected samples to output...")
    selected_data = [datasetlines[i] for i in diverse_indices]
    output_path = os.path.join(
        os.path.dirname(input_path), 
        f"{os.path.basename(input_path).split('.')[0]}_diverse_{n_gram}gram_{len(diverse_indices)}_actual_{role}_chunked.jsonl"
    )
    write_jsonl_data(selected_data, output_path)
    print(f"Successfully saved {len(selected_data)} diverse samples to {output_path}")
    
    # Also save the indices for reference
    indices_path = os.path.join(
        os.path.dirname(input_path),
        f"{os.path.basename(input_path).split('.')[0]}_diverse_{n_gram}gram_{len(diverse_indices)}_indices_laji.json"
    )
    import json
    with open(indices_path, 'w') as f:
        json.dump(diverse_indices, f)
    print(f"Indices saved to {indices_path}")
    
    # Visualize n-gram progress
    visualize_ngram_progress(chunk_stats, target_size)