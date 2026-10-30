"""
Dataset loader and exploration script for Hugging Face:
Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified
"""

import os
from typing import Optional

def load_plant_dataset(split: str = "train", streaming: bool = False):
    """
    Load the Plant Diseases Image-Text Pairs dataset from Hugging Face.
    
    Args:
        split (str): Dataset split ('train', 'validation', 'test').
        streaming (bool): If True, streams the dataset without downloading the entire archive upfront.
        
    Returns:
        Dataset or IterableDataset
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' package is required. Install it using:\n"
            "pip install datasets huggingface_hub"
        )
    
    dataset_name = "Rady10/Plant-Dieseaes-Image-Text-Pairs-Classified"
    print(f"Loading '{dataset_name}' (split: {split}, streaming: {streaming})...")
    
    dataset = load_dataset(dataset_name, split=split, streaming=streaming)
    return dataset

def inspect_dataset_samples(num_samples: int = 3):
    """
    Fetch and print sample records from the dataset.
    """
    dataset = load_plant_dataset(split="train", streaming=True)
    
    print("\n--- Dataset Sample Inspection ---")
    for i, example in enumerate(dataset.take(num_samples)):
        print(f"\n[Sample #{i + 1}]")
        for key, value in example.items():
            if key == "image":
                print(f"  • {key}: <Image object: mode={value.mode}, size={value.size}>")
            else:
                # Print text / metadata
                text_preview = str(value)
                if len(text_preview) > 120:
                    text_preview = text_preview[:120] + "..."
                print(f"  • {key}: {text_preview}")

if __name__ == "__main__":
    inspect_dataset_samples()

