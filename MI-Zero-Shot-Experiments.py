"""
(conda activate conch)
CONCH Zero-Shot Evaluation for Uveal Melanoma Classification
Experiment #0: Baseline performance with NO fine-tuning

This evaluates the pre-trained CONCH model without any training
Uses the same evaluation metrics as fine-tuning experiments for fair comparison

N~80 for UVM Dataset, N~80 for SKCM Dataset
Balanced 50/50 split for fair evaluation
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from PIL import Image

import warnings
warnings.filterwarnings("ignore")

# CONCH imports
from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize


# =============================================================================
# EVALUATION METRICS (Same as fine-tuning script)
# =============================================================================

def compute_classification_metrics(y_true, y_pred, y_prob=None, positive_label=0):
    """
    Compute performance metrics for binary classification including:
    - Accuracy
    - Sensitivity (Recall)
    - Specificity
    - F1-score
    - ROC-AUC
    - PR-AUC (Average Precision)
    
    Parameters
    ----------
    y_true : array-like
        Ground truth binary labels (0 or 1).
    y_pred : array-like
        Binary predictions after thresholding.
    y_prob : array-like, optional
        Predicted probability/logit scores for the positive class.
    positive_label : int
        Label of interest (uveal melanoma = 0).
    
    Returns
    -------
    dict
        Dictionary containing all computed metrics.
    """

    # Convert PyTorch tensors to numpy arrays
    if hasattr(y_true, "detach"):
        y_true = y_true.detach().cpu().numpy()
    if hasattr(y_pred, "detach"):
        y_pred = y_pred.detach().cpu().numpy()
    if y_prob is not None and hasattr(y_prob, "detach"):
        y_prob = y_prob.detach().cpu().numpy()

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    # Metrics
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0)

    # Sensitivity = TP / (TP + FN)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    # Specificity = TN / (TN + FP)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # AUC metrics (None if no probability provided or only one class)
    try:
        roc_auc = roc_auc_score(y_true, y_prob) if y_prob is not None and len(np.unique(y_true)) > 1 else None
    except:
        roc_auc = None
    
    try:
        pr_auc = average_precision_score(y_true, y_prob) if y_prob is not None and len(np.unique(y_true)) > 1 else None
    except:
        pr_auc = None

    return {
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


# =============================================================================
# CONFIGURATION
# =============================================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Data paths
DATA_DIR = "../../data/wsi-images"
CHECKPOINT_PATH = "../../checkpoints/conch/pytorch_model.bin"

# Model configuration
MODEL_CFG = "conch_ViT-B-16"

# Dataset limits (set to None to use all images in a folder)
DATASET_LIMITS = {
    "skin_cutaneous_melanoma": 80,  # Take first 80 SKCM images
    "uveal_melanoma": None,          # Use all UVM images (~80)
}

# Class definitions (same as fine-tuning)
CLASS_NAMES = ["uveal melanoma", "other melanoma"]
CLASS_PROMPTS = [
    "an H&E image of uveal melanoma",
    "an H&E image of another type of melanoma"
]


# =============================================================================
# DATA PREPARATION
# =============================================================================

def load_dataset_from_folder(limit_per_class=None):
    """
    Load dataset based on folder structure
    
    Parameters
    ----------
    limit_per_class : dict, optional
        Dictionary mapping folder names to maximum number of images
        Example: {"skin_cutaneous_melanoma": 80, "uveal_melanoma": None}
        Takes first N images alphabetically if limit specified
    """
    dataset = []
    data_path = Path(DATA_DIR)
    
    # Get all subdirectories (assumed to be class names)
    class_folders = [f for f in data_path.iterdir() if f.is_dir()]
    
    if not class_folders:
        raise ValueError(f"No class folders found in {DATA_DIR}. "
                        "Please organize images into subfolders by class.")
    
    for class_folder in class_folders:
        class_name = class_folder.name
        
        # Get all image files and sort alphabetically for deterministic ordering
        image_files = sorted(
            list(class_folder.glob("*.png")) + list(class_folder.glob("*.jpg"))
        )
        
        total_available = len(image_files)
        
        # Debug: print what we found
        print(f"\nFound folder: '{class_name}' with {total_available} images")
        
        # Apply limit if specified for this class
        limit = None
        if limit_per_class:
            # Try exact match first
            if class_name in limit_per_class:
                limit = limit_per_class[class_name]
                print(f"  Exact match found in limits: {class_name} -> limit={limit}")
            else:
                # Try flexible matching (with/without underscores, spaces)
                normalized_name = class_name.replace("_", " ").lower()
                for key, val in limit_per_class.items():
                    normalized_key = key.replace("_", " ").lower()
                    if normalized_name == normalized_key:
                        limit = val
                        print(f"  Flexible match found: '{class_name}' matched '{key}' -> limit={limit}")
                        break
        
        # Apply the limit
        if limit is not None and len(image_files) > limit:
            print(f"  → Limiting: taking first {limit} of {total_available} images")
            image_files = image_files[:limit]
        elif limit is not None:
            print(f"  → Using all {total_available} images (limit={limit} not exceeded)")
        else:
            print(f"  → No limit specified, using all {total_available} images")
        
        for img_path in image_files:
            try:
                img = Image.open(img_path).convert("RGB")
                dataset.append({
                    "image_path": str(img_path),
                    "image": img,
                    "label": class_name.replace("_", " "),
                })
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    
    return dataset


def format_data(sample):
    """
    Format dataset for CONCH classification with descriptive prompts
    """
    label_normalized = sample["label"].replace("_", " ").lower()
    
    if "uveal" in label_normalized:
        prompt = "an H&E image of uveal melanoma"
        binary_label = "uveal melanoma"
    elif "skin" in label_normalized or "cutaneous" in label_normalized or "skcm" in label_normalized:
        prompt = "an H&E image of skin cutaneous melanoma"
        binary_label = "other melanoma"
    else:
        prompt = f"an H&E image of {sample['label']}"
        binary_label = "other melanoma"
    
    return {
        "image": sample["image"],
        "image_path": sample["image_path"],
        "original_label": sample["label"],
        "binary_label": binary_label,
        "prompt": prompt
    }


def load_evaluation_dataset():
    """
    Load and prepare the evaluation dataset
    Uses DATASET_LIMITS to control how many images from each class
    Takes first N images alphabetically for deterministic selection
    """
    print(f"\nLoading dataset from: {DATA_DIR}")
    print(f"Dataset limits: {DATASET_LIMITS}")
    
    # Load dataset with limits
    dataset = load_dataset_from_folder(limit_per_class=DATASET_LIMITS)
    
    print(f"\nTotal loaded: {len(dataset)} images")
    
    if len(dataset) == 0:
        raise ValueError("No images loaded! Check your data directory and labels.")
    
    # Check class balance
    class_counts = {}
    for sample in dataset:
        label = sample["label"]
        class_counts[label] = class_counts.get(label, 0) + 1
    
    print("\n=== Class Distribution (Raw Labels) ===")
    for class_name, count in class_counts.items():
        percentage = (count / len(dataset)) * 100
        print(f"{class_name}: {count} images ({percentage:.1f}%)")
    print("=" * 30)
    
    # Format all data for evaluation
    eval_dataset = [format_data(sample) for sample in dataset]
    
    # Check binary class distribution
    uveal_count = sum(1 for s in eval_dataset if s["binary_label"] == "uveal melanoma")
    other_count = len(eval_dataset) - uveal_count
    
    print(f"\n=== Binary Classification Distribution ===")
    print(f"Uveal melanoma: {uveal_count} images ({100*uveal_count/len(eval_dataset):.1f}%)")
    print(f"Other melanoma: {other_count} images ({100*other_count/len(eval_dataset):.1f}%)")
    print("=" * 30)
    
    return eval_dataset


# =============================================================================
# MODEL SETUP - NO TRAINING
# =============================================================================

def setup_pretrained_model():
    """
    Load pre-trained CONCH model without any modifications
    """
    print("\nLoading pre-trained CONCH model (zero-shot)...")
    
    # Load model and preprocessing
    model, preprocess = create_model_from_pretrained(MODEL_CFG, CHECKPOINT_PATH)
    
    # Move model to device
    model = model.to(device)
    
    # Set to evaluation mode
    model.eval()
    
    # Count parameters (for reference)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Load tokenizer
    tokenizer = get_tokenizer()
    
    print(f"✓ Pre-trained model loaded successfully (NO fine-tuning)")
    
    return model, preprocess, tokenizer


# =============================================================================
# ZERO-SHOT EVALUATION
# =============================================================================

def evaluate_zero_shot(model, tokenizer, preprocess, eval_dataset):
    """
    Evaluate pre-trained CONCH model without any training
    Uses same evaluation protocol as fine-tuning experiments
    """
    print("\n" + "="*70)
    print(f"ZERO-SHOT EVALUATION on {len(eval_dataset)} images")
    print("Pre-trained CONCH model (NO fine-tuning)")
    print("="*70)
    
    model.eval()
    
    # Tokenize all class prompts once
    tokenized_prompts = tokenize(texts=CLASS_PROMPTS, tokenizer=tokenizer).to(device)
    
    # Get text embeddings for all classes
    with torch.no_grad():
        text_embeds = model.encode_text(tokenized_prompts)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
    
    # Storage for metrics
    all_y_true = []
    all_y_pred = []
    all_y_prob = []
    
    correct = 0
    total = 0
    
    for i, sample in enumerate(eval_dataset):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"\nEvaluating sample {i+1}/{len(eval_dataset)}...")
        
        true_answer = sample["binary_label"]
        
        # Convert label to binary (0 = uveal, 1 = other)
        y_true_binary = 0 if true_answer == "uveal melanoma" else 1
        
        # Preprocess image
        image = sample["image"]
        image_tensor = preprocess(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            # Get image embedding
            image_embeds = model.encode_image(image_tensor)
            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
            
            # Compute similarity scores
            logit_scale = model.logit_scale.exp()
            sim_scores = (image_embeds @ text_embeds.T * logit_scale).softmax(dim=-1).cpu().numpy()
            
            # Get prediction
            pred_idx = sim_scores.argmax()
            predicted_class = CLASS_NAMES[pred_idx]
            
            # Store for metrics
            y_pred_binary = pred_idx
            y_prob_uveal = sim_scores[0][0]
            
            all_y_true.append(y_true_binary)
            all_y_pred.append(y_pred_binary)
            all_y_prob.append(y_prob_uveal)
            
            is_correct = y_true_binary == y_pred_binary
            
            if is_correct:
                correct += 1
            total += 1
            
            # Print detailed results for first 10 and last 10 samples
            if i < 10 or i >= len(eval_dataset) - 10:
                print(f"\n--- Sample {i+1}/{len(eval_dataset)} ---")
                print(f"True answer: {true_answer}")
                for cls, score in zip(CLASS_NAMES, sim_scores[0]):
                    print(f"  Similarity with '{cls}': {score:.4f}")
                print(f"Model prediction: {predicted_class}")
                print(f"Correct: {'✓' if is_correct else '✗'}")
    
    # Compute comprehensive metrics
    print(f"\n{'='*70}")
    print("ZERO-SHOT EVALUATION METRICS")
    print(f"{'='*70}")
    
    metrics = compute_classification_metrics(
        y_true=np.array(all_y_true),
        y_pred=np.array(all_y_pred),
        y_prob=np.array(all_y_prob),
        positive_label=0
    )
    
    # Print metrics
    print(f"\nOverall Performance (Pre-trained Model):")
    print(f"  Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  F1-Score:     {metrics['f1_score']:.4f}")
    print(f"  ROC-AUC:      {metrics['roc_auc']:.4f}" if metrics['roc_auc'] else "  ROC-AUC:      N/A")
    print(f"  PR-AUC:       {metrics['pr_auc']:.4f}" if metrics['pr_auc'] else "  PR-AUC:       N/A")
    
    print(f"\nUveal Melanoma Detection (Positive Class):")
    print(f"  Sensitivity:  {metrics['sensitivity']:.4f}  (TP / (TP + FN))")
    print(f"  Specificity:  {metrics['specificity']:.4f}  (TN / (TN + FP))")
    
    print(f"\nConfusion Matrix:")
    print(f"                    Predicted")
    print(f"                Uveal    Other")
    print(f"  Actual Uveal    {metrics['tp']:3d}      {metrics['fn']:3d}")
    print(f"         Other    {metrics['fp']:3d}      {metrics['tn']:3d}")
    
    print(f"\n  True Positives (TP):  {metrics['tp']} - Correctly identified uveal melanoma")
    print(f"  True Negatives (TN):  {metrics['tn']} - Correctly identified other melanoma")
    print(f"  False Positives (FP): {metrics['fp']} - Other melanoma misclassified as uveal")
    print(f"  False Negatives (FN): {metrics['fn']} - Uveal melanoma missed")
    
    print(f"\n{'='*70}")
    print(f"Final Zero-Shot Accuracy: {correct}/{total} = {100*correct/total:.1f}%")
    print(f"{'='*70}")
    
    return metrics


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """
    Main execution function for zero-shot evaluation
    """
    # Seed setting (same as fine-tuning for reproducibility)
    seed = 25
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    
    print("="*70)
    print("CONCH Zero-Shot Evaluation - Experiment #0")
    print("Baseline performance with NO fine-tuning")
    print("="*70)
    print("\n")
    print("Using torch seed: ", seed)
    
    # Step 1: Load evaluation dataset (no train/test split)
    try:
        eval_dataset = load_evaluation_dataset()
    except Exception as e:
        print(f"\nError loading dataset: {e}")
        print("\nPlease ensure your data is organized correctly:")
        print(f"  {DATA_DIR}/uveal_melanoma/image.png")
        print(f"  {DATA_DIR}/skin_cutaneous_melanoma/image.png")
        return
    
    # Print sample
    print("\n--- Sample Data Example ---")
    print(f"Original label: {eval_dataset[0]['original_label']}")
    print(f"Binary label: {eval_dataset[0]['binary_label']}")
    print(f"Prompt: {eval_dataset[0]['prompt']}")
    
    # Step 2: Load pre-trained model (no training)
    try:
        model, preprocess, tokenizer = setup_pretrained_model()
    except Exception as e:
        print(f"\nError loading model: {e}")
        print(f"Please ensure CONCH checkpoint exists at: {CHECKPOINT_PATH}")
        return
    
    # Step 3: Evaluate zero-shot performance
    metrics = evaluate_zero_shot(model, tokenizer, preprocess, eval_dataset)
    
    # Step 4: Save metrics to file
    output_dir = "./metrics_exp0_zeroshot"
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = f"{output_dir}/test_metrics.json"
    
    # Add metadata to metrics
    metrics_with_metadata = {
        "experiment": "exp0_zero_shot",
        "model": "CONCH_pretrained",
        "fine_tuned": False,
        "num_samples": len(eval_dataset),
        "seed": seed,
        "metrics": metrics
    }
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics_with_metadata, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    
    print("\n" + "="*70)
    print("Zero-shot evaluation complete!")
    print("="*70)
    
    # Print comparison reminder
    print("\n" + "="*70)
    print("COMPARISON NOTES:")
    print("="*70)
    print("This zero-shot baseline can be compared with:")
    print("  - Experiment #1: 0% synthetic data (fine-tuned)")
    print("  - Experiment #2: 25% synthetic data (fine-tuned)")
    print("  - Experiment #3: 75% synthetic data (fine-tuned)")
    print("\nAll experiments use the same evaluation metrics for fair comparison.")


if __name__ == "__main__":
    main()