"""
(conda activate conch)
CONCH Full-Parameter Fine-tuning Script for Uveal Melanoma Classification
Updated to use full fine-tuning instead of LoRA for small dataset scenario

This program is the baseline for all the following experiment files in this folder

N~80 for UVM Dataset
Experiment #0: Zero-shot, base model classification on the 80 images
Experiment #1: 0% more generated data 
Experiment #2: 25% more generated data (80 real + 20 generated ~ 100 UVM + SYNTH & 100 SKCM)
Experiment #3: 75% more generated data (80 real + 60 generated ~ 140 UVM + SYNTH & 140 SKCM)
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from PIL import Image
from transformers import Trainer, TrainingArguments

import warnings
warnings.filterwarnings("ignore")

# CONCH imports
from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer, tokenize


# =============================================================================
# EVALUATION METRICS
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
# CUSTOM TRAINER FOR CONCH - FULL FINETUNING
# =============================================================================

class CONCHTrainer(Trainer):
    """
    Custom Trainer for CONCH with full parameter fine-tuning
    Uses proper contrastive learning with logit_scale
    """
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Custom loss computation matching CONCH's demo usage
        Full fine-tuning: all parameters are trainable
        """
        images = inputs.get("image")
        texts = inputs.get("text")
        
        # No need to access base_model - we're training the whole model
        # Encode image and text
        image_embeds = model.encode_image(images)
        text_embeds = model.encode_text(texts)
        
        # Normalize embeddings (CONCH expects normalized embeddings)
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)
        
        # Compute similarity with logit_scale
        logit_scale = model.logit_scale.exp()
        logits = (image_embeds @ text_embeds.T) * logit_scale
        
        # Contrastive loss: each image should match its corresponding text
        batch_size = len(images)
        labels = torch.arange(batch_size, device=logits.device)
        
        # Symmetric cross-entropy loss (image-to-text and text-to-image)
        loss_i2t = torch.nn.functional.cross_entropy(logits, labels)
        loss_t2i = torch.nn.functional.cross_entropy(logits.T, labels)
        loss = (loss_i2t + loss_t2i) / 2
        
        # Debug: Occasionally print loss values
        if torch.rand(1).item() < 0.02:  # 2% of batches
            print(f"  [Loss] i2t: {loss_i2t.item():.4f}, t2i: {loss_t2i.item():.4f}, avg: {loss.item():.4f}")
        
        # Return outputs in dict format
        outputs = {
            "logits": logits,
            "image_embeds": image_embeds,
            "text_embeds": text_embeds,
        }
        
        return (loss, outputs) if return_outputs else loss
    
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """
        Custom prediction step for evaluation
        """
        inputs = self._prepare_inputs(inputs)
        
        with torch.no_grad():
            loss = self.compute_loss(model, inputs, return_outputs=False)
            if loss is not None:
                loss = loss.detach()
            
        return (loss, None, None)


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
# Takes first N images alphabetically for deterministic selection
DATASET_LIMITS = {
    "skin cutaneous melanoma": 80,  # Take first 80 SKCM images
    "uveal melanoma": None,          # Use all UVM images (~80)
}

# Training hyperparameters for FULL FINE-TUNING
EPOCHS = 10  # Can train longer with full fine-tuning
BATCH_SIZE = 4  # Increased from 1 for better contrastive learning
GRADIENT_CHECKPOINTING = False  # CONCH doesn't support this
OPTIMIZER = "adamw_torch"  # Standard AdamW for full fine-tuning
LEARNING_RATE = 5e-6  # Lower LR for full fine-tuning (not 2e-5)
WEIGHT_DECAY = 0.01  # Add weight decay for regularization
LOGGING_STEPS = 20
EVAL_STEPS = 20
SAVE_STEPS = 20
EVAL_STRATEGY = "steps"
SAVE_STRATEGY = "steps"
METRIC_FOR_BEST_MODEL = "eval_loss"
LOAD_BEST_MODEL_AT_END = True
MAX_GRAD_NORM = 1.0
WARMUP_RATIO = 0.1  # Warmup for 10% of training
REMOVE_UNUSED_COLUMNS = False

# Disable wandb logging
os.environ["WANDB_DISABLED"] = "true"

# Class definitions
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
        Example: {"skin cutaneous melanoma": 80, "uveal melanoma": None}
        Takes first N images alphabetically if limit specified
    
    Expected structure:
    DATA_DIR/
        uveal melanoma/
            image1.png
        skin cutaneous melanoma/
            image2.png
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
    elif "skin" in label_normalized or "cutaneous" in label_normalized or "skcm" in label_normalized:
        prompt = "an H&E image of another type of melanoma"
    else:
        prompt = f"an H&E image of {sample['label']}"
    
    return {
        "image": sample["image"],
        "label": sample["label"],
        "prompt": prompt
    }


def prepare_datasets(load_method="folder_structure"):
    """
    Main function to prepare train/eval/test splits with stratification
    """
    print(f"\nLoading dataset using method: {load_method}")
    print(f"Dataset limits: {DATASET_LIMITS}")
    
    if load_method == "folder_structure":
        dataset = load_dataset_from_folder(limit_per_class=DATASET_LIMITS)
    else:
        raise ValueError(f"Unknown load_method: {load_method}")
    
    print(f"\nTotal loaded: {len(dataset)} images")
    
    if len(dataset) == 0:
        raise ValueError("No images loaded! Check your data directory and labels.")
    
    # Check class balance
    class_counts = {}
    for sample in dataset:
        label = sample["label"]
        class_counts[label] = class_counts.get(label, 0) + 1
    
    print("\n=== Class Distribution ===")
    for class_name, count in class_counts.items():
        percentage = (count / len(dataset)) * 100
        print(f"{class_name}: {count} images ({percentage:.1f}%)")
    print("=" * 30)
    
    # Split with stratification: 60% train, 20% eval, 20% test
    try:
        train_data, temp_data = train_test_split(
            dataset, 
            test_size=0.4, 
            random_state=42,
            stratify=[s["label"] for s in dataset]
        )
        eval_data, test_data = train_test_split(
            temp_data, 
            test_size=0.5, 
            random_state=42,
            stratify=[s["label"] for s in temp_data]
        )
    except ValueError:
        print("Warning: Not enough samples for stratified split, using regular split")
        train_data, temp_data = train_test_split(dataset, test_size=0.4, random_state=42)
        eval_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=42)
    
    print(f"\nTrain samples: {len(train_data)}")
    print(f"Eval samples: {len(eval_data)}")
    print(f"Test samples: {len(test_data)}")
    
    # Format datasets
    train_dataset = [format_data(sample) for sample in train_data]
    eval_dataset = [format_data(sample) for sample in eval_data]
    test_dataset = [format_data(sample) for sample in test_data]
    
    return train_dataset, eval_dataset, test_dataset


# =============================================================================
# MODEL SETUP - FULL FINETUNING
# =============================================================================

def setup_model_full_finetune():
    """
    Initialize CONCH model for FULL parameter fine-tuning
    No LoRA - all parameters will be trained
    """
    print("\nSetting up model for FULL fine-tuning...")
    
    # Load model and preprocessing
    model, preprocess = create_model_from_pretrained(MODEL_CFG, CHECKPOINT_PATH)
    
    # Move model to device
    model = model.to(device)
    
    # Set all parameters to trainable
    for param in model.parameters():
        param.requires_grad = True
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Trainable percentage: {100 * trainable_params / total_params:.2f}%")
    
    # Load tokenizer
    tokenizer = get_tokenizer()
    tokenizer.padding_side = "right"
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    print(f"✓ Model loaded successfully for FULL fine-tuning")
    
    return model, preprocess, tokenizer


# =============================================================================
# TRAINING
# =============================================================================

def create_collate_fn(tokenizer, preprocess):
    """
    Create collate function for batching with descriptive prompts
    """
    def collate_fn(examples):
        images = []
        prompts = []
        
        for example in examples:
            images.append(example["image"])
            prompts.append(example["prompt"])
        
        # Process images
        processed_images = torch.stack([preprocess(img) for img in images])
        
        # Tokenize prompts
        tokenized_prompts = tokenize(texts=prompts, tokenizer=tokenizer)
        
        return {
            "image": processed_images,
            "text": tokenized_prompts,
        }
    
    return collate_fn


def train_model(model, train_dataset, eval_dataset, tokenizer, preprocess):
    """
    Main training function for FULL fine-tuning
    """
    print("\nPreparing training with FULL parameter fine-tuning...")
    
    # Calculate total training steps
    num_train_samples = len(train_dataset)
    steps_per_epoch = num_train_samples // BATCH_SIZE
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    
    print(f"Training configuration:")
    print(f"  Samples: {num_train_samples}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps: {total_steps}")
    print(f"  Warmup steps: {warmup_steps}")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./output_full_finetuning_exp1_bin",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        logging_steps=LOGGING_STEPS,
        eval_steps=EVAL_STEPS,
        eval_strategy=EVAL_STRATEGY,
        save_strategy=SAVE_STRATEGY,
        save_steps=SAVE_STEPS,
        metric_for_best_model=METRIC_FOR_BEST_MODEL,
        load_best_model_at_end=LOAD_BEST_MODEL_AT_END,
        max_grad_norm=MAX_GRAD_NORM,
        warmup_steps=warmup_steps,
        remove_unused_columns=REMOVE_UNUSED_COLUMNS,
        optim=OPTIMIZER,
        report_to="none",
        save_total_limit=3,  # Keep 3 best checkpoints
        fp16=torch.cuda.is_available(),  # Use mixed precision if on GPU
    )
    
    # Create collate function
    collate_fn = create_collate_fn(tokenizer, preprocess)
    
    # Initialize trainer
    trainer = CONCHTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
    )
    
    # Initial evaluation
    print("\n" + "="*70)
    print("Running initial evaluation...")
    try:
        metrics = trainer.evaluate()
        print(f"Initial eval loss: {metrics.get('eval_loss', 'N/A'):.4f}")
    except Exception as e:
        print(f"Initial evaluation failed: {e}")
        print("Continuing with training...")
    print("="*70 + "\n")
    
    # Train
    print("Starting FULL fine-tuning...")
    print("Note: This will take longer than LoRA fine-tuning")
    trainer.train()
    
    # Save final model
    print("\nSaving fully fine-tuned model...")
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)
    
    print(f"✓ Model saved to {training_args.output_dir}")
    
    return trainer


# =============================================================================
# INFERENCE
# =============================================================================

def test_model(model, tokenizer, preprocess, test_dataset, num_samples=None):
    """
    Test using CONCH's proper inference method with comprehensive metrics
    """
    if num_samples is None:
        num_samples = len(test_dataset)
    
    print("\n" + "="*70)
    print(f"Testing fully fine-tuned model on {num_samples} images...")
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
    
    for i, sample in enumerate(test_dataset[:num_samples]):
        print(f"\n--- Sample {i+1}/{num_samples} ---")
        
        true_answer = sample["label"]
        print(f"True answer: {true_answer}")
        
        # Convert label to binary (0 = uveal, 1 = other)
        true_normalized = true_answer.replace("_", " ").lower()
        y_true_binary = 0 if "uveal" in true_normalized else 1
        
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
            
            # Display scores
            for cls, score in zip(CLASS_NAMES, sim_scores[0]):
                print(f"  Similarity with '{cls}': {score:.4f}")
            
            print(f"Model prediction: {predicted_class}")
            
            is_correct = y_true_binary == y_pred_binary
            print(f"Correct: {'✓' if is_correct else '✗'}")
            
            if is_correct:
                correct += 1
            total += 1
    
    # Compute comprehensive metrics
    print(f"\n{'='*70}")
    print("EVALUATION METRICS")
    print(f"{'='*70}")
    
    metrics = compute_classification_metrics(
        y_true=np.array(all_y_true),
        y_pred=np.array(all_y_pred),
        y_prob=np.array(all_y_prob),
        positive_label=0
    )
    
    # Print metrics
    print(f"\nOverall Performance:")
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
    print(f"Final Test Accuracy: {correct}/{total} = {100*correct/total:.1f}%")
    print(f"{'='*70}")
    
    return metrics


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """
    Main execution function for FULL fine-tuning
    """
    #Seed setting
    seed = 25
    torch.manual_seed(seed) # Keep this the same for reproducibility
    torch.cuda.manual_seed(seed)
    
    print("="*70)
    print("CONCH FULL Fine-tuning for Uveal Melanoma Classification")
    print("Training using full-parameter fine-tuning")
    print("="*70)
    print("\n")
    print("Using torch seed: ", seed)
    
    # Step 1: Prepare datasets
    try:
        train_dataset, eval_dataset, test_dataset = prepare_datasets(
            load_method="folder_structure"
        )
    except Exception as e:
        print(f"\nError loading dataset: {e}")
        print("\nPlease ensure your data is organized correctly:")
        print(f"  {DATA_DIR}/uveal melanoma/image.png")
        print(f"  {DATA_DIR}/skin cutaneous melanoma/image.png")
        return
    
    # Print sample
    print("\n--- Sample Training Example ---")
    print(f"Label: {train_dataset[0]['label']}")
    print(f"Prompt: {train_dataset[0]['prompt']}")
    
    # Step 2: Setup model for FULL fine-tuning
    try:
        model, preprocess, tokenizer = setup_model_full_finetune()
    except Exception as e:
        print(f"\nError loading model: {e}")
        print(f"Please ensure CONCH checkpoint exists at: {CHECKPOINT_PATH}")
        return
    
    # Step 3: Train (no LoRA needed)
    trainer = train_model(
        model, 
        train_dataset, 
        eval_dataset, 
        tokenizer, 
        preprocess
    )
    
    # Step 4: Test on all test samples and compute metrics
    metrics = test_model(model, tokenizer, preprocess, test_dataset)
    
    # Save metrics to file
    output_dir = "./metrics_exp1"
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = f"{output_dir}/test_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    
    print("\n" + "="*70)
    print("FULL fine-tuning complete!")
    print("="*70)


if __name__ == "__main__":
    main()