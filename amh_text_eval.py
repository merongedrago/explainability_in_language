import pandas as pd
import numpy as np
from ollama import chat
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

# -------------------------------------------------------
# Categories
# -------------------------------------------------------
AMHARIC_CATEGORIES = ["ስፖርት", "ፖለቲካ", "ቢዝነስ", "መዝናኛ"]


# -------------------------------------------------------
# Utility: safely convert messy model outputs
# -------------------------------------------------------
def clean_number(x):
    """
    Safely convert model outputs to float.
    Handles:
    - numeric values
    - strings like "1-0.41"
    - bad values → return 0
    """
    if isinstance(x, (int, float)):
        return float(x)

    if isinstance(x, str):
        # Try direct parsing
        try:
            return float(x)
        except ValueError:
            pass

        # Handle strings like "1-0.41"
        if "-" in x:
            parts = x.split("-")
            try:
                return float(parts[-1])  # use last segment
            except ValueError:
                pass

    return 0.0


# -------------------------------------------------------
# Extract JSON from model output
# -------------------------------------------------------
def extract_json_from_text(text):
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None
    return None


# -------------------------------------------------------
# Predict probabilities using Ollama
# -------------------------------------------------------
def ollama_predict_proba(text, categories, model_name):
    prompt = f"""
You are a JSON API. The text is in Amharic.
Return ONLY valid JSON with probabilities for these categories:

Categories: {categories}

Text: "{text}"

Format exactly like:
{json.dumps({c: "<prob>" for c in categories})}
"""

    try:
        response = chat(
            model=model_name, messages=[{"role": "user", "content": prompt}]
        )
        output = response.message.content.strip()
    except Exception as e:
        print(f"[ERROR calling model {model_name}] {e}")
        return np.ones(len(categories)) / len(categories)

    proba_dict = extract_json_from_text(output)

    # Debug if JSON failed
    if proba_dict is None:
        print(f"[WARN] Could not extract JSON\nOutput:\n{output}\n")

        # fallback uniform distribution
        probs = np.ones(len(categories)) / len(categories)
    else:
        probs = np.array([clean_number(proba_dict.get(c, 0)) for c in categories])

        # Normalize
        total = probs.sum()
        if total > 0:
            probs = probs / total
        else:
            probs = np.ones(len(categories)) / len(categories)

    return probs


# -------------------------------------------------------
# Predict class label
# -------------------------------------------------------
def ollama_predict_class(text, categories, model_name):
    probs = ollama_predict_proba(text, categories, model_name)
    return categories[np.argmax(probs)]


# -------------------------------------------------------
# Process a single row for a single model
# -------------------------------------------------------
def process_single_prediction(row_idx, text, true_cat, model_name, categories):
    """Process one prediction and return results"""
    try:
        print(f"  → Processing row {row_idx} with model {model_name}...")
        pred = ollama_predict_class(text, categories, model_name)
        is_correct = pred == true_cat if pred is not None else False
        print(
            f"  ✓ Row {row_idx}, Model {model_name}: Predicted '{pred}' (Actual: '{true_cat}')"
        )
        return {
            "row_idx": row_idx,
            "model": model_name,
            "prediction": pred,
            "correct": is_correct,
        }
    except Exception as e:
        print(f"[ERROR] Model {model_name} failed on row {row_idx}: {e}")
        return {
            "row_idx": row_idx,
            "model": model_name,
            "prediction": None,
            "correct": False,
        }


# -------------------------------------------------------
# PARALLEL Evaluate accuracy for each model WITH CHECKPOINTING
# -------------------------------------------------------
def evaluate_models_parallel(
    df,
    text_column,
    label_column,
    categories,
    models,
    max_workers=4,
    checkpoint_file="checkpoint_predictions.csv",
    save_every=10,
):
    """
    Parallel evaluation of models with incremental saving.

    Args:
        max_workers: Number of parallel threads.
                     For Ollama, 2-4 is usually optimal depending on your GPU/CPU.
        checkpoint_file: File to save intermediate results
        save_every: Save to disk after every N predictions
    """
    # Initialize predictions dataframe
    checkpoint_df = df.copy()
    for model in models:
        checkpoint_df[f"pred_{model}"] = None

    # Try to load existing checkpoint
    import os

    if os.path.exists(checkpoint_file):
        print(f"Found existing checkpoint: {checkpoint_file}")
        response = input("Resume from checkpoint? (y/n): ").lower()
        if response == "y":
            checkpoint_df = pd.read_csv(checkpoint_file)
            print("Resumed from checkpoint!")

    all_tasks = []

    # Create all tasks, but skip already completed ones
    for idx, row in df.iterrows():
        text = row[text_column]
        true_cat = row[label_column]
        for model_name in models:
            # Check if this prediction already exists
            df_position = df.index.get_loc(idx)
            if checkpoint_df.iloc[df_position][f"pred_{model_name}"] is None or pd.isna(
                checkpoint_df.iloc[df_position][f"pred_{model_name}"]
            ):
                all_tasks.append((idx, text, true_cat, model_name))

    if not all_tasks:
        print("All predictions already complete!")
        predictions = {m: checkpoint_df[f"pred_{m}"].tolist() for m in models}
        results = {m: [] for m in models}

        for idx, row in df.iterrows():
            df_position = df.index.get_loc(idx)
            true_cat = row[label_column]
            for model in models:
                pred = checkpoint_df.iloc[df_position][f"pred_{model}"]
                results[model].append(pred == true_cat if pred is not None else False)

        accuracy = {m: sum(results[m]) / len(results[m]) for m in models}
        return accuracy, predictions

    print(f"Processing {len(all_tasks)} predictions with {max_workers} workers...")
    print(f"Saving checkpoint every {save_every} predictions...")

    # Process in parallel
    completed_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_task = {
            executor.submit(
                process_single_prediction, idx, text, true_cat, model, categories
            ): (idx, model)
            for idx, text, true_cat, model in all_tasks
        }

        # Collect results as they complete
        for i, future in enumerate(as_completed(future_to_task), 1):
            result = future.result()

            # Update checkpoint dataframe
            model_name = result["model"]
            row_idx = result["row_idx"]
            df_position = df.index.get_loc(row_idx)
            checkpoint_df.at[df_position, f"pred_{model_name}"] = result["prediction"]

            completed_count += 1

            # Save checkpoint periodically
            if completed_count % save_every == 0 or completed_count == len(all_tasks):
                checkpoint_df.to_csv(checkpoint_file, index=False)
                print(
                    f"✓ Checkpoint saved: {completed_count}/{len(all_tasks)} predictions completed"
                )
            elif completed_count % 5 == 0:
                print(f"Progress: {completed_count}/{len(all_tasks)} predictions...")

    # Final save
    checkpoint_df.to_csv(checkpoint_file, index=False)
    print(f"\n✓ All predictions saved to {checkpoint_file}")

    # Organize results by model
    predictions = {m: checkpoint_df[f"pred_{m}"].tolist() for m in models}
    results = {m: [] for m in models}

    for idx, row in df.iterrows():
        df_position = df.index.get_loc(idx)
        true_cat = row[label_column]
        for model in models:
            pred = checkpoint_df.iloc[df_position][f"pred_{model}"]
            results[model].append(pred == true_cat if pred is not None else False)

    accuracy = {m: sum(results[m]) / len(results[m]) for m in models}
    return accuracy, predictions


# -------------------------------------------------------
# BATCHED Evaluate (process multiple rows per model call)
# -------------------------------------------------------
def evaluate_models_batched(
    df, text_column, label_column, categories, models, batch_size=10
):
    """
    Alternative approach: send multiple texts to model at once.
    Note: This requires modifying the prompt to handle multiple texts.
    May not work well with all models.
    """
    results = {m: [] for m in models}
    predictions = {m: [] for m in models}

    for model_name in models:
        print(f"\nProcessing model: {model_name}")

        # Process in batches
        for i in range(0, len(df), batch_size):
            batch = df.iloc[i : i + batch_size]
            print(f"  Batch {i//batch_size + 1}/{(len(df)-1)//batch_size + 1}")

            for _, row in batch.iterrows():
                text = row[text_column]
                true_cat = row[label_column]

                try:
                    pred = ollama_predict_class(text, categories, model_name)
                except Exception as e:
                    print(f"[ERROR] Model {model_name} failed: {e}")
                    pred = None

                predictions[model_name].append(pred)
                results[model_name].append(
                    pred == true_cat if pred is not None else False
                )

    accuracy = {m: sum(results[m]) / len(results[m]) for m in models}
    return accuracy, predictions


# -------------------------------------------------------
# Main execution
# -------------------------------------------------------

splits = {"train": "train.csv", "test": "test.csv"}
full_df = pd.read_csv(
    "hf://datasets/israel/Amharic-News-Text-classification-Dataset/" + splits["test"]
)
df = full_df[full_df["category"].isin(AMHARIC_CATEGORIES)]

# SMART SAMPLING: Filter for articles with word_len > 10, then take 100 shortest
# This gives us meaningful articles that process fastest
n_samples = 100
min_word_len = 10

# Filter for minimum length
df_filtered = df[df["word_len"] > min_word_len].copy()

# Sort by word_len and take the shortest n_samples
test_df = df_filtered.nsmallest(n_samples, "word_len").reset_index(drop=True)

print(f"Loaded {len(df)} rows total.")
print(f"Filtered to {len(df_filtered)} rows with word_len > {min_word_len}")
print(f"Selected {len(test_df)} shortest articles for testing.")
print(
    f"Word length range: {test_df['word_len'].min()} - {test_df['word_len'].max()} words"
)
print(f"Average word length: {test_df['word_len'].mean():.1f} words\n")

# models = ["gemma3", "deepseek-r1", "mistral", "qwen3-vl"]
models = ["gemma3", "deepseek-r1", "mistral"]
print("=" * 60)
print("CHECKING OLLAMA MODELS")
print("=" * 60)
# Test if models are available
import subprocess

try:
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    print("Available Ollama models:")
    print(result.stdout)
except Exception as e:
    print(f"WARNING: Could not check Ollama models: {e}")
    print("Make sure Ollama is running!")
print("=" * 60)

# Choose your approach:

# OPTION 1: PARALLEL processing (RECOMMENDED - even for CPU!)
# For CPU with 32GB RAM: max_workers=3 is optimal, can try 4
# Monitor RAM usage - if it stays below 80%, you're good!
print("=== USING PARALLEL PROCESSING WITH CHECKPOINTING ===\n")
print("Configuration: 32GB RAM, CPU-only")
print("Using max_workers=3 (optimal for your system)")
print("Tip: Monitor RAM with 'htop' or Task Manager. If RAM < 80%, try max_workers=4\n")

accuracy_scores, predictions = evaluate_models_parallel(
    test_df,
    text_column="headline",
    label_column="category",
    categories=AMHARIC_CATEGORIES,
    models=models,
    max_workers=3,  # OPTIMIZED for 32GB RAM + CPU
    checkpoint_file="checkpoint_predictions.csv",
    save_every=10,  # Save every 10 predictions
)

# OPTION 2: BATCHED processing (uncomment to use)
# print("=== USING BATCHED PROCESSING ===\n")
# accuracy_scores, predictions = evaluate_models_batched(
#     test_df,
#     text_column="headline",
#     label_column="category",
#     categories=AMHARIC_CATEGORIES,
#     models=models,
#     batch_size=10
# )

print("\n=== MODEL ACCURACY RESULTS ===")
for model_name, acc in accuracy_scores.items():
    print(f"{model_name}: accuracy = {acc:.3f}, error = {1 - acc:.3f}")

# Save predictions
for m in models:
    print(f"Saving predictions of model {m}")
    test_df[f"pred_{m}"] = predictions[m]

test_df.to_csv("model_predictions_output.csv", index=False)
print("\nSaved predictions to 'model_predictions_output.csv'.")
