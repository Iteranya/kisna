#!/usr/bin/env python3
"""
LoRA Fast Rotation Transfer: Donor → Recipient (Personality Transfer)
Optimized for budget GPUs (T4 / V100 / A100 / RTX 3090/4090).
"""

import os
import gc
import shutil
import torch
import torch.nn.functional as F
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

# ============================================================================
# CONFIG (Tuned for cheap & fast runs)
# ============================================================================
MODEL_DONOR = os.environ.get("MODEL_DONOR", "Qwen/Qwen2.5-0.5B")
MODEL_RECIPIENT = os.environ.get("MODEL_RECIPIENT", "Qwen/Qwen2.5-7B")
DATASETS = ["ArsParadox/Kisna-Assist-1k", "ArsParadox/Kisna-Sovl-1k"]
OUTPUT_DIR = "./kisna_lora_transfer"

LORA_RANK = 16          # 16 is lightweight and fast to rotate
LORA_ALPHA = 32
EPOCHS_DONOR = 3        # Fast personality adaptation
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 3e-4
MAX_LEN = 512           # Keeps training fast and memory usage minimal
NUM_CALIB_SAMPLES = 32  # 32 samples is plenty to compute orthogonal alignment
SEED = 42

torch.manual_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# LOAD & FORMAT DATASETS
# ============================================================================
def load_and_format_datasets():
    all_data = []
    for ds_name in DATASETS:
        try:
            ds = load_dataset(ds_name, split="train")
            print(f"Loaded {ds_name}: {len(ds)} rows")
            for row in ds:
                messages = row.get("messages", [])
                formatted = [
                    {"role": "user" if m.get("from") == "user" else "assistant", 
                     "content": m.get("value", "")}
                    for m in messages if m.get("from") in ["user", "assistant"]
                ]
                if len(formatted) >= 2:
                    all_data.append({"messages": formatted})
        except Exception as e:
            print(f"Warning: Failed to load {ds_name} ({e}). Skipping.")
            
    if not all_data:
        # Fallback dummy data for sanity checking if remote datasets are unreachable
        print("Using dummy fallback conversation.")
        all_data = [{"messages": [{"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "I am Kisna."}]}] * 50
    return all_data

conversations = load_and_format_datasets()
tokenizer = AutoTokenizer.from_pretrained(MODEL_DONOR, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def apply_template(examples):
    texts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        for m in examples["messages"]
    ]
    return {"text": texts}

ds = Dataset.from_list(conversations).map(apply_template, batched=True, remove_columns=["messages"])
tokenized_ds = ds.map(
    lambda e: tokenizer(e["text"], truncation=True, max_length=MAX_LEN),
    batched=True,
    remove_columns=["text"]
)

split_ds = tokenized_ds.train_test_split(test_size=min(NUM_CALIB_SAMPLES, int(len(tokenized_ds) * 0.2)), seed=SEED)
train_ds = split_ds["train"]
calib_ds = split_ds["test"].select(range(min(NUM_CALIB_SAMPLES, len(split_ds["test"]))))
print(f"Train samples: {len(train_ds)} | Calibration samples: {len(calib_ds)}")

# ============================================================================
# HELPER FUNCTIONS (Layers, Residuals, Procrustes)
# ============================================================================
def get_model_layers(model):
    """Safely extracts the transformer layer list."""
    base = getattr(model, "model", model)
    if hasattr(base, "base_model"):
        base = getattr(base.base_model, "model", base.base_model)
    return getattr(base, "layers", getattr(base, "decoder", None).layers)

def get_residual_streams(model, dataset, layer_indices):
    """Hooks residual stream representations on calibration data."""
    model.eval()
    layers = get_model_layers(model)
    residuals = {idx: [] for idx in layer_indices}

    def make_hook(idx):
        def hook(m, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            # Mean pool across non-padding tokens
            mask = current_mask.unsqueeze(-1).to(hidden.device)
            sum_hidden = (hidden * mask).sum(dim=1)
            mean_hidden = sum_hidden / mask.sum(dim=1).clamp(min=1)
            residuals[idx].append(mean_hidden.detach().cpu())
        return hook

    handles = [layers[i].register_forward_hook(make_hook(i)) for i in layer_indices]
    loader = DataLoader(dataset, batch_size=2, collate_fn=DataCollatorForLanguageModeling(tokenizer, mlm=False))

    with torch.no_grad():
        for batch in loader:
            current_mask = batch["attention_mask"]
            _ = model(input_ids=batch["input_ids"].to(model.device), attention_mask=current_mask.to(model.device))

    for h in handles:
        h.remove()

    return {idx: torch.cat(residuals[idx], dim=0).float() for idx in layer_indices}

def fit_procrustes(Z_src, Z_tgt):
    """Orthogonal Procrustes: R = U @ V^T from SVD(Z_tgt^T @ Z_src)."""
    mu_src, mu_tgt = Z_src.mean(dim=0), Z_tgt.mean(dim=0)
    Z_src_c = Z_src - mu_src
    Z_tgt_c = Z_tgt - mu_tgt

    # Z_tgt^T @ Z_src -> shape: (d_tgt, d_src)
    M = Z_tgt_c.T @ Z_src_c
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    R = U @ Vt  # Shape: (d_tgt, d_src)
    s = Z_tgt_c.norm() / ((Z_src_c @ R.T).norm().clamp(min=1e-6))
    return R, s

def project_matrix(W, target_out, target_in, R):
    """Resizes/projects weights when dimensions differ."""
    cur_out, cur_in = W.shape
    out = W.clone().float()

    # Project input dimension (columns)
    if cur_in != target_in:
        if cur_in == R.shape[1] and target_in == R.shape[0]:
            out = out @ R.T  # Map donor input to recipient input
        else:
            out = F.interpolate(out.unsqueeze(0).unsqueeze(0), size=(cur_out, target_in), mode="bilinear", align_corners=False).squeeze()

    # Project output dimension (rows)
    if cur_out != target_out:
        if cur_out == R.shape[1] and target_out == R.shape[0]:
            out = R @ out    # Map donor output to recipient output
        else:
            out = F.interpolate(out.unsqueeze(0).unsqueeze(0), size=(target_out, target_in), mode="bilinear", align_corners=False).squeeze()

    return out

# ============================================================================
# 1. TRAIN DONOR (0.5B/0.8B) & EXTRACT RESIDUALS
# ============================================================================
print("\n" + "="*60 + "\nSTEP 1: TRAIN DONOR & EXTRACT RESIDUALS\n" + "="*60)

donor = AutoModelForCausalLM.from_pretrained(
    MODEL_DONOR,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",
)

lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
donor = get_peft_model(donor, lora_config)

trainer = Trainer(
    model=donor,
    args=TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/donor_ckpts",
        num_train_epochs=EPOCHS_DONOR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        seed=SEED,
    ),
    train_dataset=train_ds,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)
trainer.train()

donor_layers = get_model_layers(donor)
donor_layer_count = len(donor_layers)
donor_residuals = get_residual_streams(donor, calib_ds, range(donor_layer_count))
donor_lora_state = {k: v.cpu() for k, v in donor.get_peft_model_state_dict().items()}

# Free donor from VRAM
del donor, trainer
gc.collect()
torch.cuda.empty_cache()

# ============================================================================
# 2. LOAD RECIPIENT BASE, EXTRACT RESIDUALS & FIT PROCRUSTES
# ============================================================================
print("\n" + "="*60 + "\nSTEP 2: LOAD RECIPIENT & FIT ROTATION MAPS\n" + "="*60)

recipient = AutoModelForCausalLM.from_pretrained(
    MODEL_RECIPIENT,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",
)
recipient = get_peft_model(recipient, lora_config)
recip_layers = get_model_layers(recipient)
recip_layer_count = len(recip_layers)

recipient_residuals = get_residual_streams(recipient, calib_ds, range(recip_layer_count))

# Interpolated layer mapping (e.g. 24 -> 32 layers)
layer_map = {src_i: int(src_i * recip_layer_count / donor_layer_count) for src_i in range(donor_layer_count)}

rotations = {}
for src_l, tgt_l in layer_map.items():
    R, s = fit_procrustes(donor_residuals[src_l], recipient_residuals[tgt_l])
    rotations[(src_l, tgt_l)] = (R, s)

# ============================================================================
# 3. DIRECT FACTOR ROTATION & INJECTION (Fast: <1 second)
# ============================================================================
print("\n" + "="*60 + "\nSTEP 3: ROTATE LORA DELTAS INTO RECIPIENT\n" + "="*60)

new_recipient_state = recipient.get_peft_model_state_dict()

for src_l, tgt_l in layer_map.items():
    R, s = rotations[(src_l, tgt_l)]
    
    # Locate all matching LoRA parameter pairs for this layer
    sub_keys = [k for k in donor_lora_state if f".layers.{src_l}." in k and "lora_A" in k]
    for A_key in sub_keys:
        B_key = A_key.replace("lora_A", "lora_B")
        if B_key not in donor_lora_state:
            continue

        tgt_A_key = A_key.replace(f".layers.{src_l}.", f".layers.{tgt_l}.")
        tgt_B_key = B_key.replace(f".layers.{src_l}.", f".layers.{tgt_l}.")

        if tgt_A_key in new_recipient_state and tgt_B_key in new_recipient_state:
            target_A = new_recipient_state[tgt_A_key]
            target_B = new_recipient_state[tgt_B_key]

            # Fast rotation directly on factors: B_tgt = s * (R @ B_src), A_tgt = A_src @ R.T
            rot_B = project_matrix(donor_lora_state[B_key], target_B.shape[0], target_B.shape[1], R) * s
            rot_A = project_matrix(donor_lora_state[A_key], target_A.shape[0], target_A.shape[1], R)

            new_recipient_state[tgt_A_key] = rot_A.to(target_A.dtype).to(target_A.device)
            new_recipient_state[tgt_B_key] = rot_B.to(target_B.dtype).to(target_B.device)

# Load rotated weights and merge into base model
recipient.load_state_dict(new_recipient_state, strict=False)
merged_model = recipient.merge_and_unload()

MERGED_PATH = f"{OUTPUT_DIR}/recipient_merged"
merged_model.save_pretrained(MERGED_PATH)

recip_tokenizer = AutoTokenizer.from_pretrained(MODEL_RECIPIENT, trust_remote_code=True)
recip_tokenizer.save_pretrained(MERGED_PATH)
print(f"✅ Successfully transferred and merged model to {MERGED_PATH}")

# ============================================================================
# 4. TEST GENERATION
# ============================================================================
print("\n" + "="*60 + "\nTESTING MERGED RECIPIENT\n" + "="*60)
prompt = "What's a hobby you're currently obsessed with?"
inputs = recip_tokenizer(
    recip_tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True),
    return_tensors="pt"
).to(merged_model.device)

with torch.no_grad():
    output = merged_model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.7)
response = recip_tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"\nPrompt: {prompt}\nResponse: {response}\n")

# Package artifacts
shutil.make_archive(f"{OUTPUT_DIR}/kisna_transfer", 'zip', MERGED_PATH)
print(f"Archive saved to {OUTPUT_DIR}/kisna_transfer.zip")
