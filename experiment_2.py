#!/usr/bin/env python3
"""
LoRA Fast Rotation Transfer (Laptop / 8GB VRAM Edition)
Hardware target: 8GB VRAM GPU + 16GB System RAM.
"""

import os
import gc
import shutil
import torch
import torch.nn.functional as F

# Mitigate VRAM fragmentation on laptops
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    TrainingArguments, Trainer, DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

# ============================================================================
# CONFIG (Strictly bounded for 8GB VRAM / 16GB RAM)
# ============================================================================
MODEL_DONOR = os.environ.get("MODEL_DONOR", "Qwen/Qwen2.5-0.5B")
MODEL_RECIPIENT = os.environ.get("MODEL_RECIPIENT", "Qwen/Qwen2.5-7B")
OUTPUT_DIR = "./kisna_lora_transfer"

LORA_RANK = 8           # Minimal rank to save memory and compute
LORA_ALPHA = 16
EPOCHS_DONOR = 2        # Fast personality adaptation
BATCH_SIZE = 2
GRAD_ACCUM = 4
LR = 3e-4
MAX_LEN = 256           # Essential for 8GB VRAM ceiling
MAX_TRAIN_SAMPLES = 300 # Keep memory footprint low in 16GB RAM
NUM_CALIB_SAMPLES = 16  # 16 samples is plenty to fit rotation matrix
SEED = 42

torch.manual_seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# 1. LOAD & TRUNCATE DATASET
# ============================================================================
print("--- Loading subset of data ---")
DATASETS = ["ArsParadox/Kisna-Assist-1k", "ArsParadox/Kisna-Sovl-1k"]
all_data = []

for ds_name in DATASETS:
    try:
        ds = load_dataset(ds_name, split="train")
        for row in ds:
            messages = row.get("messages", [])
            formatted = [
                {"role": "user" if m.get("from") == "user" else "assistant", 
                 "content": m.get("value", "")}
                for m in messages if m.get("from") in ["user", "assistant"]
            ]
            if len(formatted) >= 2:
                all_data.append({"messages": formatted})
            if len(all_data) >= MAX_TRAIN_SAMPLES:
                break
    except Exception as e:
        print(f"Dataset notice ({ds_name}): {e}")
    if len(all_data) >= MAX_TRAIN_SAMPLES:
        break

if not all_data:
    all_data = [{"messages": [{"role": "user", "content": "Hey"}, {"role": "assistant", "content": "I am Kisna."}]}] * 30

tokenizer = AutoTokenizer.from_pretrained(MODEL_DONOR, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def apply_template(examples):
    texts = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        for m in examples["messages"]
    ]
    return {"text": texts}

ds = Dataset.from_list(all_data).map(apply_template, batched=True, remove_columns=["messages"])
tokenized_ds = ds.map(
    lambda e: tokenizer(e["text"], truncation=True, max_length=MAX_LEN),
    batched=True,
    remove_columns=["text"]
)

split_ds = tokenized_ds.train_test_split(test_size=NUM_CALIB_SAMPLES, seed=SEED)
train_ds = split_ds["train"]
calib_ds = split_ds["test"]
print(f"Train samples: {len(train_ds)} | Calibration samples: {len(calib_ds)}")

# ============================================================================
# UTILITIES: HOOKS & RESIDUAL EXTRACTION
# ============================================================================
def get_model_layers(model):
    base = getattr(model, "model", model)
    if hasattr(base, "base_model"):
        base = getattr(base.base_model, "model", base.base_model)
    return getattr(base, "layers", getattr(base, "decoder", None).layers)

def get_residual_streams(model, dataset, layer_indices):
    model.eval()
    layers = get_model_layers(model)
    residuals = {idx: [] for idx in layer_indices}

    def make_hook(idx):
        def hook(m, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            mask = current_mask.unsqueeze(-1).to(hidden.device)
            sum_hidden = (hidden * mask).sum(dim=1)
            mean_hidden = sum_hidden / mask.sum(dim=1).clamp(min=1)
            residuals[idx].append(mean_hidden.detach().cpu().to(torch.float32))
        return hook

    handles = [layers[i].register_forward_hook(make_hook(i)) for i in layer_indices]
    loader = DataLoader(dataset, batch_size=1, collate_fn=DataCollatorForLanguageModeling(tokenizer, mlm=False))

    with torch.no_grad():
        for batch in loader:
            current_mask = batch["attention_mask"]
            _ = model(input_ids=batch["input_ids"].to(model.device), attention_mask=current_mask.to(model.device))

    for h in handles:
        h.remove()

    return {idx: torch.cat(residuals[idx], dim=0) for idx in layer_indices}

def fit_procrustes(Z_src, Z_tgt):
    mu_src, mu_tgt = Z_src.mean(dim=0), Z_tgt.mean(dim=0)
    Z_src_c = Z_src - mu_src
    Z_tgt_c = Z_tgt - mu_tgt

    # SVD on CPU to prevent any GPU VRAM spikes
    M = (Z_tgt_c.T @ Z_src_c).cpu()
    U, _, Vt = torch.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    s = Z_tgt_c.norm() / ((Z_src_c @ R.T).norm().clamp(min=1e-6))
    return R, s

def project_factor(W, target_out, target_in, R):
    cur_out, cur_in = W.shape
    out = W.clone().float().cpu()

    if cur_in != target_in:
        if cur_in == R.shape[1] and target_in == R.shape[0]:
            out = out @ R.T
        else:
            out = F.interpolate(out.unsqueeze(0).unsqueeze(0), size=(cur_out, target_in), mode="bilinear", align_corners=False).squeeze()

    if cur_out != target_out:
        if cur_out == R.shape[1] and target_out == R.shape[0]:
            out = R @ out
        else:
            out = F.interpolate(out.unsqueeze(0).unsqueeze(0), size=(target_out, target_in), mode="bilinear", align_corners=False).squeeze()

    return out

# ============================================================================
# 2. TRAIN DONOR (0.5B, ~1.2GB VRAM)
# ============================================================================
print("\n" + "="*50)
print("TRAINING DONOR (FP16)")
print("="*50)

donor = AutoModelForCausalLM.from_pretrained(
    MODEL_DONOR,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",
)

lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    target_modules=["q_proj", "v_proj"],  # Focus on key attention layers for speed & low VRAM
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
        fp16=True,
        logging_steps=10,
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

# Clean up donor completely from VRAM
del donor, trainer
gc.collect()
torch.cuda.empty_cache()
print("Donor cleaned from VRAM.")

# ============================================================================
# 3. LOAD RECIPIENT IN 4-BIT (~4.8GB VRAM) & ROTATE
# ============================================================================
print("\n" + "="*50)
print("LOADING RECIPIENT (4-bit NF4)")
print("="*50)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

recipient = AutoModelForCausalLM.from_pretrained(
    MODEL_RECIPIENT,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",
)

recipient = get_peft_model(recipient, lora_config)
recip_layers = get_model_layers(recipient)
recip_layer_count = len(recip_layers)

recipient_residuals = get_residual_streams(recipient, calib_ds, range(recip_layer_count))

layer_map = {src_i: int(src_i * recip_layer_count / donor_layer_count) for src_i in range(donor_layer_count)}

print("Computing Procrustes alignments...")
rotations = {}
for src_l, tgt_l in layer_map.items():
    R, s = fit_procrustes(donor_residuals[src_l], recipient_residuals[tgt_l])
    rotations[(src_l, tgt_l)] = (R, s)

# ============================================================================
# 4. DIRECT ROTATION & INJECTION INTO RECIPIENT LORA
# ============================================================================
print("Injecting rotated LoRA deltas...")
new_recipient_state = recipient.get_peft_model_state_dict()

for src_l, tgt_l in layer_map.items():
    R, s = rotations[(src_l, tgt_l)]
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

            rot_B = project_factor(donor_lora_state[B_key], target_B.shape[0], target_B.shape[1], R) * s
            rot_A = project_factor(donor_lora_state[A_key], target_A.shape[0], target_A.shape[1], R)

            new_recipient_state[tgt_A_key] = rot_A.to(target_A.dtype).to(target_A.device)
            new_recipient_state[tgt_B_key] = rot_B.to(target_B.dtype).to(target_B.device)

# Load rotated weights into PEFT
recipient.load_state_dict(new_recipient_state, strict=False)

# Save standard LoRA adapter (safe & does not trigger high-RAM un-quantization)
ADAPTER_PATH = f"{OUTPUT_DIR}/kisna_transferred_adapter"
recipient.save_pretrained(ADAPTER_PATH)

recip_tokenizer = AutoTokenizer.from_pretrained(MODEL_RECIPIENT, trust_remote_code=True)
recip_tokenizer.save_pretrained(ADAPTER_PATH)
print(f"✅ Rotated LoRA adapter successfully saved to: {ADAPTER_PATH}")

# ============================================================================
# 5. RUN IN-PLACE TEST GENERATION (4-bit + LoRA)
# ============================================================================
print("\n" + "="*50)
print("TEST GENERATION (4-Bit Base + Rotated Adapter)")
print("="*50)

prompt = "What's a hobby you're currently obsessed with?"
formatted_prompt = recip_tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
)
inputs = recip_tokenizer(formatted_prompt, return_tensors="pt").to(recipient.device)

with torch.no_grad():
    output = recipient.generate(**inputs, max_new_tokens=80, do_sample=True, temperature=0.7)

response = recip_tokenizer.decode(output[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
print(f"\nUser: {prompt}\nKisna: {response}\n")

# Zip adapter
shutil.make_archive(f"{OUTPUT_DIR}/kisna_adapter_package", 'zip', ADAPTER_PATH)
print(f"Zip created at: {OUTPUT_DIR}/kisna_adapter_package.zip")
