#!/usr/bin/env python3
"""
train_titans_mini.py - Fine-tune TinyLlama with LoRA + Titans++ HM/SAID modules.
Logs to MLflow: reasoning_accuracy, ltm_hit_rate, routing_entropy
"""
import os, sys, json, math, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
import mlflow

sys.path.insert(0, "/home/frankstone/Documents/Projects/Titans++/EPC")
from app.core.ltm_module import LongTermMemory, SAIDAttention

# Config
DATA_DIR   = pathlib.Path("/home/frankstone/Documents/Projects/Titans++/data/mini")
MODEL_ID   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MLFLOW_URI = "http://localhost:5000"
EXP_NAME   = "titans-paper-training"
CKPT_DIR   = pathlib.Path("/home/frankstone/Documents/Projects/Titans++/checkpoints")
CKPT_DIR.mkdir(parents=True, exist_ok=True)

LORA_R      = 8
LORA_ALPHA  = 16
BATCH_SIZE  = 1
GRAD_ACCUM  = 16
MAX_SEQ_LEN = 512
EPOCHS      = 3
LR          = 2e-4
LTM_SLOTS   = 64
D_MODEL     = 2048   # TinyLlama hidden dim
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"


class ChatDataset(Dataset):
    def __init__(self, paths, tokenizer, max_len=512):
        self.samples = []
        for p in paths:
            with open(p) as f:
                for line in f:
                    obj = json.loads(line.strip())
                    self.samples.append(obj["text"])
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.samples[idx],
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].squeeze(0)
        labels = input_ids.clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {"input_ids": input_ids, "labels": labels}


def reasoning_accuracy_proxy(logits, labels):
    pred = logits.argmax(dim=-1)
    mask = labels != -100
    if mask.sum() == 0:
        return 0.0
    return (pred[mask] == labels[mask]).float().mean().item()


def compute_routing_entropy(router_module, x):
    with torch.no_grad():
        logits = router_module(x)
        probs = F.softmax(logits, dim=-1).mean(0)
        ent = -(probs * (probs + 1e-8).log()).sum()
    return ent.item()


def main():
    print(f"Device: {DEVICE}")
    print(f"Loading tokenizer and model: {MODEL_ID}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # Titans++ auxiliary modules
    ltm  = LongTermMemory(num_slots=LTM_SLOTS, d_model=D_MODEL, tau=1.0, gamma=0.9).to(DEVICE)
    said = SAIDAttention(d_model=D_MODEL, n_heads=8, lambda_mix=0.5, epsilon=1e-3, M_max=4).to(DEVICE)

    # Routing entropy probe: small linear to simulate MoE gate
    num_experts = 8
    moe_probe = nn.Linear(D_MODEL, num_experts).to(DEVICE)

    data_paths = [DATA_DIR / "gsm8k_train.jsonl", DATA_DIR / "scienceqa_train.jsonl"]
    dataset = ChatDataset(data_paths, tokenizer, max_len=MAX_SEQ_LEN)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    print(f"Dataset size: {len(dataset)} examples")

    optim_params = (
        list(model.parameters())
        + list(ltm.parameters())
        + list(said.parameters())
        + list(moe_probe.parameters())
    )
    optimizer   = AdamW([p for p in optim_params if p.requires_grad], lr=LR, weight_decay=0.01)
    total_steps = (len(loader) // GRAD_ACCUM) * EPOCHS
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXP_NAME)

    global_step = 0
    with mlflow.start_run(run_name="titans-mini-lora") as run:
        mlflow.log_params({
            "model": MODEL_ID, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
            "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM,
            "max_seq_len": MAX_SEQ_LEN, "epochs": EPOCHS, "ltm_slots": LTM_SLOTS,
        })
        print(f"MLflow run id: {run.info.run_id}")

        for epoch in range(EPOCHS):
            model.train()
            optimizer.zero_grad()
            epoch_loss = epoch_acc = epoch_ltm = 0.0
            n_batches  = 0

            for step, batch in enumerate(loader):
                input_ids = batch["input_ids"].to(DEVICE)
                labels    = batch["labels"].to(DEVICE)

                with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                    out     = model(input_ids=input_ids, labels=labels, output_hidden_states=True)
                    lm_loss = out.loss
                    hidden  = out.hidden_states[-1].float()   # (B, T, D)

                    # SAID: fixed-point on mean-pooled rep
                    h_pool    = hidden.mean(dim=1, keepdim=True)  # (B, 1, D)
                    h_refined = said(h_pool).squeeze(1)           # (B, D)

                    # LTM write then read
                    ltm.write(hidden)
                    ltm_out = ltm.read(h_refined)
                    ltm_hr  = ltm.hit_rate(h_refined)

                    ltm_reg    = F.mse_loss(ltm_out, h_refined.detach()) * 0.01
                    total_loss = lm_loss + ltm_reg

                acc      = reasoning_accuracy_proxy(
                    out.logits[:, :-1, :].reshape(-1, out.logits.size(-1)),
                    labels[:, 1:].reshape(-1)
                )
                r_ent    = compute_routing_entropy(moe_probe, h_refined.detach())

                (total_loss / GRAD_ACCUM).backward()

                epoch_loss += total_loss.item()
                epoch_acc  += acc
                epoch_ltm  += ltm_hr
                n_batches  += 1

                if (step + 1) % GRAD_ACCUM == 0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in optim_params if p.requires_grad and p.grad is not None], 1.0
                    )
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    avg_loss = epoch_loss / n_batches
                    avg_acc  = epoch_acc  / n_batches
                    avg_ltm  = epoch_ltm  / n_batches

                    print(f"Ep {epoch+1} step {global_step} | loss={avg_loss:.4f} acc={avg_acc:.4f} ltm_hit={avg_ltm:.4f} r_ent={r_ent:.4f}")
                    mlflow.log_metrics({
                        "train_loss":         avg_loss,
                        "reasoning_accuracy": avg_acc,
                        "ltm_hit_rate":       avg_ltm,
                        "routing_entropy":    r_ent,
                        "lm_loss":            lm_loss.item(),
                        "ltm_reg_loss":       ltm_reg.item(),
                    }, step=global_step)

            ckpt_path = CKPT_DIR / f"epoch_{epoch+1}"
            model.save_pretrained(str(ckpt_path))
            tokenizer.save_pretrained(str(ckpt_path))
            print(f"Checkpoint saved: {ckpt_path}")
            mlflow.log_artifact(str(ckpt_path / "adapter_config.json"))

        print("Training complete.")
        print(f"Final MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
