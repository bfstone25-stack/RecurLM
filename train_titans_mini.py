#!/usr/bin/env python3
"""
train_titans_mini.py - Fine-tune TinyLlama with LoRA + Titans++ HM/SAID modules.
Supports checkpoint resume: saves state every SAVE_EVERY steps + after each epoch.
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
import sys as _sys2; _sys2.path.insert(0, '/home/frankstone/Documents/Projects')
import os as _os2; SMOKE = _os2.environ.get('SMOKE_TEST') == '1'
from otel_training import init_tracer, span as otel_span
from langfuse_training import init_langfuse, trace_eval, flush_langfuse
from prom_training import push_train_metrics

# Config
DATA_DIR   = pathlib.Path('/home/frankstone/Documents/Projects/Titans++/data/mini' if SMOKE else '/home/frankstone/Documents/Projects/Titans++/data/full')
MODEL_ID   = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MLFLOW_URI = "http://localhost:5000"
EXP_NAME   = "titans-paper-training"
CKPT_DIR   = pathlib.Path("/home/frankstone/Documents/Projects/Titans++/checkpoints")
STATE_FILE = CKPT_DIR / "training_state.json"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

LORA_R      = 8
LORA_ALPHA  = 16
BATCH_SIZE  = 1
GRAD_ACCUM  = 8
MAX_SEQ_LEN = 512
EPOCHS      = 1
LR          = 2e-4
LTM_SLOTS   = 32
D_MODEL     = 2048
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_EVERY  = 500  # save mid-epoch checkpoint every N global steps


class ChatDataset(Dataset):
    def __init__(self, paths, tokenizer, max_len=64):
        self.samples = []
        for p in paths:
            with open(p) as f:
                for line in f:
                    obj = json.loads(line.strip())
                    self.samples.append(obj.get("text") or obj.get("query") or (obj.get("question","") + " " + obj.get("answer","")).strip())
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


def save_checkpoint(tag, model, optimizer, scheduler, global_step, epoch, mlflow_run_id):
    ckpt_path = CKPT_DIR / tag
    ckpt_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_path))
    torch.save({
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }, str(ckpt_path / "opt_state.pt"))
    state = {
        "global_step": global_step,
        "completed_epochs": epoch,
        "mlflow_run_id": mlflow_run_id,
        "tag": tag,
    }
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)
    print(f"Checkpoint saved: {ckpt_path} (ep={epoch}, step={global_step})")


def load_state():
    if STATE_FILE.exists():
        with open(STATE_FILE) as f:
            return json.load(f)
    return None


def main():
    state = load_state()
    if state:
        print(f"Resuming from checkpoint: {state}")
        start_epoch    = state["completed_epochs"]
        global_step    = state["global_step"]
        mlflow_run_id  = state.get("mlflow_run_id")
        resume_tag     = state.get("tag")
    else:
        start_epoch    = 0
        global_step    = 0
        mlflow_run_id  = None
        resume_tag     = None

    if start_epoch >= EPOCHS:
        print("All epochs already completed. Delete training_state.json to retrain.")
        return

    init_tracer('titans-plus-plus')
    init_langfuse("recurlm")
    print(f"Device: {DEVICE}")
    print(f"Loading tokenizer and model: {MODEL_ID}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    ckpt_to_load = str(CKPT_DIR / resume_tag) if resume_tag else MODEL_ID
    with otel_span('titans.model_load', model=MODEL_ID, resume=bool(resume_tag)):
     base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        device_map="auto",
        low_cpu_mem_usage=True,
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

    # Load LoRA weights if resuming
    if resume_tag and (CKPT_DIR / resume_tag / "adapter_config.json").exists():
        from peft import PeftModel
        print(f"Loading LoRA weights from {resume_tag}")
        model.load_adapter(str(CKPT_DIR / resume_tag), adapter_name="default")

    model.print_trainable_parameters()

    ltm       = LongTermMemory(num_slots=LTM_SLOTS, d_model=D_MODEL, tau=1.0, gamma=0.9).to(DEVICE)
    said      = SAIDAttention(d_model=D_MODEL, n_heads=8, lambda_mix=0.5, epsilon=1e-3, M_max=4).to(DEVICE)
    moe_probe = nn.Linear(D_MODEL, 8).to(DEVICE)

    _math = pathlib.Path("/home/frankstone/Documents/Projects/Titans++/data/raw/math")
    data_paths = [p for p in [_math/"gsm8k_train.jsonl", _math/"gsm8k_test.jsonl"] if p.exists()]
    if not data_paths:
        data_paths = [_math/"gsm8k_train.jsonl"]
    with otel_span('titans.data_load'):
     dataset = ChatDataset(data_paths[:1] if SMOKE else data_paths, tokenizer, max_len=MAX_SEQ_LEN)
    if SMOKE: dataset.samples = dataset.samples[:50]
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    print(f"Dataset size: {len(dataset)} examples, starting from epoch {start_epoch+1}")

    lora_params = [p for p in model.parameters() if p.requires_grad]
    optimizer   = AdamW(lora_params, lr=LR, weight_decay=0.01)
    total_steps = (len(loader) // GRAD_ACCUM) * EPOCHS
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=max(1, total_steps),
    )

    # Restore optimizer/scheduler state if resuming
    opt_state_path = CKPT_DIR / resume_tag / "opt_state.pt" if resume_tag else None
    if opt_state_path and opt_state_path.exists():
        opt_state = torch.load(str(opt_state_path), map_location="cpu")
        optimizer.load_state_dict(opt_state["optimizer"])
        scheduler.load_state_dict(opt_state["scheduler"])
        print("Optimizer state restored.")

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(EXP_NAME)

    run_ctx = mlflow.start_run(run_id=mlflow_run_id, run_name="titans-mini-gpu") if mlflow_run_id else mlflow.start_run(run_name="titans-mini-gpu")
    with run_ctx as run:
        if not mlflow_run_id:
            mlflow.log_params({
                "model": MODEL_ID, "device": DEVICE, "lora_r": LORA_R,
                "lora_alpha": LORA_ALPHA, "batch_size": BATCH_SIZE,
                "grad_accum": GRAD_ACCUM, "max_seq_len": MAX_SEQ_LEN,
                "epochs": EPOCHS, "ltm_slots": LTM_SLOTS,
                "said_M_max": 4, "ltm_gamma": 0.9, "note": "GPU training",
            })
        print(f"MLflow run id: {run.info.run_id}")

        for epoch in range(start_epoch, EPOCHS):
         with otel_span('titans.epoch', epoch=epoch+1, total_epochs=EPOCHS):
            model.train()
            optimizer.zero_grad()
            epoch_loss = epoch_acc = epoch_ltm = 0.0
            n_batches  = 0

            for step, batch in enumerate(loader):
                input_ids = batch["input_ids"].to(DEVICE)
                labels    = batch["labels"].to(DEVICE)

                out     = model(input_ids=input_ids, labels=labels, output_hidden_states=True)
                lm_loss = out.loss

                with torch.no_grad():
                    hidden    = out.hidden_states[-1].float()
                    h_pool    = hidden.mean(dim=1, keepdim=True)
                    h_refined = said(h_pool).squeeze(1)
                    ltm.write(hidden)
                    ltm_out   = ltm.read(h_refined)
                    ltm_hr    = ltm.hit_rate(h_refined)
                    gate_logits = moe_probe(h_refined)
                    probs       = F.softmax(gate_logits, dim=-1).mean(0)
                    r_ent       = -(probs * (probs + 1e-8).log()).sum().item()

                acc = reasoning_accuracy_proxy(
                    out.logits[:, :-1, :].reshape(-1, out.logits.size(-1)).detach(),
                    labels[:, 1:].reshape(-1)
                )

                (lm_loss / GRAD_ACCUM).backward()
                epoch_loss += lm_loss.item()
                epoch_acc  += acc
                epoch_ltm  += ltm_hr
                n_batches  += 1

                if global_step >= (6 if SMOKE else 150): break
                if (step + 1) % GRAD_ACCUM == 0:
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    avg_loss = epoch_loss / n_batches
                    avg_acc  = epoch_acc  / n_batches
                    avg_ltm  = epoch_ltm  / n_batches

                    print(f"Ep {epoch+1} step {global_step} | loss={avg_loss:.4f} acc={avg_acc:.4f} ltm_hit={avg_ltm:.4f} r_ent={r_ent:.4f}")
                    sys.stdout.flush()
                    push_train_metrics('titans-plus-plus', step=global_step,
                        train_loss=avg_loss, reasoning_accuracy=avg_acc,
                        ltm_hit_rate=avg_ltm, routing_entropy=r_ent, epoch=epoch+1)
                    mlflow.log_metrics({
                        "train_loss":         avg_loss,
                        "reasoning_accuracy": avg_acc,
                        "ltm_hit_rate":       avg_ltm,
                        "routing_entropy":    r_ent,
                        "lm_loss":            lm_loss.item(),
                    }, step=global_step)

                    # Mid-epoch checkpoint every SAVE_EVERY steps
                    if global_step % SAVE_EVERY == 0:
                        save_checkpoint(
                            f"mid_ep{epoch+1}_step{global_step}",
                            model, optimizer, scheduler,
                            global_step, epoch, run.info.run_id
                        )

            # End-of-epoch checkpoint (marks epoch as completed)
            save_checkpoint(
                f"epoch_{epoch+1}",
                model, optimizer, scheduler,
                global_step, epoch + 1, run.info.run_id
            )
            tokenizer.save_pretrained(str(CKPT_DIR / f"epoch_{epoch+1}"))
            try:
                try:
                    mlflow.log_artifacts(str(CKPT_DIR / f"epoch_{epoch+1}"), artifact_path=f"epoch_{epoch+1}")
                    print(f"[MLflow] Epoch {epoch+1} uploaded to MinIO")
                except Exception as e:
                    print(f"[MLflow] Artifact upload skipped: {e}")
            except Exception:
                pass

        # Training complete — clear state file
        STATE_FILE.unlink(missing_ok=True)
        from otel_training import flush_traces; flush_traces()
        flush_langfuse()
        print("Training complete.")
        try:
            client = mlflow.tracking.MlflowClient()
            try: client.create_registered_model('recurlm-lora', description='RecurLM/Titans++ LoRA')
            except: pass
            ckpt_path = str(CKPT_DIR / f'epoch_{EPOCHS}')
            mv = client.create_model_version(name='recurlm-lora', source=f's3://mlflow-artifacts/4/{run.info.run_id}/artifacts/epoch_{EPOCHS}', run_id=run.info.run_id)
            client.transition_model_version_stage('recurlm-lora', mv.version, 'Staging')
            print(f'Registered recurlm-lora v{mv.version} → Staging')
        except Exception as e:
            print(f'Registration skipped: {e}')
        print(f"Final MLflow run id: {run.info.run_id}")


if __name__ == "__main__":
    main()
