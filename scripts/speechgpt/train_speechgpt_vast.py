"""
Standalone SpeechGPT-Thai LoRA Training & End-to-End Inference Script for Vast.ai GPU.
Trains Qwen2.5-1.5B-Instruct + SNAC 24kHz discrete speech tokens on `thai_speechgpt_dataset/`,
then runs ASR, TTS, and Chain-of-Modality (Voice-to-Voice) inference and saves audible WAV outputs.
"""

import json
import os
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from snac import SNAC
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/speechgpt_run"))
DATASET_ZIP = Path(os.environ.get("DATASET_ZIP", "/workspace/thai_speechgpt_dataset.zip"))
DATASET_DIR = WORK_DIR / "thai_speechgpt_dataset"
OUTPUT_DIR = WORK_DIR / "outputs"
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "10"))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "1536"))
SNAC_SR = 24000


class SpeechGPTDataset(Dataset):
    def __init__(self, records, tokenizer, max_length=MAX_LENGTH):
        self.samples = []
        skipped = 0
        marker = "[SpeechGPT]:"
        for r in records:
            full_text = r["prefix"] + r["plain_text"]
            if marker not in full_text:
                skipped += 1
                continue
            prompt_part, answer_part = full_text.split(marker, 1)
            prompt_ids = tokenizer.encode(prompt_part + marker, add_special_tokens=True)
            answer_ids = tokenizer.encode(answer_part + tokenizer.eos_token, add_special_tokens=False)
            input_ids = (prompt_ids + answer_ids)[:max_length]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
            if all(x == -100 for x in labels):
                skipped += 1
                continue
            self.samples.append({
                "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids),
                "labels": labels,
            })
        print(f"Prepared {len(self.samples)} training samples (skipped {skipped})", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def encode_wav_to_snac_str(wav_path: str, snac_model: SNAC, device: str) -> str:
    wav, _ = librosa.load(wav_path, sr=SNAC_SR, mono=True)
    x = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        codes = snac_model.encode(x)
    c0, c1, c2 = [c[0].cpu().tolist() for c in codes]
    toks = []
    for i in range(len(c0)):
        toks.append(f"<s0_{c0[i]}>")
        toks.append(f"<s1_{c1[2 * i]}>")
        toks.append(f"<s2_{c2[4 * i]}>")
        toks.append(f"<s2_{c2[4 * i + 1]}>")
        toks.append(f"<s1_{c1[2 * i + 1]}>")
        toks.append(f"<s2_{c2[4 * i + 2]}>")
        toks.append(f"<s2_{c2[4 * i + 3]}>")
    return "".join(toks)


def decode_snac_str_to_wav(text: str, snac_model: SNAC, device: str):
    matches = re.findall(r"<sosp>(.*?)(?:<eosp>|$)", text, flags=re.DOTALL)
    seg = matches[-1] if matches else text
    c0 = [int(x) for x in re.findall(r"<s0_(\d+)>", seg)]
    c1 = [int(x) for x in re.findall(r"<s1_(\d+)>", seg)]
    c2 = [int(x) for x in re.findall(r"<s2_(\d+)>", seg)]
    n_frames = min(len(c0), len(c1) // 2, len(c2) // 4)
    if n_frames == 0:
        return None
    t0 = torch.tensor(c0[:n_frames], dtype=torch.long, device=device).clamp(0, 4095).unsqueeze(0)
    t1 = torch.tensor(c1[: n_frames * 2], dtype=torch.long, device=device).clamp(0, 4095).unsqueeze(0)
    t2 = torch.tensor(c2[: n_frames * 4], dtype=torch.long, device=device).clamp(0, 4095).unsqueeze(0)
    with torch.inference_mode():
        audio = snac_model.decode([t0, t1, t2])
    return audio[0, 0].cpu().numpy()


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU not available!"
    device = "cuda"
    use_bf16 = torch.cuda.is_bf16_supported()
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | BF16: {use_bf16}", flush=True)

    # 1. Unzip dataset if needed
    if not DATASET_DIR.exists():
        assert DATASET_ZIP.exists(), f"Missing {DATASET_ZIP}"
        with zipfile.ZipFile(DATASET_ZIP, "r") as zf:
            zf.extractall(WORK_DIR)
    records = json.loads((DATASET_DIR / "speechgpt_train.json").read_text(encoding="utf-8"))
    print(f"Loaded {len(records)} records: {dict(Counter(r['task'] for r in records))}", flush=True)

    # 2. Load tokenizer & expand vocabulary
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    special_tokens = ["<sosp>", "<eosp>", "<eoh>", "[tq]", "[ta]", "[ua]"]
    audio_tokens = (
        [f"<s0_{i}>" for i in range(4096)]
        + [f"<s1_{i}>" for i in range(4096)]
        + [f"<s2_{i}>" for i in range(4096)]
    )
    orig_v = len(tokenizer)
    added = tokenizer.add_tokens(special_tokens + audio_tokens)
    print(f"Vocab expanded: {orig_v} + {added} = {len(tokenizer)}", flush=True)

    # 3. Load base LLM + LoRA
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=dtype, device_map="auto")
    model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["embed_tokens", "lm_head"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # 4. Prepare dataset & train
    train_ds = SpeechGPTDataset(records, tokenizer, max_length=MAX_LENGTH)

    def collate_fn(batch):
        pad_id = tokenizer.pad_token_id
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attn_mask, labels = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_id] * pad)
            attn_mask.append(x["attention_mask"] + [0] * pad)
            labels.append(x["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=1 if vram_gb < 22 else 2,
        gradient_accumulation_steps=4 if vram_gb < 22 else 2,
        learning_rate=2e-4,
        warmup_steps=15,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        logging_steps=5,
        save_strategy="no",
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        report_to="none",
    )

    trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=collate_fn)
    train_result = trainer.train()
    print(f"Training done in {train_result.metrics.get('train_runtime', 0):.1f}s | loss={train_result.training_loss:.4f}", flush=True)

    adapter_dir = OUTPUT_DIR / "speechgpt_thai_lora"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    # 5. End-to-End Inference Tests (ASR, TTS, Chain-of-Modality Voice-to-Voice)
    print("\n=== RUNNING END-TO-END INFERENCE TESTS ===", flush=True)
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    model.eval()
    model.config.use_cache = True
    prefix = records[0]["prefix"]
    com_sample = next(r for r in records if r["task"] == "s2s_com")
    tts_sample = next(r for r in records if r["task"] == "tts")

    @torch.inference_mode()
    def gen(prompt: str, max_new_tokens: int = 450, temperature: float = 0.0):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=0.9 if temperature > 0 else None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)

    results = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "train_loss": round(float(train_result.training_loss), 4),
        "train_runtime_sec": round(float(train_result.metrics.get("train_runtime", 0)), 1),
    }

    # Test 1: ASR
    q_wav_path = str(DATASET_DIR / com_sample["audio_in"])
    q_tokens = encode_wav_to_snac_str(q_wav_path, snac_model, device)
    prompt_asr = prefix + f"[Human]: กรุณาถอดเสียงภาษาไทยต่อไปนี้เป็นข้อความ: <sosp>{q_tokens}<eosp><eoh> [SpeechGPT]:"
    asr_pred = gen(prompt_asr, max_new_tokens=80, temperature=0.0).replace(tokenizer.eos_token, "").strip()
    results["asr"] = {"ground_truth": com_sample["text_query"], "prediction": asr_pred}
    print(f"[ASR] GT  : {com_sample['text_query']}", flush=True)
    print(f"[ASR] PRED: {asr_pred}", flush=True)

    # Test 2: TTS
    prompt_tts = prefix + f"[Human]: กรุณาอ่านออกเสียงข้อความภาษาไทยนี้: {tts_sample['text_in']}<eoh> [SpeechGPT]:"
    tts_out = gen(prompt_tts, max_new_tokens=450, temperature=0.3)
    tts_wav = decode_snac_str_to_wav(tts_out, snac_model, device)
    tts_dur = 0.0
    if tts_wav is not None:
        sf.write(OUTPUT_DIR / "test_tts.wav", tts_wav, SNAC_SR, subtype="PCM_16")
        tts_dur = round(len(tts_wav) / SNAC_SR, 2)
    results["tts"] = {"text_in": tts_sample["text_in"], "generated_sec": tts_dur, "num_tokens": tts_out.count("<s")}
    print(f"[TTS] text='{tts_sample['text_in'][:40]}...' -> {tts_dur}s ({results['tts']['num_tokens']} SNAC tokens)", flush=True)

    # Test 3: Voice-to-Voice Chain-of-Modality
    prompt_com = (
        prefix
        + f"[Human]: This is a speech instruction: <sosp>{q_tokens}<eosp>. "
        + "And your response should be speech. You can do it step by step: "
        + "transcribe to [tq], think and answer in [ta], then speak in [ua].<eoh> [SpeechGPT]:"
    )
    com_out = gen(prompt_com, max_new_tokens=550, temperature=0.3)
    com_text_part = com_out.split("<sosp>")[0].strip()
    com_wav = decode_snac_str_to_wav(com_out, snac_model, device)
    com_dur = 0.0
    if com_wav is not None:
        sf.write(OUTPUT_DIR / "test_voice_chat_com.wav", com_wav, SNAC_SR, subtype="PCM_16")
        com_dur = round(len(com_wav) / SNAC_SR, 2)
    results["s2s_com"] = {
        "query_gt": com_sample["text_query"],
        "answer_gt": com_sample["text_answer"],
        "model_reasoning": com_text_part,
        "generated_sec": com_dur,
        "num_tokens": com_out.count("<s"),
    }
    print(f"[CoM] Reasoning: {com_text_part}", flush=True)
    print(f"[CoM] Audio    : {com_dur}s ({results['s2s_com']['num_tokens']} SNAC tokens)", flush=True)

    results["total_elapsed_sec"] = round(time.time() - t0, 1)
    (OUTPUT_DIR / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {results['total_elapsed_sec']}s! Saved outputs to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
