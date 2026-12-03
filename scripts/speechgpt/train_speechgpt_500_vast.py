"""
SpeechGPT-Thai (500 Dialogues, ~7,500 Multi-Task Samples) on Vast.ai GPU.
Uses Qwen2.5-1.5B-Instruct + SNAC 24kHz discrete tokens + LoRA (with embed_tokens & lm_head trained).

Tasks built directly from `data_stereo.zip` (475 train / 25 unseen validation dialogues, seed=42):
  1. asr     : Speech -> Thai Text (all non-backchannel turns)
  2. tts     : Thai Text -> Speech (all SPEAKER_MAIN turns)
  3. s2t     : Speech Question + Persona -> Thai Text Answer
  4. s2s_com : Speech Question + Persona -> Chain-of-Modality ([tq] -> [ta] -> [ua] Speech Answer)

Evaluates validation loss every epoch, saves best checkpoint, and runs end-to-end
UNSEEN ASR, TTS, and Voice-to-Voice Chain-of-Modality tests with real 24 kHz SNAC audio output.
"""

import json
import math
import os
import random
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/speechgpt_500"))
DATASET_ZIP = Path(os.environ.get("DATASET_ZIP", "/workspace/data_stereo.zip"))
STEREO_DIR = WORK_DIR / "data_stereo"
OUTPUT_DIR = WORK_DIR / "outputs"
SNAC_CACHE = WORK_DIR / "snac_records_500.json"

BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "4"))
LR = float(os.environ.get("LR", "1.5e-4"))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", "1536"))
VAL_COUNT = int(os.environ.get("VAL_COUNT", "25"))
SNAC_SR = 24000

SYSTEM_PREFIX = (
    "You are SpeechGPT-Thai, an intrinsic cross-modal conversational AI assistant.\n"
    "You perceive discrete SNAC speech units inside <sosp>...<eosp> and use Chain-of-Modality "
    "([tq], [ta], [ua]) to transcribe, reason in Thai, and speak aloud.\n"
)


def encode_wav_to_snac_str(wav: np.ndarray, snac_model: SNAC, device: str) -> str:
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


def build_snac_dataset(stereo_dir: Path, snac_model: SNAC, device: str):
    """Slice all 500 stereo dialogues into turns, encode with SNAC 24kHz, build 4 SpeechGPT tasks."""
    if SNAC_CACHE.exists():
        print(f"Loading cached SNAC records from {SNAC_CACHE}...", flush=True)
        return json.loads(SNAC_CACHE.read_text(encoding="utf-8"))

    json_files = sorted(stereo_dir.glob("dialogue_*.json"))
    assert json_files, f"No dialogue_*.json found in {stereo_dir}"

    # Identical dialogue-level split (seed=42) as Qwen-Moshi v1/v2 so unseen val dialogues match!
    indices = list(range(len(json_files)))
    random.Random(42).shuffle(indices)
    val_set = {json_files[i].stem for i in indices[:VAL_COUNT]}

    train_records, val_records = [], []
    val_examples_raw = {}  # dlg_id -> list of turns with wav_path + start/end + tokens
    t0 = time.time()
    n_utts = 0

    for idx, jf in enumerate(json_files, 1):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        wav_path = jf.with_suffix(".wav")
        stereo, sr = sf.read(wav_path, dtype="float32")
        assert sr == SNAC_SR and stereo.ndim == 2

        dlg_id = meta["id"]
        persona = meta.get("persona", "")
        topic = meta.get("topic", "")
        is_val = dlg_id in val_set
        target_list = val_records if is_val else train_records

        turns_enc = []
        for ti, turn in enumerate(meta.get("turns", [])):
            if turn.get("type") == "backchannel":
                continue
            ch = 0 if turn["speaker"] == "SPEAKER_MAIN" else 1
            s_idx = max(0, int(round(turn["start"] * SNAC_SR)))
            e_idx = min(len(stereo), int(round(turn["end"] * SNAC_SR)))
            clip = stereo[s_idx:e_idx, ch]
            if len(clip) < int(0.15 * SNAC_SR):
                continue

            tok_str = encode_wav_to_snac_str(clip, snac_model, device)
            n_utts += 1
            turns_enc.append({
                "dlg_id": dlg_id,
                "turn_idx": ti,
                "speaker": turn["speaker"],
                "text": turn["text"].strip(),
                "start": turn["start"],
                "end": turn["end"],
                "wav_path": str(wav_path),
                "ch": ch,
                "tokens": tok_str,
            })

        if is_val:
            val_examples_raw[dlg_id] = {"persona": persona, "topic": topic, "turns": turns_enc}

        # 1) ASR (all turns)
        for u in turns_enc:
            target_list.append({
                "dlg_id": dlg_id,
                "task": "asr",
                "prompt": SYSTEM_PREFIX + f"[Human]: ถอดเสียงภาษาไทยเป็นข้อความ: <sosp>{u['tokens']}<eosp><eoh> [SpeechGPT]:",
                "answer": f" {u['text']}",
            })

        # 2) TTS (AI voice turns for consistent speaker timbre)
        for u in turns_enc:
            if u["speaker"] == "SPEAKER_MAIN":
                target_list.append({
                    "dlg_id": dlg_id,
                    "task": "tts",
                    "prompt": SYSTEM_PREFIX + f"[Human]: อ่านออกเสียงข้อความภาษาไทยนี้: {u['text']}<eoh> [SpeechGPT]:",
                    "answer": f" <sosp>{u['tokens']}<eosp>",
                })

        # 3) S2T & 4) S2S Chain-of-Modality (consecutive USER -> AI turns with Persona)
        for a, b in zip(turns_enc, turns_enc[1:]):
            if a["speaker"] == "SPEAKER_USER" and b["speaker"] == "SPEAKER_MAIN":
                target_list.append({
                    "dlg_id": dlg_id,
                    "task": "s2t",
                    "prompt": (
                        SYSTEM_PREFIX
                        + f"[Persona]: {persona}\n"
                        + f"[Human]: ฟังคำถามแล้วตอบเป็นข้อความ: <sosp>{a['tokens']}<eosp><eoh> [SpeechGPT]:"
                    ),
                    "answer": f" {b['text']}",
                })
                target_list.append({
                    "dlg_id": dlg_id,
                    "task": "s2s_com",
                    "prompt": (
                        SYSTEM_PREFIX
                        + f"[Persona]: {persona}\n"
                        + f"[Human]: This is a speech instruction: <sosp>{a['tokens']}<eosp>. "
                        + "Respond step by step: [tq], [ta], then [ua] speech.<eoh> [SpeechGPT]:"
                    ),
                    "answer": f" [tq] {a['text']}; [ta] {b['text']}; [ua] <sosp>{b['tokens']}<eosp>",
                })

        if idx % 100 == 0 or idx == len(json_files):
            print(f"  SNAC-encoded [{idx:03d}/{len(json_files):03d}] dialogues ({n_utts} turns) in {time.time() - t0:.1f}s", flush=True)

    payload = {"train": train_records, "val": val_records, "val_raw": val_examples_raw}
    SNAC_CACHE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def tokenize_records(records, tokenizer, max_length=MAX_LENGTH):
    samples = []
    skipped = 0
    for r in records:
        p_ids = tokenizer.encode(r["prompt"], add_special_tokens=True)
        a_ids = tokenizer.encode(r["answer"] + tokenizer.eos_token, add_special_tokens=False)
        input_ids = (p_ids + a_ids)[:max_length]
        labels = ([-100] * len(p_ids) + a_ids)[:max_length]
        if all(x == -100 for x in labels):
            skipped += 1
            continue
        samples.append({"input_ids": input_ids, "labels": labels, "task": r["task"]})
    return samples, skipped


def make_batch(batch, pad_id: int, device: str):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attn_mask, labels = [], [], []
    for x in batch:
        pad = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad)
        attn_mask.append([1] * len(x["input_ids"]) + [0] * pad)
        labels.append(x["labels"] + [-100] * pad)
    return (
        torch.tensor(input_ids, dtype=torch.long, device=device),
        torch.tensor(attn_mask, dtype=torch.long, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
    )


@torch.inference_mode()
def evaluate(model, val_samples, pad_id: int, device: str, dtype):
    model.eval()
    tot = 0.0
    n = 0
    for i in range(0, len(val_samples), BATCH_SIZE):
        ids, mask, labels = make_batch(val_samples[i : i + BATCH_SIZE], pad_id, device)
        with torch.amp.autocast("cuda", dtype=dtype):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        tot += float(loss.item())
        n += 1
    model.train()
    return tot / max(n, 1)


def main():
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = "cuda"
    use_bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | dtype: {dtype}", flush=True)

    if not STEREO_DIR.exists():
        assert DATASET_ZIP.exists(), f"Missing {DATASET_ZIP}"
        print(f"Unzipping {DATASET_ZIP}...", flush=True)
        with zipfile.ZipFile(DATASET_ZIP, "r") as zf:
            zf.extractall(WORK_DIR)

    # 1. Encode all 500 dialogues with SNAC 24kHz
    print("Loading SNAC 24kHz...", flush=True)
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    data = build_snac_dataset(STEREO_DIR, snac_model, device)
    print(
        f"Train records: {len(data['train'])} {dict(Counter(r['task'] for r in data['train']))}\n"
        f"Val records  : {len(data['val'])} {dict(Counter(r['task'] for r in data['val']))}",
        flush=True,
    )

    # 2. Load Qwen2.5-1.5B-Instruct & expand vocab with SNAC tokens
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
    print(f"Vocab expanded: {orig_v:,} + {added:,} = {len(tokenizer):,}", flush=True)

    print("Tokenizing train & validation sets...", flush=True)
    train_samples, tr_skip = tokenize_records(data["train"], tokenizer)
    val_samples, va_skip = tokenize_records(data["val"], tokenizer)
    print(f"Tokenized: {len(train_samples)} train (skip {tr_skip}), {len(val_samples)} val (skip {va_skip})", flush=True)

    # Free SNAC from VRAM during training to maximize headroom
    snac_model.cpu()
    torch.cuda.empty_cache()

    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=dtype, use_kernels=False).to(device)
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

    # Keep trainable params in fp32 for clean AdamW updates under bf16 autocast
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    for p in trainable_params:
        p.data = p.data.float()

    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.01)
    micro_per_epoch = math.ceil(len(train_samples) / BATCH_SIZE)
    opt_steps_per_epoch = math.ceil(micro_per_epoch / GRAD_ACCUM)
    total_opt_steps = NUM_EPOCHS * opt_steps_per_epoch
    warmup_steps = max(30, int(0.05 * total_opt_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 3. Training loop with validation + best checkpoint saving
    print(f"\n=== STARTING SPEECHGPT-500 TRAINING ({NUM_EPOCHS} epochs, {total_opt_steps} opt steps, eff_bs={BATCH_SIZE*GRAD_ACCUM}) ===", flush=True)
    t_train = time.time()
    rng = np.random.default_rng(42)
    best_val = float("inf")
    best_epoch = 0
    history = []
    adapter_dir = OUTPUT_DIR / "best_speechgpt_thai_adapter"

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        perm = rng.permutation(len(train_samples))
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_micro = 0
        opt_step = 0

        for step_idx, start in enumerate(range(0, len(train_samples), BATCH_SIZE), 1):
            batch = [train_samples[j] for j in perm[start : start + BATCH_SIZE]]
            ids, mask, labels = make_batch(batch, tokenizer.pad_token_id, device)

            with torch.amp.autocast("cuda", dtype=dtype):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
                scaled_loss = loss / GRAD_ACCUM

            scaled_loss.backward()
            ep_loss += float(loss.item())
            n_micro += 1

            if step_idx % GRAD_ACCUM == 0 or start + BATCH_SIZE >= len(train_samples):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 150 == 0:
                    print(
                        f"  [Ep {epoch}/{NUM_EPOCHS} | step {opt_step}/{opt_steps_per_epoch}] "
                        f"running_loss={ep_loss/n_micro:.4f} | lr={scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )

        tr_loss = ep_loss / max(n_micro, 1)
        va_loss = evaluate(model, val_samples, tokenizer.pad_token_id, device, dtype)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 4), "val_loss": round(va_loss, 4)})

        marker = ""
        if va_loss < best_val:
            best_val = va_loss
            best_epoch = epoch
            marker = "  <-- BEST VAL"
            model.save_pretrained(adapter_dir)
            tokenizer.save_pretrained(adapter_dir)

        print(f"Epoch [{epoch:02d}/{NUM_EPOCHS:02d}] | train_loss={tr_loss:.4f} | val_loss={va_loss:.4f}{marker}", flush=True)

    train_sec = time.time() - t_train
    print(f"\nTraining finished in {train_sec:.1f}s! Best val_loss={best_val:.4f} at epoch {best_epoch}", flush=True)

    # 4. Reload best adapter & run End-to-End UNSEEN tests (ASR, TTS, Chain-of-Modality)
    print("\n=== RUNNING END-TO-END TESTS ON UNSEEN VALIDATION DIALOGUES ===", flush=True)
    snac_model.to(device)
    # Reload best weights cleanly via PeftModel on the base model
    from peft import PeftModel
    del optimizer
    torch.cuda.empty_cache()
    base_eval = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=dtype, use_kernels=False).to(device)
    base_eval.resize_token_embeddings(len(tokenizer))
    eval_model = PeftModel.from_pretrained(base_eval, adapter_dir).eval().to(device)
    eval_model.config.use_cache = True

    @torch.inference_mode()
    def gen(prompt: str, max_new_tokens: int = 550, temperature: float = 0.2):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = eval_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            top_p=0.9 if temperature > 0 else None,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False)

    # Pick the EXACT SAME 3 unseen dialogues tested on Qwen-Moshi v1 & v2!
    target_ids = [d for d in ["dialogue_0046", "dialogue_0165", "dialogue_0384"] if d in data["val_raw"]]
    if len(target_ids) < 3:
        target_ids = list(data["val_raw"].keys())[:3]

    asr_tests, tts_tests, com_tests = [], [], []
    for dlg_id in target_ids:
        entry = data["val_raw"][dlg_id]
        persona = entry["persona"]
        turns = entry["turns"]
        # Pick the first USER -> AI Q&A pair
        pair = next(((a, b) for a, b in zip(turns, turns[1:]) if a["speaker"] == "SPEAKER_USER" and b["speaker"] == "SPEAKER_MAIN"), None)
        if not pair:
            continue
        u_q, u_a = pair

        # 1) Unseen ASR
        p_asr = SYSTEM_PREFIX + f"[Human]: ถอดเสียงภาษาไทยเป็นข้อความ: <sosp>{u_q['tokens']}<eosp><eoh> [SpeechGPT]:"
        asr_pred = gen(p_asr, max_new_tokens=90, temperature=0.0).replace(tokenizer.eos_token, "").strip()
        asr_tests.append({"dlg_id": dlg_id, "gt": u_q["text"], "pred": asr_pred})
        print(f"\n[UNSEEN ASR | {dlg_id}]\n  GT  : {u_q['text']}\n  PRED: {asr_pred}", flush=True)

        # 2) Unseen TTS
        p_tts = SYSTEM_PREFIX + f"[Human]: อ่านออกเสียงข้อความภาษาไทยนี้: {u_a['text']}<eoh> [SpeechGPT]:"
        tts_out = gen(p_tts, max_new_tokens=550, temperature=0.2)
        tts_wav = decode_snac_str_to_wav(tts_out, snac_model, device)
        tts_dur = 0.0
        tts_fname = f"unseen_tts_{dlg_id}.wav"
        if tts_wav is not None:
            sf.write(OUTPUT_DIR / tts_fname, tts_wav, SNAC_SR, subtype="PCM_16")
            tts_dur = round(len(tts_wav) / SNAC_SR, 2)
        tts_tests.append({"dlg_id": dlg_id, "text_in": u_a["text"], "dur_sec": tts_dur, "tokens": tts_out.count("<s"), "wav": tts_fname})
        print(f"[UNSEEN TTS | {dlg_id}] {tts_dur}s ({tts_out.count('<s')} SNAC tokens) | text='{u_a['text'][:55]}'", flush=True)

        # 3) Unseen Chain-of-Modality Voice-to-Voice (with User question + AI answer stitched WAV!)
        p_com = (
            SYSTEM_PREFIX
            + f"[Persona]: {persona}\n"
            + f"[Human]: This is a speech instruction: <sosp>{u_q['tokens']}<eosp>. "
            + "Respond step by step: [tq], [ta], then [ua] speech.<eoh> [SpeechGPT]:"
        )
        com_out = gen(p_com, max_new_tokens=650, temperature=0.2)
        com_text = com_out.split("<sosp>")[0].replace(tokenizer.eos_token, "").strip()
        com_wav = decode_snac_str_to_wav(com_out, snac_model, device)
        com_dur = 0.0
        com_a_fname = f"unseen_com_ai_{dlg_id}.wav"
        com_pair_fname = f"unseen_com_qa_{dlg_id}.wav"
        if com_wav is not None:
            sf.write(OUTPUT_DIR / com_a_fname, com_wav, SNAC_SR, subtype="PCM_16")
            com_dur = round(len(com_wav) / SNAC_SR, 2)
            # Stitch [User question audio] + 0.35s pause + [Model AI voice answer] for easy listening!
            orig_st, _ = sf.read(u_q["wav_path"], dtype="float32")
            q_clip = orig_st[int(u_q["start"] * SNAC_SR) : int(u_q["end"] * SNAC_SR), u_q["ch"]]
            gap = np.zeros(int(0.35 * SNAC_SR), dtype=np.float32)
            stitched = np.concatenate([q_clip, gap, com_wav.astype(np.float32)])
            sf.write(OUTPUT_DIR / com_pair_fname, stitched, SNAC_SR, subtype="PCM_16")
        com_tests.append({
            "dlg_id": dlg_id,
            "topic": entry["topic"],
            "persona": persona,
            "gt_query": u_q["text"],
            "gt_answer": u_a["text"],
            "model_com_text": com_text,
            "dur_sec": com_dur,
            "tokens": com_out.count("<s"),
            "ai_wav": com_a_fname,
            "qa_wav": com_pair_fname,
        })
        print(f"[UNSEEN CoM | {dlg_id}] {com_dur}s ({com_out.count('<s')} tokens)\n  Model: {com_text}", flush=True)

    summary = {
        "architecture": "SpeechGPT-Thai: Qwen2.5-1.5B-Instruct (LoRA r=32 + embed_tokens/lm_head) + SNAC 24kHz",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "dataset": {
            "dialogues": 500,
            "train_samples": len(train_samples),
            "val_samples": len(val_samples),
            "task_counts_train": dict(Counter(r["task"] for r in data["train"])),
        },
        "epochs": NUM_EPOCHS,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 4),
        "train_runtime_sec": round(train_sec, 1),
        "history": history,
        "asr_tests": asr_tests,
        "tts_tests": tts_tests,
        "com_tests": com_tests,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {summary['total_elapsed_sec']}s! Saved outputs to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
