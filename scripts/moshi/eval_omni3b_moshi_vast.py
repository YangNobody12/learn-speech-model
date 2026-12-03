#!/usr/bin/env python3
"""Unseen Full-Duplex eval for Qwen2.5-Omni-3B-Moshi (best_stageB_thai.pt) on the GPU box."""
import json
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import MimiModel, Qwen2_5OmniProcessor

import train_qwen25_omni_moshi_vast as om

t0 = time.time()
DATA_DIR = Path(os.environ.get("DATA_DIR", "/workspace/omni3b_data"))
OUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/workspace/omni3b_outputs"))
device = "cuda"
dtype = torch.bfloat16

va_pkg = torch.load(DATA_DIR / "meta_val.pt", weights_only=False)
total_frames = va_pkg["total_frames"]
user_mmap = np.memmap(
    DATA_DIR / "user_audio_embs.fp16.mmap", dtype=np.float16, mode="r", shape=(total_frames, om.AUDIO_DIM)
)
val_items = va_pkg["items"]
val_th = [x for x in val_items if x["lang"] == "th"]
val_en = [x for x in val_items if x["lang"] == "en"]

processor = Qwen2_5OmniProcessor.from_pretrained(om.OMNI_MODEL_ID)
tokenizer = processor.tokenizer
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
pad_id = tokenizer.pad_token_id

model = om.QwenOmniMoshi(
    om.OMNI_MODEL_ID, DATA_DIR / "moshi_depformer_pretrained.pt", text_pad_id=pad_id, lora_rank=om.LORA_RANK, dtype=dtype
).to(device)
ckpt = torch.load(OUT_DIR / "best_stageB_thai.pt", weights_only=False)
model.load_state_dict(ckpt["state_dict"], strict=False)
model.eval()
print("Loaded best_stageB_thai.pt epoch=", ckpt["epoch"], "val_th=", ckpt["val_th"], flush=True)

mimi = MimiModel.from_pretrained("kyutai/mimi", use_kernels=False).to(device).eval()

samples = (
    [x for x in val_th if x["source"] == "omnivoice_3k"][:4]
    + [x for x in val_th if x["source"] == "f5tts_500"][:1]
    + val_en[:1]
)

reports = []
for idx, item in enumerate(samples, 1):
    T_use = min(item["T"], 250)
    off = item["mmap_offset"]
    u_emb = torch.from_numpy(np.array(user_mmap[off : off + T_use], dtype=np.float16)).unsqueeze(0).to(device, dtype=dtype)
    u_codes = item["user_codes"][:, :T_use].long().unsqueeze(0).to(device)
    p_ids = item["persona_ids"].long().unsqueeze(0).to(device)
    with torch.inference_mode():
        user_wav = mimi.decode(u_codes).audio_values[0, 0].cpu().numpy()

    cfgs = [("t070", 0.70, 200)] + ([("t035", 0.35, 50)] if idx <= 2 else [])
    for tag, ta, tk in cfgs:
        gen_ids, ai_codes, ms_f = model.stream_generate(p_ids, u_emb, temp_text=0.0, temp_audio=ta, top_k_audio=tk)
        with torch.inference_mode():
            ai_wav = mimi.decode(ai_codes).audio_values[0, 0].cpu().numpy()
        n = min(len(ai_wav), len(user_wav))
        stereo = np.stack([ai_wav[:n], user_wav[:n]], axis=1)
        name = "omni3b_%s_%02d_%s_%s.wav" % (item["lang"], idx, tag, item["id"])
        sf.write(OUT_DIR / name, np.clip(stereo, -1.0, 1.0), om.MIMI_SR, subtype="PCM_16")
        gen_str = tokenizer.decode([t for t in gen_ids if t != pad_id], skip_special_tokens=True).strip()
        reports.append(
            {"file": name, "lang": item["lang"], "temp_audio": ta, "top_k": tk, "ms_per_frame": round(ms_f, 2), "gen_text": gen_str[:250]}
        )
        print("[%02d %s] %s | %.1f ms/f | %s" % (idx, tag, name, ms_f, gen_str[:80]), flush=True)

(OUT_DIR / "results_omni3b_moshi.json").write_text(
    json.dumps(
        {"checkpoint": "best_stageB_thai.pt", "epoch": ckpt["epoch"], "val_th": ckpt["val_th"], "val_en": ckpt["val_en"], "samples": reports},
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
print("EVAL DONE in %.1fs" % (time.time() - t0), flush=True)
