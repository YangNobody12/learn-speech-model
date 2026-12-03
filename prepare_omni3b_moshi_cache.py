#!/usr/bin/env python3
"""
Stage 0: Prepare Offline Cache for `Qwen2.5-Omni-3B-Moshi`:
  1. Extract ONLY the 7M-hour Pretrained 6-Layer Depformer + embeddings + output heads
     (~350 MB) from `kyutai/moshiko-pytorch-bf16` -> `moshi_depformer_pretrained.pt`.
  2. Download Thai (~53.8h: `YOUR_ACCOUNT/YOUR_THAI_DATASET`, 3,000 OmniVoice + 500 F5-TTS)
     and English (~22h: `kyutai/DailyTalkContiguous`, 2,541 native Moshi stereo dialogues).
  3. Encode every stereo dialogue with:
     - `kyutai/mimi` (8 codebooks @ 12.5 Hz) for AI Left + User Right
     - `Qwen/Qwen2.5-Omni-3B` Pretrained Audio Tower (32L, 16 kHz -> 25 Hz -> 12.5 Hz, d=2048)
       for User Right, stored in a compact NVMe memory-mapped float16 file (`user_audio_embs.fp16.mmap`)!
     - Language + Voice + Persona Prefix: `[LANG:TH][VOICE:ai_neutral] [Persona]: ...`
"""

import json
import os
import time
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import (
    AutoTokenizer,
    MimiModel,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/omni3b_data"))
RAW_DIR = WORK_DIR / "raw"
OMNI_MODEL_ID = os.environ.get("OMNI_MODEL_ID", "Qwen/Qwen2.5-Omni-3B")
TH_REPO_ID = os.environ.get("TH_REPO_ID", "YOUR_ACCOUNT/YOUR_THAI_DATASET")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or None

MIMI_BATCH_STEREO = int(os.environ.get("MIMI_BATCH_STEREO", "4"))
MAX_DIALOGUE_SEC = 90.0
MIN_DIALOGUE_SEC = 4.0

N_Q = 8
MIMI_SR = 24000
OMNI_SR = 16000
FRAME_RATE = 12.5
AUDIO_DIM = 2048


def extract_moshi_pretrained_depformer(out_pt: Path):
    """Download kyutai/moshiko-pytorch-bf16 and extract ONLY the 161 Depformer + Mimi head tensors."""
    if out_pt.exists():
        print(f"[OK] Cached Moshi pretrained Depformer exists: {out_pt}", flush=True)
        return

    print("\n=== [0/3] Extracting Pretrained 6L Depformer from kyutai/moshiko-pytorch-bf16 ===", flush=True)
    t0 = time.time()
    st_path = Path(
        hf_hub_download(
            repo_id="kyutai/moshiko-pytorch-bf16",
            filename="model.safetensors",
            token=HF_TOKEN,
        )
    )
    print(f"Downloaded moshiko model.safetensors in {time.time()-t0:.1f}s", flush=True)

    dep_state = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if (
                k.startswith("depformer.layers.")
                or k.startswith("depformer_emb.")
                or k.startswith("linears.")
            ):
                dep_state[k] = f.get_tensor(k).to(torch.bfloat16)

    print(f"Extracted {len(dep_state)} pretrained Moshi Depformer tensors -> {out_pt}", flush=True)
    assert len(dep_state) >= 130, f"Unexpected key count: {len(dep_state)}"
    torch.save(dep_state, out_pt)

    # เก็บไฟล์ต้นทางใน Hugging Face cache เพื่อให้โปรเจกต์อื่นใช้งานต่อได้


def align_words_to_frames(alignments: list[tuple[str, float, float]], T: int, tokenizer, pad_id: int) -> torch.Tensor:
    text_stream = torch.full((T,), pad_id, dtype=torch.int32)
    first_chunk = True
    for chunk_text, s_sec, e_sec in alignments:
        txt = chunk_text.strip()
        if not txt:
            continue
        tok_ids = tokenizer.encode(txt if first_chunk else (" " + txt), add_special_tokens=False)
        first_chunk = False
        if not tok_ids:
            continue
        s_f = max(0, min(T - 1, int(round(s_sec * FRAME_RATE))))
        e_f = max(s_f + 1, min(T, int(round(e_sec * FRAME_RATE))))
        span = max(1, e_f - s_f)
        for ti, tid in enumerate(tok_ids):
            pos = s_f + int(ti * span / max(len(tok_ids), 1))
            while pos < T and text_stream[pos] != pad_id:
                pos += 1
            if pos >= T:
                break
            text_stream[pos] = tid
    return text_stream


def resample_stereo_24k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == MIMI_SR:
        return audio.astype(np.float32)
    left = librosa.resample(audio[:, 0].astype(np.float32), orig_sr=sr, target_sr=MIMI_SR)
    right = librosa.resample(audio[:, 1].astype(np.float32), orig_sr=sr, target_sr=MIMI_SR)
    return np.stack([left, right], axis=1).astype(np.float32)


@torch.inference_mode()
def encode_mimi_batch(mimi: MimiModel, stereo_list: list[np.ndarray], device: str):
    if not stereo_list:
        return []
    frame_samples = int(MIMI_SR / FRAME_RATE)  # 1920
    lengths = [s.shape[0] for s in stereo_list]
    pad_len = ((max(lengths) + frame_samples - 1) // frame_samples) * frame_samples
    B = len(stereo_list)
    batch = np.zeros((2 * B, 1, pad_len), dtype=np.float32)
    for i, st in enumerate(stereo_list):
        n = st.shape[0]
        batch[2 * i, 0, :n] = st[:, 0]
        batch[2 * i + 1, 0, :n] = st[:, 1]
    tensor = torch.from_numpy(batch).to(device, non_blocking=True)
    codes = mimi.encode(tensor, num_quantizers=N_Q).audio_codes.cpu().to(torch.int16)
    out = []
    for i, n in enumerate(lengths):
        t_i = max(1, min(codes.shape[2], int(round(n / frame_samples))))
        out.append((codes[2 * i, :, :t_i].clone(), codes[2 * i + 1, :, :t_i].clone()))
    return out


@torch.inference_mode()
def encode_omni_audio_tower(
    thinker: Qwen2_5OmniThinkerForConditionalGeneration,
    feature_extractor,
    user_24k: np.ndarray,
    target_T: int,
    device: str,
) -> np.ndarray:
    """
    Encode User Right channel (24 kHz mono) via Qwen2.5-Omni-3B's PRETRAINED 32-layer Audio Tower
    and align cleanly from 25 Hz -> exact `target_T` frames @ 12.5 Hz -> (target_T, 2048) float16.
    """
    user_16k = librosa.resample(user_24k.astype(np.float32), orig_sr=MIMI_SR, target_sr=OMNI_SR)
    # Process in <=30s chunks (Whisper mel window limit = 30s = 3000 mel frames)
    chunk_samples = 30 * OMNI_SR
    embs_25hz = []
    for s in range(0, len(user_16k), chunk_samples):
        seg = user_16k[s : s + chunk_samples]
        if len(seg) < int(0.2 * OMNI_SR):
            continue
        feats = feature_extractor(
            seg,
            sampling_rate=OMNI_SR,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        inp = feats["input_features"].to(device, dtype=torch.bfloat16)
        mask = feats["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ao = thinker.get_audio_features(input_features=inp, feature_attention_mask=mask)
        h = ao.last_hidden_state if hasattr(ao, "last_hidden_state") else ao[0]  # (L_25, 2048)
        embs_25hz.append(h.float())

    if not embs_25hz:
        return np.zeros((target_T, AUDIO_DIM), dtype=np.float16)

    full_25 = torch.cat(embs_25hz, dim=0)  # (L_total_25, 2048)
    # Resample temporal axis cleanly from 25 Hz -> exact target_T (12.5 Hz)
    aligned = F.interpolate(
        full_25.T.unsqueeze(0),  # (1, 2048, L_25)
        size=target_T,
        mode="linear",
        align_corners=False,
    ).squeeze(0).T  # (target_T, 2048)
    return aligned.to(torch.float16).cpu().numpy()


def parse_alignments(meta: dict) -> list[tuple[str, float, float]]:
    out = []
    for item in meta.get("alignments", []):
        if isinstance(item, dict):
            if item.get("speaker") == "SPEAKER_MAIN":
                out.append((str(item.get("text", "")), float(item.get("start", 0.0)), float(item.get("end", 0.0))))
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            txt, span, spk = item
            if spk == "SPEAKER_MAIN":
                out.append((str(txt), float(span[0]), float(span[1])))
    return out


def collect_all_jobs():
    """Download Thai (53.8h) + DailyTalkContiguous (22h) and return unified job list."""
    jobs = []

    # 1. Thai Private HF Repo
    th_dir = RAW_DIR / "thai"
    th_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [1/3] Downloading Thai Private HF Repo: {TH_REPO_ID} ===", flush=True)
    t0 = time.time()
    repo_local = Path(
        snapshot_download(
            repo_id=TH_REPO_ID,
            repo_type="dataset",
            token=HF_TOKEN,
            local_dir=str(th_dir / "hf_snapshot"),
        )
    )
    print(f"Downloaded Thai repo in {time.time()-t0:.1f}s", flush=True)

    omni_dir = th_dir / "omnivoice_3k"
    if not (omni_dir / "data_stereo").exists():
        omni_dir.mkdir(parents=True, exist_ok=True)
        for zp in sorted(repo_local.glob("omnivoice_3k_part*.zip")):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(omni_dir)

    f5_dir = th_dir / "f5tts_500"
    if not (f5_dir / "data_stereo").exists():
        f5_dir.mkdir(parents=True, exist_ok=True)
        f5_zip = repo_local / "f5tts_500" / "data_stereo.zip"
        if f5_zip.exists():
            with zipfile.ZipFile(f5_zip, "r") as zf:
                zf.extractall(f5_dir)

    omni_val_ids = set()
    val_jsonl = repo_local / "val.jsonl"
    if val_jsonl.exists():
        for line in val_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                omni_val_ids.add(json.loads(line)["id"])

    for jf in sorted((omni_dir / "data_stereo").glob("dialogue_*.json")):
        wp = jf.with_suffix(".wav")
        if wp.exists():
            jobs.append(("th", "omnivoice_3k", "val" if jf.stem in omni_val_ids else "train", jf, wp))

    f5_jsons = sorted((f5_dir / "data_stereo").glob("dialogue_*.json"))
    f5_val_set = {jf.stem for jf in f5_jsons[-25:]}
    for jf in f5_jsons:
        wp = jf.with_suffix(".wav")
        if wp.exists():
            jobs.append(("th", "f5tts_500", "val" if jf.stem in f5_val_set else "train", jf, wp))

    # 2. English kyutai/DailyTalkContiguous (~22h native Moshi stereo)
    dt_dir = RAW_DIR / "dailytalk"
    print("\n=== [2/3] Downloading kyutai/DailyTalkContiguous (~22h EN) ===", flush=True)
    t1 = time.time()
    dt_local = Path(
        snapshot_download(
            repo_id="kyutai/DailyTalkContiguous",
            repo_type="dataset",
            local_dir=str(dt_dir),
        )
    )
    print(f"Downloaded DailyTalkContiguous in {time.time()-t1:.1f}s", flush=True)

    dt_jsons = sorted((dt_local / "data_stereo").glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999999)
    dt_val_set = {p.stem for p in dt_jsons[-130:]}
    for jf in dt_jsons:
        wp = jf.with_suffix(".wav")
        if wp.exists():
            jobs.append(("en", "dailytalk", "val" if jf.stem in dt_val_set else "train", jf, wp))

    print(f"Total dialogues collected: {len(jobs)}", flush=True)
    return jobs


def main():
    if TH_REPO_ID == "YOUR_ACCOUNT/YOUR_THAI_DATASET":
        raise SystemExit("กรุณากำหนด TH_REPO_ID เป็นชุดข้อมูลที่คุณมีสิทธิ์เข้าถึงก่อนรัน")
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    # Step 0: Extract Moshi pretrained 6L Depformer
    extract_moshi_pretrained_depformer(WORK_DIR / "moshi_depformer_pretrained.pt")

    meta_train_p = WORK_DIR / "meta_train.pt"
    meta_val_p = WORK_DIR / "meta_val.pt"
    mmap_p = WORK_DIR / "user_audio_embs.fp16.mmap"
    if meta_train_p.exists() and meta_val_p.exists() and mmap_p.exists():
        print("All Stage 0 caches already exist! Skipping.", flush=True)
        return

    jobs = collect_all_jobs()

    print(f"\n=== [3/3] Encoding Mimi + Qwen2.5-Omni-3B Audio Tower for {len(jobs)} dialogues ===", flush=True)
    processor = Qwen2_5OmniProcessor.from_pretrained(OMNI_MODEL_ID)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id
    feat_ext = processor.feature_extractor

    # Load ONLY Qwen2.5-Omni-3B Thinker (skip talker & token2wav!) for Audio Tower encoding
    thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        OMNI_MODEL_ID,
        dtype=torch.bfloat16,
        use_kernels=False,
    ).to(device).eval()

    mimi = MimiModel.from_pretrained("kyutai/mimi", use_kernels=False).to(device).eval()

    # Stream user_audio_embs sequentially into binary float16 file (becomes instant np.memmap!)
    train_items, val_items = [], []
    frame_cursor = 0
    t_enc = time.time()

    with open(mmap_p, "wb") as f_mmap:
        for b_start in range(0, len(jobs), MIMI_BATCH_STEREO):
            batch_jobs = jobs[b_start : b_start + MIMI_BATCH_STEREO]
            stereos, batch_info = [], []
            for lang, src, split, jf, wp in batch_jobs:
                meta = json.loads(jf.read_text(encoding="utf-8"))
                try:
                    st, sr = sf.read(wp, dtype="float32")
                except Exception:
                    continue
                if st.ndim != 2 or st.shape[1] != 2 or len(st) < int(MIN_DIALOGUE_SEC * sr):
                    continue
                st = resample_stereo_24k(st, sr)
                if len(st) > int(MAX_DIALOGUE_SEC * MIMI_SR):
                    st = st[: int(MAX_DIALOGUE_SEC * MIMI_SR)]
                stereos.append(st)
                batch_info.append((lang, src, split, jf.stem, meta, str(wp)))

            if not stereos:
                continue

            mimi_out = encode_mimi_batch(mimi, stereos, device)
            for st, (lang, src, split, stem, meta, wp_str), (ai_c, usr_c) in zip(stereos, batch_info, mimi_out):
                T = int(ai_c.shape[1])
                user_emb = encode_omni_audio_tower(thinker, feat_ext, st[:, 1], T, device)  # (T, 2048) fp16
                assert user_emb.shape == (T, AUDIO_DIM)
                f_mmap.write(user_emb.tobytes())

                if lang == "th":
                    persona = meta.get("persona", "คุณคือผู้ช่วยเสียงภาษาไทยที่สุภาพและเป็นกันเอง")
                    ai_voice = meta.get("ai_voice") or (meta.get("turns", [{}])[0].get("voice_id") if meta.get("turns") else "ai_neutral")
                    if ai_voice not in ("ai_neutral", "ai_friendly"):
                        ai_voice = "ai_neutral"
                    prefix_str = f"[LANG:TH][VOICE:{ai_voice}] [Persona]: {persona}\n"
                else:
                    persona = "You are a helpful, friendly, and natural English voice assistant."
                    ai_voice = "en_main"
                    prefix_str = f"[LANG:EN][VOICE:{ai_voice}] [Persona]: {persona}\n"

                persona_ids = torch.tensor(tokenizer.encode(prefix_str, add_special_tokens=True), dtype=torch.int32)
                alns = parse_alignments(meta)
                text_stream = align_words_to_frames(alns, T, tokenizer, pad_id)

                item = {
                    "id": f"{src}_{stem}",
                    "lang": lang,
                    "source": src,
                    "ai_voice": ai_voice,
                    "persona": persona,
                    "wav_path": wp_str if split == "val" else "",
                    "T": T,
                    "mmap_offset": frame_cursor,
                    "persona_ids": persona_ids,
                    "text_stream": text_stream,
                    "ai_codes": ai_c,
                    "user_codes": usr_c,
                }
                frame_cursor += T
                if split == "val":
                    val_items.append(item)
                else:
                    train_items.append(item)

            done = min(b_start + MIMI_BATCH_STEREO, len(jobs))
            if done % 300 < MIMI_BATCH_STEREO or done == len(jobs):
                hrs = frame_cursor / FRAME_RATE / 3600.0
                gb = (frame_cursor * AUDIO_DIM * 2) / (1024**3)
                print(
                    f"  [Cache] {done:4d}/{len(jobs)} | {hrs:.2f}h | mmap={gb:.2f} GB | {time.time()-t_enc:.1f}s",
                    flush=True,
                )

    torch.save({"total_frames": frame_cursor, "items": train_items}, meta_train_p)
    torch.save({"total_frames": frame_cursor, "items": val_items}, meta_val_p)

    def hrs_of(lst):
        return round(sum(x["T"] for x in lst) / FRAME_RATE / 3600.0, 2)

    stats = {
        "total_frames": frame_cursor,
        "mmap_gb": round((frame_cursor * AUDIO_DIM * 2) / (1024**3), 2),
        "train_th_count": sum(1 for x in train_items if x["lang"] == "th"),
        "train_th_hours": hrs_of([x for x in train_items if x["lang"] == "th"]),
        "train_en_count": sum(1 for x in train_items if x["lang"] == "en"),
        "train_en_hours": hrs_of([x for x in train_items if x["lang"] == "en"]),
        "val_th_count": sum(1 for x in val_items if x["lang"] == "th"),
        "val_th_hours": hrs_of([x for x in val_items if x["lang"] == "th"]),
        "val_en_count": sum(1 for x in val_items if x["lang"] == "en"),
        "val_en_hours": hrs_of([x for x in val_items if x["lang"] == "en"]),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (WORK_DIR / "prep_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== STAGE 0 CACHE COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
