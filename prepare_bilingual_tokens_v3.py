#!/usr/bin/env python3
"""
Stage 0: Download & Offline Pre-Tokenize ~120 Hours of Bilingual (EN 70h + TH 53.8h)
Full-Duplex Stereo Audio into compact `kyutai/mimi` (8 codebooks @ 12.5 Hz) + Qwen2.5 text token caches.

Sources:
  1. Thai (~53.8h): Private HF repo `YOUR_ACCOUNT/YOUR_THAI_DATASET`
     - 3,000 OmniVoice stereo dialogues (49.69h): 2,850 train / 150 unseen val
     - 500 F5-TTS-TH-V2 stereo dialogues (4.10h): 475 train / 25 unseen cross-TTS val
  2. English (~22h): Public HF repo `kyutai/DailyTalkContiguous`
     - 2,541 native Moshi stereo dialogues: ~2,411 train / 130 unseen val
  3. English (~50h): Public HF repo `ssz1111/SpokenWOZ-Train-Audio` + `ssz1111/SpokenWOZ-Train-Text`
     - Real human-to-human task dialogues with exact ms word timestamps, converted cleanly to 24 kHz Stereo
       (Left = system/SPEAKER_MAIN, Right = user/SPEAKER_USER) and sliced into <=60s segments.

Output (in WORK_DIR):
  - cache_train_th.pt, cache_val_th.pt
  - cache_train_en.pt, cache_val_en.pt
  - prep_stats.json
"""

import json
import os
import random
import tarfile
import time
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from scipy import signal
from transformers import AutoTokenizer, MimiModel

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/v3_data"))
RAW_DIR = WORK_DIR / "raw"
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
TH_REPO_ID = os.environ.get("TH_REPO_ID", "YOUR_ACCOUNT/YOUR_THAI_DATASET")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip() or None

TARGET_EN_SPOKENWOZ_HOURS = float(os.environ.get("TARGET_EN_SPOKENWOZ_HOURS", "50.0"))
MIMI_BATCH_STEREO = int(os.environ.get("MIMI_BATCH_STEREO", "8"))
MAX_SEG_SEC = 60.0
MIN_SEG_SEC = 4.0

N_Q = 8
MIMI_SR = 24000
FRAME_RATE = 12.5


def align_words_to_frames(
    alignments: list[tuple[str, float, float]],
    T: int,
    tokenizer,
    text_pad_id: int,
) -> torch.Tensor:
    """Place SPEAKER_MAIN text chunks/words onto exact 12.5 Hz frame grid."""
    text_stream = torch.full((T,), text_pad_id, dtype=torch.int32)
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
            while pos < T and text_stream[pos] != text_pad_id:
                pos += 1
            if pos >= T:
                break
            text_stream[pos] = tid
    return text_stream


def resample_stereo_24k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample (N, 2) or (N,) audio cleanly to 24,000 Hz float32."""
    if sr == MIMI_SR:
        return audio.astype(np.float32)
    if audio.ndim == 1:
        return librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=MIMI_SR).astype(np.float32)
    left = librosa.resample(audio[:, 0].astype(np.float32), orig_sr=sr, target_sr=MIMI_SR)
    right = librosa.resample(audio[:, 1].astype(np.float32), orig_sr=sr, target_sr=MIMI_SR)
    return np.stack([left, right], axis=1).astype(np.float32)


@torch.inference_mode()
def mimi_encode_batch(
    mimi: MimiModel,
    stereo_list: list[np.ndarray],
    device: str,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    Encode a list of stereo (N_i, 2) float32 24kHz arrays on GPU in one batched Mimi forward pass.
    Returns list of (ai_codes_int16 [8, T_i], user_codes_int16 [8, T_i]).
    """
    if not stereo_list:
        return []
    lengths = [s.shape[0] for s in stereo_list]
    max_len = max(lengths)
    # Pad max_len to multiple of 1920 samples (1 Mimi frame = 80ms @ 24kHz)
    frame_samples = int(MIMI_SR / FRAME_RATE)  # 1920
    pad_len = ((max_len + frame_samples - 1) // frame_samples) * frame_samples

    B = len(stereo_list)
    # Pack Left (AI) and Right (User) into a single (2*B, 1, pad_len) batch
    batch = np.zeros((2 * B, 1, pad_len), dtype=np.float32)
    for i, st in enumerate(stereo_list):
        n = st.shape[0]
        batch[2 * i, 0, :n] = st[:, 0]
        batch[2 * i + 1, 0, :n] = st[:, 1]

    tensor = torch.from_numpy(batch).to(device, non_blocking=True)
    codes = mimi.encode(tensor, num_quantizers=N_Q).audio_codes.cpu().to(torch.int16)  # (2B, 8, T_max)

    results = []
    for i, n in enumerate(lengths):
        t_i = max(1, min(codes.shape[2], int(round(n / frame_samples))))
        ai_c = codes[2 * i, :, :t_i].clone()
        usr_c = codes[2 * i + 1, :, :t_i].clone()
        results.append((ai_c, usr_c))
    return results


def parse_thai_alignments(meta: dict) -> list[tuple[str, float, float]]:
    """Support both dict alignments (OmniVoice 3k) and list alignments (F5-TTS 500)."""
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


def prepare_thai(mimi: MimiModel, tokenizer, device: str):
    """Download & pre-tokenize 3,000 OmniVoice + 500 F5-TTS Thai stereo dialogues."""
    th_dir = RAW_DIR / "thai"
    th_dir.mkdir(parents=True, exist_ok=True)
    omni_dir = th_dir / "omnivoice_3k"
    f5_dir = th_dir / "f5tts_500"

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

    # Extract OmniVoice 6 zips
    if not (omni_dir / "data_stereo").exists():
        omni_dir.mkdir(parents=True, exist_ok=True)
        for zp in sorted(repo_local.glob("omnivoice_3k_part*.zip")):
            print(f"  Extracting {zp.name} ...", flush=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(omni_dir)

    # Extract F5-TTS 500 zip
    if not (f5_dir / "data_stereo").exists():
        f5_dir.mkdir(parents=True, exist_ok=True)
        f5_zip = repo_local / "f5tts_500" / "data_stereo.zip"
        if f5_zip.exists():
            print(f"  Extracting {f5_zip.name} ...", flush=True)
            with zipfile.ZipFile(f5_zip, "r") as zf:
                zf.extractall(f5_dir)

    # Read OmniVoice val IDs (150 unseen)
    omni_val_ids = set()
    val_jsonl = repo_local / "val.jsonl"
    if val_jsonl.exists():
        for line in val_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                omni_val_ids.add(json.loads(line)["id"])

    # Collect jobs
    jobs = []
    omni_jsons = sorted((omni_dir / "data_stereo").glob("dialogue_*.json"))
    for jf in omni_jsons:
        wp = jf.with_suffix(".wav")
        if wp.exists():
            split = "val" if jf.stem in omni_val_ids else "train"
            jobs.append(("omnivoice_3k", split, jf, wp))

    f5_jsons = sorted((f5_dir / "data_stereo").glob("dialogue_*.json"))
    # Last 25 of F5-TTS 500 as unseen cross-TTS validation
    f5_val_set = {jf.stem for jf in f5_jsons[-25:]}
    for jf in f5_jsons:
        wp = jf.with_suffix(".wav")
        if wp.exists():
            split = "val" if jf.stem in f5_val_set else "train"
            jobs.append(("f5tts_500", split, jf, wp))

    print(f"Encoding {len(jobs)} Thai stereo dialogues with Mimi (bs={MIMI_BATCH_STEREO}) ...", flush=True)
    text_pad_id = tokenizer.pad_token_id
    train_items, val_items = [], []
    t_enc = time.time()

    for b_start in range(0, len(jobs), MIMI_BATCH_STEREO):
        batch_jobs = jobs[b_start : b_start + MIMI_BATCH_STEREO]
        stereos, metas = [], []
        for src, split, jf, wp in batch_jobs:
            meta = json.loads(jf.read_text(encoding="utf-8"))
            st, sr = sf.read(wp, dtype="float32")
            if st.ndim != 2 or st.shape[1] != 2 or len(st) < int(MIN_SEG_SEC * sr):
                continue
            st = resample_stereo_24k(st, sr)
            # Cap single dialogue at 120s max
            if len(st) > int(120.0 * MIMI_SR):
                st = st[: int(120.0 * MIMI_SR)]
            stereos.append(st)
            metas.append((src, split, meta, str(wp)))

        encoded = mimi_encode_batch(mimi, stereos, device)
        for (src, split, meta, wp_str), (ai_c, usr_c) in zip(metas, encoded):
            T = ai_c.shape[1]
            persona = meta.get("persona", "คุณคือผู้ช่วยเสียงภาษาไทยที่สุภาพและเป็นกันเอง")
            persona_ids = torch.tensor(
                tokenizer.encode(f"[LANG:TH] [Persona]: {persona}\n", add_special_tokens=True),
                dtype=torch.int32,
            )
            alns = parse_thai_alignments(meta)
            text_stream = align_words_to_frames(alns, T, tokenizer, text_pad_id)
            item = {
                "id": f"{src}_{meta['id']}",
                "lang": "th",
                "source": src,
                "topic": meta.get("topic", ""),
                "persona": persona,
                "wav_path": wp_str if split == "val" else "",
                "T": int(T),
                "persona_ids": persona_ids,
                "text_stream": text_stream,
                "ai_codes": ai_c,
                "user_codes": usr_c,
            }
            if split == "val":
                val_items.append(item)
            else:
                train_items.append(item)

        done = min(b_start + MIMI_BATCH_STEREO, len(jobs))
        if done % 400 < MIMI_BATCH_STEREO or done == len(jobs):
            h_tot = sum(x["T"] for x in train_items + val_items) / FRAME_RATE / 3600.0
            print(f"  [TH] {done:4d}/{len(jobs)} | {h_tot:.2f}h | {time.time()-t_enc:.1f}s", flush=True)

    return train_items, val_items


def prepare_dailytalk(mimi: MimiModel, tokenizer, device: str):
    """Download & pre-tokenize kyutai/DailyTalkContiguous (~22h native Moshi EN stereo)."""
    dt_dir = RAW_DIR / "dailytalk"
    print("\n=== [2/3] Downloading kyutai/DailyTalkContiguous ===", flush=True)
    t0 = time.time()
    repo_local = Path(
        snapshot_download(
            repo_id="kyutai/DailyTalkContiguous",
            repo_type="dataset",
            local_dir=str(dt_dir),
        )
    )
    print(f"Downloaded DailyTalkContiguous in {time.time()-t0:.1f}s", flush=True)

    stereo_dir = repo_local / "data_stereo"
    jsons = sorted(stereo_dir.glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 999999)
    # Last 130 dialogues as unseen EN validation
    val_set = {p.stem for p in jsons[-130:]}
    jobs = [(("val" if jf.stem in val_set else "train"), jf, jf.with_suffix(".wav")) for jf in jsons if jf.with_suffix(".wav").exists()]

    print(f"Encoding {len(jobs)} DailyTalkContiguous EN stereo dialogues ...", flush=True)
    text_pad_id = tokenizer.pad_token_id
    default_persona = "You are a helpful, friendly, and natural English voice assistant having a casual conversation."
    persona_ids_default = torch.tensor(
        tokenizer.encode(f"[LANG:EN] [Persona]: {default_persona}\n", add_special_tokens=True),
        dtype=torch.int32,
    )

    train_items, val_items = [], []
    t_enc = time.time()

    for b_start in range(0, len(jobs), MIMI_BATCH_STEREO):
        batch_jobs = jobs[b_start : b_start + MIMI_BATCH_STEREO]
        stereos, metas = [], []
        for split, jf, wp in batch_jobs:
            meta = json.loads(jf.read_text(encoding="utf-8"))
            st, sr = sf.read(wp, dtype="float32")
            if st.ndim != 2 or st.shape[1] != 2 or len(st) < int(MIN_SEG_SEC * sr):
                continue
            st = resample_stereo_24k(st, sr)
            if len(st) > int(120.0 * MIMI_SR):
                st = st[: int(120.0 * MIMI_SR)]
            stereos.append(st)
            metas.append((split, jf.stem, meta, str(wp)))

        encoded = mimi_encode_batch(mimi, stereos, device)
        for (split, stem, meta, wp_str), (ai_c, usr_c) in zip(metas, encoded):
            T = ai_c.shape[1]
            alns = []
            for entry in meta.get("alignments", []):
                if isinstance(entry, (list, tuple)) and len(entry) == 3:
                    txt, span, spk = entry
                    if spk == "SPEAKER_MAIN":
                        alns.append((str(txt), float(span[0]), float(span[1])))
            text_stream = align_words_to_frames(alns, T, tokenizer, text_pad_id)
            item = {
                "id": f"dailytalk_{stem}",
                "lang": "en",
                "source": "dailytalk",
                "topic": "casual_en",
                "persona": default_persona,
                "wav_path": wp_str if split == "val" else "",
                "T": int(T),
                "persona_ids": persona_ids_default.clone(),
                "text_stream": text_stream,
                "ai_codes": ai_c,
                "user_codes": usr_c,
            }
            if split == "val":
                val_items.append(item)
            else:
                train_items.append(item)

        done = min(b_start + MIMI_BATCH_STEREO, len(jobs))
        if done % 400 < MIMI_BATCH_STEREO or done == len(jobs):
            h_tot = sum(x["T"] for x in train_items + val_items) / FRAME_RATE / 3600.0
            print(f"  [EN-DailyTalk] {done:4d}/{len(jobs)} | {h_tot:.2f}h | {time.time()-t_enc:.1f}s", flush=True)

    return train_items, val_items


def split_mono_by_words(audio_24k: np.ndarray, log_turns: list[dict]) -> tuple[np.ndarray, list[tuple[str, float, float]]]:
    """
    Build clean 2-channel 24 kHz Stereo from SpokenWOZ mono audio using exact ms word boundaries:
      - Left (Ch 0) = system (SPEAKER_MAIN)
      - Right (Ch 1) = user (SPEAKER_USER)
    Returns (stereo [N, 2], system_word_alignments).
    """
    n = len(audio_24k)
    left_mask = np.zeros(n, dtype=np.float32)
    right_mask = np.zeros(n, dtype=np.float32)
    sys_alns = []

    fade_n = int(0.025 * MIMI_SR)
    pad_n = int(0.060 * MIMI_SR)

    for turn in log_turns:
        tag = turn.get("tag", "")
        words = turn.get("words") or []
        if not words:
            continue
        valid_starts = [w["BeginTime"] for w in words if "BeginTime" in w]
        valid_ends = [w["EndTime"] for w in words if "EndTime" in w]
        if not valid_starts or not valid_ends:
            continue
        t_s = max(0, int(round(min(valid_starts) / 1000.0 * MIMI_SR)) - pad_n)
        t_e = min(n, int(round(max(valid_ends) / 1000.0 * MIMI_SR)) + pad_n)
        if t_e <= t_s:
            continue

        # Smooth trapezoidal mask for this turn
        seg_len = t_e - t_s
        mask = np.ones(seg_len, dtype=np.float32)
        fn = min(fade_n, seg_len // 4)
        if fn > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn, dtype=np.float32)))
            mask[:fn] = ramp
            mask[-fn:] = ramp[::-1]

        if tag == "system":
            left_mask[t_s:t_e] = np.maximum(left_mask[t_s:t_e], mask)
            for w in words:
                if "Word" in w and "BeginTime" in w and "EndTime" in w:
                    sys_alns.append((str(w["Word"]), w["BeginTime"] / 1000.0, w["EndTime"] / 1000.0))
        else:
            right_mask[t_s:t_e] = np.maximum(right_mask[t_s:t_e], mask)

    left = audio_24k * left_mask
    right = audio_24k * right_mask
    stereo = np.stack([left, right], axis=1).astype(np.float32)
    return stereo, sys_alns


def prepare_spokenwoz(mimi: MimiModel, tokenizer, device: str, target_hours: float):
    """Download & pre-tokenize ~50h of SpokenWOZ English spoken task conversations."""
    if target_hours <= 0:
        return []

    sw_dir = RAW_DIR / "spokenwoz"
    sw_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [3/3] Downloading SpokenWOZ (target={target_hours:.1f}h EN) ===", flush=True)
    t0 = time.time()

    data_json_path = Path(
        hf_hub_download(
            repo_id="ssz1111/SpokenWOZ-Train-Text",
            filename="data.json",
            repo_type="dataset",
            local_dir=str(sw_dir),
        )
    )
    tar_path = Path(
        hf_hub_download(
            repo_id="ssz1111/SpokenWOZ-Train-Audio",
            filename="audio_5700_train_dev.tar.gz",
            repo_type="dataset",
            local_dir=str(sw_dir),
        )
    )
    print(f"Downloaded SpokenWOZ text+audio in {time.time()-t0:.1f}s", flush=True)

    audio_extract_dir = sw_dir / "audio"
    if not audio_extract_dir.exists():
        audio_extract_dir.mkdir(parents=True, exist_ok=True)
        print("  Extracting audio_5700_train_dev.tar.gz ...", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            tf.extractall(audio_extract_dir)

    # Index all extracted wav files by stem (e.g. MUL0003)
    wav_map = {p.stem: p for p in audio_extract_dir.rglob("*.wav")}
    print(f"  Found {len(wav_map)} SpokenWOZ WAV files.", flush=True)

    data = json.loads(data_json_path.read_text(encoding="utf-8"))
    matched_ids = [k for k in sorted(data.keys()) if k in wav_map]
    random.Random(42).shuffle(matched_ids)
    print(f"  Matched {len(matched_ids)} SpokenWOZ dialogues with text+word timestamps.", flush=True)

    text_pad_id = tokenizer.pad_token_id
    default_persona = "You are a helpful English customer service voice assistant helping users book hotels, restaurants, trains, and taxis."
    persona_ids_default = torch.tensor(
        tokenizer.encode(f"[LANG:EN] [Persona]: {default_persona}\n", add_special_tokens=True),
        dtype=torch.int32,
    )

    items = []
    acc_sec = 0.0
    target_sec = target_hours * 3600.0
    t_enc = time.time()

    pending_stereos = []
    pending_meta = []

    def flush_batch():
        nonlocal acc_sec
        if not pending_stereos:
            return
        encoded = mimi_encode_batch(mimi, pending_stereos, device)
        for (seg_id, seg_alns), (ai_c, usr_c) in zip(pending_meta, encoded):
            T = ai_c.shape[1]
            text_stream = align_words_to_frames(seg_alns, T, tokenizer, text_pad_id)
            items.append(
                {
                    "id": seg_id,
                    "lang": "en",
                    "source": "spokenwoz",
                    "topic": "task_service_en",
                    "persona": default_persona,
                    "wav_path": "",
                    "T": int(T),
                    "persona_ids": persona_ids_default.clone(),
                    "text_stream": text_stream,
                    "ai_codes": ai_c,
                    "user_codes": usr_c,
                }
            )
            acc_sec += T / FRAME_RATE
        pending_stereos.clear()
        pending_meta.clear()

    for dlg_idx, dlg_id in enumerate(matched_ids, 1):
        if acc_sec >= target_sec:
            break
        wp = wav_map[dlg_id]
        log_turns = data[dlg_id].get("log", [])
        if len(log_turns) < 4:
            continue
        try:
            raw_audio, sr = sf.read(wp, dtype="float32")
        except Exception:
            continue

        if raw_audio.ndim == 2 and raw_audio.shape[1] >= 2:
            # Native stereo: check channel assignment via word ChannelId
            st = resample_stereo_24k(raw_audio[:, :2], sr)
            sys_alns = []
            sys_chs = []
            for turn in log_turns:
                if turn.get("tag") == "system":
                    for w in turn.get("words") or []:
                        if "Word" in w and "BeginTime" in w and "EndTime" in w:
                            sys_alns.append((str(w["Word"]), w["BeginTime"] / 1000.0, w["EndTime"] / 1000.0))
                            if "ChannelId" in w:
                                sys_chs.append(int(w["ChannelId"]))
            if sys_chs and (sum(sys_chs) / len(sys_chs)) > 0.5:
                st = st[:, ::-1].copy()  # Put system on Left (Ch 0)
        else:
            mono = raw_audio if raw_audio.ndim == 1 else raw_audio[:, 0]
            mono_24k = resample_stereo_24k(mono, sr)
            st, sys_alns = split_mono_by_words(mono_24k, log_turns)

        if not sys_alns or len(st) < int(MIN_SEG_SEC * MIMI_SR):
            continue

        # Slice long calls cleanly into <= 60s chunks
        chunk_samples = int(MAX_SEG_SEC * MIMI_SR)
        n_total = len(st)
        for c_i, s_samp in enumerate(range(0, n_total, chunk_samples)):
            if acc_sec + len(pending_stereos) * 45.0 >= target_sec:
                break
            e_samp = min(n_total, s_samp + chunk_samples)
            if (e_samp - s_samp) < int(8.0 * MIMI_SR):
                continue
            s_sec = s_samp / MIMI_SR
            e_sec = e_samp / MIMI_SR
            seg_alns = [
                (w, ws - s_sec, we - s_sec)
                for (w, ws, we) in sys_alns
                if ws >= s_sec and we <= e_sec + 0.1
            ]
            if len(seg_alns) < 4:
                continue
            seg_st = st[s_samp:e_samp]
            # Normalize per channel gently
            for ch in (0, 1):
                pk = float(np.max(np.abs(seg_st[:, ch])))
                if pk > 1e-4:
                    seg_st[:, ch] = np.clip(seg_st[:, ch] * min(0.85 / pk, 6.0), -1.0, 1.0)
            pending_stereos.append(seg_st)
            pending_meta.append((f"spokenwoz_{dlg_id}_c{c_i:02d}", seg_alns))
            if len(pending_stereos) >= MIMI_BATCH_STEREO:
                flush_batch()

        if dlg_idx % 100 == 0:
            print(
                f"  [EN-SpokenWOZ] dlgs={dlg_idx} | segs={len(items)} | "
                f"{acc_sec/3600:.2f}h / {target_hours:.1f}h | {time.time()-t_enc:.1f}s",
                flush=True,
            )

    flush_batch()
    print(f"  [EN-SpokenWOZ] Done: {len(items)} segments ({acc_sec/3600:.2f}h) in {time.time()-t_enc:.1f}s", flush=True)
    return items


def main():
    if TH_REPO_ID == "YOUR_ACCOUNT/YOUR_THAI_DATASET":
        raise SystemExit("กรุณากำหนด TH_REPO_ID เป็นชุดข้อมูลที่คุณมีสิทธิ์เข้าถึงก่อนรัน")
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Pre-tokenizing Bilingual ~120h dataset on {device} ...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    mimi = MimiModel.from_pretrained("kyutai/mimi", use_kernels=False).to(device).eval()

    # 1. Thai (53.8h)
    th_train_path = WORK_DIR / "cache_train_th.pt"
    th_val_path = WORK_DIR / "cache_val_th.pt"
    if th_train_path.exists() and th_val_path.exists():
        print("Loaded cached Thai .pt files.", flush=True)
        th_train = torch.load(th_train_path, weights_only=False)
        th_val = torch.load(th_val_path, weights_only=False)
    else:
        th_train, th_val = prepare_thai(mimi, tokenizer, device)
        torch.save(th_train, th_train_path)
        torch.save(th_val, th_val_path)

    # 2. English (~70h = DailyTalk 22h + SpokenWOZ 50h)
    en_train_path = WORK_DIR / "cache_train_en.pt"
    en_val_path = WORK_DIR / "cache_val_en.pt"
    if en_train_path.exists() and en_val_path.exists():
        print("Loaded cached English .pt files.", flush=True)
        en_train = torch.load(en_train_path, weights_only=False)
        en_val = torch.load(en_val_path, weights_only=False)
    else:
        dt_train, dt_val = prepare_dailytalk(mimi, tokenizer, device)
        sw_train = prepare_spokenwoz(mimi, tokenizer, device, target_hours=TARGET_EN_SPOKENWOZ_HOURS)
        en_train = dt_train + sw_train
        en_val = dt_val
        torch.save(en_train, en_train_path)
        torch.save(en_val, en_val_path)

    def hrs(items):
        return round(sum(x["T"] for x in items) / FRAME_RATE / 3600.0, 2)

    stats = {
        "train_th_count": len(th_train),
        "train_th_hours": hrs(th_train),
        "val_th_count": len(th_val),
        "val_th_hours": hrs(th_val),
        "train_en_count": len(en_train),
        "train_en_hours": hrs(en_train),
        "val_en_count": len(en_val),
        "val_en_hours": hrs(en_val),
        "total_hours": round(hrs(th_train) + hrs(th_val) + hrs(en_train) + hrs(en_val), 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (WORK_DIR / "prep_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\n=== PRE-TOKENIZATION COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
