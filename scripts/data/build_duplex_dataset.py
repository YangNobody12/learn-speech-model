"""
Build a Thai Full-Duplex Stereo Dataset using Edge-TTS, formatted for
Moshi / NVIDIA PersonaPlex (`kyutai-labs/moshi-finetune`).

Audio specification:
  - 24,000 Hz, 16-bit PCM, Stereo WAV (2 channels)
  - Channel 0 (Left):  SPEAKER_MAIN (AI / PersonaPlex target voice)
  - Channel 1 (Right): SPEAKER_USER (User interlocutor)

Outputs:
  - data_stereo/<id>.wav      (24 kHz PCM16 stereo)
  - data_stereo/<id>.json     (Moshi/PersonaPlex alignments + persona metadata)
  - train.jsonl               (Manifest file for moshi-finetune)
  - voice_prompts/main_thai_female.wav (Voice prompt sample for PersonaPlex)
"""

import asyncio
import io
import json
import os
import re
import tempfile
from pathlib import Path

import edge_tts
import librosa
import numpy as np
import soundfile as sf

SR = 24000  # Moshi / Mimi / PersonaPlex native sample rate
ROOT = Path(__file__).resolve().parents[2] / "thai_duplex_dataset"
DATA_DIR = ROOT / "data_stereo"
VOICE_PROMPT_DIR = ROOT / "voice_prompts"


def split_thai_chunks(text: str):
    """Split Thai text into space-delimited chunks (or sub-chunks) for fine-grained alignments."""
    parts = [p for p in re.split(r"\s+", text.strip()) if p]
    return parts if parts else [text.strip()]


async def _synth_once(text: str, voice: str, rate: str = "+0%"):
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, max_retries=1)
    audio_chunks = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio_chunks.extend(chunk["data"])
    if not audio_chunks:
        raise RuntimeError("Empty audio returned from Edge-TTS")

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as tmp:
        tmp.write(audio_chunks)
        tmp.flush()
        y, _ = librosa.load(tmp.name, sr=SR, mono=True)
    return y.astype(np.float32)


async def synthesize_turn(text: str, voice: str, rate: str = "+0%", retries: int = 3):
    """Synthesize a single utterance with Edge-TTS and return (audio_24k_mono, duration_sec)."""
    last_err = None
    y = None
    for attempt in range(retries):
        try:
            y = await _synth_once(text, voice=voice, rate=rate)
            break
        except Exception as e:
            last_err = e
            await asyncio.sleep(0.5 * (attempt + 1))

    # Fallback: Microsoft Edge-TTS Thai voices occasionally drop WS 1006 on specific phrase endings;
    # splitting by whitespace or adding a trailing particle cleanly resolves it.
    if y is None:
        parts = split_thai_chunks(text)
        if len(parts) > 1:
            segs = []
            ok = True
            for p in parts:
                try:
                    segs.append(await _synth_once(p, voice=voice, rate=rate))
                except Exception:
                    try:
                        segs.append(await _synth_once(p + " ค่ะ", voice=voice, rate=rate))
                    except Exception:
                        ok = False
                        break
            if ok and segs:
                y = np.concatenate(segs)
        if y is None:
            try:
                y = await _synth_once(text + " ค่ะ" if "Premwadee" in voice else text + " ครับ", voice=voice, rate=rate)
            except Exception as e2:
                raise RuntimeError(f"Failed to synthesize '{text[:25]}...': {last_err} / {e2}")

    # Trim leading/trailing silence tightly so turn-taking & overlaps feel crisp
    y_trim, _ = librosa.effects.trim(y, top_db=35)
    if len(y_trim) > int(0.05 * SR):
        y = y_trim

    # Gentle fade-in/out (5 ms) to avoid clicks
    fade = min(int(0.005 * SR), len(y) // 4)
    if fade > 0:
        y[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        y[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

    return y.astype(np.float32), len(y) / SR


async def build_dialogue(dlg: dict):
    """Synthesize all turns of a dialogue and mix them into a 24kHz stereo WAV + Moshi JSON."""
    dlg_id = dlg["id"]
    voice_main = dlg.get("voice_main", "en-US-AvaMultilingualNeural")
    voice_user = dlg.get("voice_user", "th-TH-NiwatNeural")
    rate_main = dlg.get("rate_main", "+0%")
    rate_user = dlg.get("rate_user", "+0%")

    # 1. Synthesize all turns sequentially (gentle on Edge-TTS rate limits)
    rendered = []
    for turn in dlg["turns"]:
        spk = turn["speaker"]
        voice = voice_main if spk == "SPEAKER_MAIN" else voice_user
        rate = rate_main if spk == "SPEAKER_MAIN" else rate_user
        audio, dur = await synthesize_turn(turn["text"], voice=voice, rate=rate)
        rendered.append((turn, audio, dur))

    # 2. Compute full-duplex timeline (supports pauses, backchannels, and barge-in overlaps)
    placements = []  # (start_sec, end_sec, speaker, turn_type, text, audio)
    cursor = 0.25  # 250ms leading silence
    prev_start, prev_end = 0.0, 0.25

    for turn, audio, dur in rendered:
        t_type = turn.get("type", "normal")
        if t_type == "backchannel":
            ratio = float(turn.get("at_ratio", 0.5))
            start = prev_start + ratio * (prev_end - prev_start)
            end = start + dur
            placements.append((start, end, turn["speaker"], t_type, turn["text"], audio))
            # Backchannels don't reset the main speaker's timeline, just ensure cursor >= end if needed
            cursor = max(cursor, end + 0.05)
        else:
            gap = float(turn.get("gap", 0.2))
            start = max(0.05, cursor + gap)
            end = start + dur
            placements.append((start, end, turn["speaker"], t_type, turn["text"], audio))
            prev_start, prev_end = start, end
            cursor = end

    total_duration = max(p[1] for p in placements) + 0.35
    total_samples = int(np.ceil(total_duration * SR))

    # Channel 0 (Left) = SPEAKER_MAIN (AI/Moshi), Channel 1 (Right) = SPEAKER_USER
    stereo = np.zeros((total_samples, 2), dtype=np.float32)

    alignments = []
    turns_meta = []

    for start, end, spk, t_type, text, audio in placements:
        ch = 0 if spk == "SPEAKER_MAIN" else 1
        s_idx = int(round(start * SR))
        e_idx = min(s_idx + len(audio), total_samples)
        stereo[s_idx:e_idx, ch] += audio[: e_idx - s_idx]

        # Build proportional phrase/word alignments for Moshi Inner Monologue
        chunks = split_thai_chunks(text)
        total_chars = sum(len(c) for c in chunks) or 1
        cur_t = start
        dur = end - start
        for c in chunks:
            c_dur = dur * (len(c) / total_chars)
            alignments.append([c, [round(cur_t, 3), round(cur_t + c_dur, 3)], spk])
            cur_t += c_dur

        turns_meta.append({
            "speaker": spk,
            "type": t_type,
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
        })

    # Normalize gently to prevent any clipping (peak -1 dBFS)
    peak = np.max(np.abs(stereo))
    if peak > 0.89:
        stereo = stereo / peak * 0.89

    # Sort alignments chronologically
    alignments.sort(key=lambda x: x[1][0])

    # Save Stereo WAV (24 kHz, PCM16)
    wav_path = DATA_DIR / f"{dlg_id}.wav"
    sf.write(wav_path, stereo, SR, subtype="PCM_16")

    # Save sidecar JSON (compatible with moshi-finetune + PersonaPlex persona field)
    json_path = DATA_DIR / f"{dlg_id}.json"
    meta = {
        "id": dlg_id,
        "persona": dlg["persona"],
        "voice_main": voice_main,
        "voice_user": voice_user,
        "sample_rate": SR,
        "channels": {"left_ch0": "SPEAKER_MAIN", "right_ch1": "SPEAKER_USER"},
        "duration": round(total_samples / SR, 6),
        "alignments": alignments,
        "turns": turns_meta,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {
        "path": f"data_stereo/{dlg_id}.wav",
        "duration": round(total_samples / SR, 6),
    }


async def build_voice_prompt():
    """Create a ~5 second voice prompt clip for PersonaPlex voice conditioning."""
    text = "สวัสดีค่ะ ดิฉันเป็นผู้ช่วยเสียงภาษาไทย ยินดีที่ได้พูดคุยและช่วยเหลือคุณในทุกเรื่องค่ะ"
    audio, dur = await synthesize_turn(text, voice="en-US-AvaMultilingualNeural", rate="+2%")
    VOICE_PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    out = VOICE_PROMPT_DIR / "main_thai_female.wav"
    sf.write(out, audio, SR, subtype="PCM_16")
    print(f"🎤 Voice prompt saved: {out.name} ({dur:.2f}s)")


async def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "dialogues.json", "r", encoding="utf-8") as f:
        dialogues = json.load(f)

    manifest = []
    for i, dlg in enumerate(dialogues, 1):
        print(f"[{i:02d}/{len(dialogues):02d}] Generating {dlg['id']}...", flush=True)
        entry = await build_dialogue(dlg)
        manifest.append(entry)
        print(f"         -> {entry['path']} ({entry['duration']:.2f}s)", flush=True)

    manifest_path = ROOT / "train.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for row in manifest:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    await build_voice_prompt()

    total_sec = sum(m["duration"] for m in manifest)
    print(f"\n✅ Done! Generated {len(manifest)} stereo full-duplex dialogues (total {total_sec:.1f}s).")
    print(f"📄 Manifest: {manifest_path}")


if __name__ == "__main__":
    asyncio.run(main())
