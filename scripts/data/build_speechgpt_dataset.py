"""
Build a Thai SpeechGPT / SpeechInstruct Dataset using real SNAC 24kHz discrete audio tokens.

Source audio:
  Slices clean single-speaker turns from `../thai_duplex_dataset/data_stereo/`.

Discrete Audio Tokenizer:
  SNAC 24kHz (`hubertsiuzdak/snac_24khz`) — 3 hierarchical codebooks (4096 each),
  interleaved at 7 tokens per 12Hz frame (84 tokens/sec):
    [ <s0_c0[i]>, <s1_c1[2i]>, <s2_c2[4i]>, <s2_c2[4i+1]>,
      <s1_c1[2i+1]>, <s2_c2[4i+2]>, <s2_c2[4i+3]> ]

Generates all 4 SpeechGPT tasks in official SpeechInstruct JSON schema:
  1. asr      : Speech -> Text
  2. tts      : Text   -> Speech
  3. s2t      : Speech Question -> Text Answer
  4. s2s_com  : Speech Question -> Chain-of-Modality ([tq] -> [ta] -> [ua] Speech Answer)
"""

import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from snac import SNAC

SR = 24000
ROOT = Path(__file__).resolve().parents[2] / "thai_speechgpt_dataset"
SRC_STEREO_DIR = ROOT.parent / "thai_duplex_dataset" / "data_stereo"
WAV_DIR = ROOT / "wavs"

SYSTEM_PREFIX = (
    "You are an AI assistant whose name is SpeechGPT-Thai.\n"
    "- SpeechGPT-Thai is an intrinsic cross-modal conversational language model that can "
    "understand and communicate fluently in Thai through both speech and text.\n"
    "- It perceives discrete speech units inside <sosp>...<eosp> and uses Chain-of-Modality "
    "([tq], [ta], [ua]) to reason in text before speaking aloud.\n"
)


def encode_wav_to_snac_tokens(model: SNAC, wav: np.ndarray, device: str) -> str:
    """Encode a 24kHz mono float32 waveform into interleaved SNAC discrete token string."""
    x = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        codes = model.encode(x)  # [c0 (1, N), c1 (1, 2N), c2 (1, 4N)]
    c0 = codes[0][0].cpu().tolist()
    c1 = codes[1][0].cpu().tolist()
    c2 = codes[2][0].cpu().tolist()

    tokens = []
    for i in range(len(c0)):
        tokens.append(f"<s0_{c0[i]}>")
        tokens.append(f"<s1_{c1[2 * i]}>")
        tokens.append(f"<s2_{c2[4 * i]}>")
        tokens.append(f"<s2_{c2[4 * i + 1]}>")
        tokens.append(f"<s1_{c1[2 * i + 1]}>")
        tokens.append(f"<s2_{c2[4 * i + 2]}>")
        tokens.append(f"<s2_{c2[4 * i + 3]}>")
    return "".join(tokens)


def main():
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading SNAC 24kHz on {device}...", flush=True)
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    json_files = sorted(SRC_STEREO_DIR.glob("dialogue_*.json"))
    assert json_files, f"No source dialogues found in {SRC_STEREO_DIR}"

    utterances = []  # dicts with wav_rel, text, speaker, dlg_id, turn_idx, tokens, duration
    qa_pairs = []    # (user_utt, ai_utt, persona)

    for jf in json_files:
        meta = json.loads(jf.read_text(encoding="utf-8"))
        wav_path = jf.with_suffix(".wav")
        stereo, sr = sf.read(wav_path, dtype="float32")
        assert sr == SR and stereo.ndim == 2

        dlg_id = meta["id"]
        persona = meta.get("persona", "")
        dlg_utts = []

        for ti, turn in enumerate(meta["turns"]):
            if turn.get("type") == "backchannel":
                continue  # skip tiny overlapped backchannels for turn-based SpeechGPT
            ch = 0 if turn["speaker"] == "SPEAKER_MAIN" else 1
            s_idx = max(0, int(round(turn["start"] * SR)))
            e_idx = min(len(stereo), int(round(turn["end"] * SR)))
            clip = stereo[s_idx:e_idx, ch].copy()
            if len(clip) < int(0.15 * SR):
                continue

            # Save individual mono 24kHz clip
            spk_tag = "ai" if ch == 0 else "user"
            clip_name = f"{dlg_id}_t{ti:02d}_{spk_tag}.wav"
            clip_path = WAV_DIR / clip_name
            sf.write(clip_path, clip, SR, subtype="PCM_16")

            tok_str = encode_wav_to_snac_tokens(snac_model, clip, device)
            utt = {
                "dlg_id": dlg_id,
                "turn_idx": ti,
                "speaker": turn["speaker"],
                "text": turn["text"],
                "wav_rel": f"wavs/{clip_name}",
                "duration": round(len(clip) / SR, 3),
                "num_tokens": tok_str.count("<s"),
                "tokens": tok_str,
            }
            utterances.append(utt)
            dlg_utts.append(utt)

        # Pair consecutive USER -> AI turns for S2T and Chain-of-Modality S2S tasks
        for a, b in zip(dlg_utts, dlg_utts[1:]):
            if a["speaker"] == "SPEAKER_USER" and b["speaker"] == "SPEAKER_MAIN":
                qa_pairs.append((a, b, persona))

    print(f"Extracted {len(utterances)} Thai utterances and {len(qa_pairs)} User->AI Q&A pairs.", flush=True)

    # Build all 4 SpeechGPT / SpeechInstruct tasks
    records = []

    # 1) ASR: Speech -> Text (use all utterances)
    for i, u in enumerate(utterances, 1):
        records.append({
            "id": f"asr_{i:03d}",
            "task": "asr",
            "prefix": SYSTEM_PREFIX,
            "plain_text": (
                f"[Human]: กรุณาถอดเสียงภาษาไทยต่อไปนี้เป็นข้อความ: "
                f"<sosp>{u['tokens']}<eosp><eoh> "
                f"[SpeechGPT]: {u['text']}"
            ),
            "audio_in": u["wav_rel"],
            "text_target": u["text"],
        })

    # 2) TTS: Text -> Speech (use AI voice utterances for consistent speaker identity)
    ai_utts = [u for u in utterances if u["speaker"] == "SPEAKER_MAIN"]
    for i, u in enumerate(ai_utts, 1):
        records.append({
            "id": f"tts_{i:03d}",
            "task": "tts",
            "prefix": SYSTEM_PREFIX,
            "plain_text": (
                f"[Human]: กรุณาอ่านออกเสียงข้อความภาษาไทยนี้: {u['text']}<eoh> "
                f"[SpeechGPT]: <sosp>{u['tokens']}<eosp>"
            ),
            "text_in": u["text"],
            "audio_out": u["wav_rel"],
        })

    # 3) S2T: Speech Question -> Text Answer
    for i, (u_q, u_a, persona) in enumerate(qa_pairs, 1):
        records.append({
            "id": f"s2t_{i:03d}",
            "task": "s2t",
            "prefix": SYSTEM_PREFIX,
            "plain_text": (
                f"[Human]: ฟังคำถามภาษาไทยต่อไปนี้แล้วตอบเป็นข้อความ: "
                f"<sosp>{u_q['tokens']}<eosp><eoh> "
                f"[SpeechGPT]: {u_a['text']}"
            ),
            "audio_in": u_q["wav_rel"],
            "text_query": u_q["text"],
            "text_target": u_a["text"],
        })

    # 4) S2S Chain-of-Modality (CoM): Speech Question -> [tq] -> [ta] -> [ua] Speech Answer
    for i, (u_q, u_a, persona) in enumerate(qa_pairs, 1):
        records.append({
            "id": f"s2s_com_{i:03d}",
            "task": "s2s_com",
            "prefix": SYSTEM_PREFIX,
            "plain_text": (
                f"[Human]: This is a speech instruction: <sosp>{u_q['tokens']}<eosp>. "
                f"And your response should be speech. You can do it step by step: "
                f"transcribe to [tq], think and answer in [ta], then speak in [ua].<eoh> "
                f"[SpeechGPT]: [tq] {u_q['text']}; [ta] {u_a['text']}; [ua] <sosp>{u_a['tokens']}<eosp>"
            ),
            "audio_in": u_q["wav_rel"],
            "audio_out": u_a["wav_rel"],
            "text_query": u_q["text"],
            "text_answer": u_a["text"],
        })

    random.Random(42).shuffle(records)

    # Save JSON and JSONL
    (ROOT / "speechgpt_train.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(ROOT / "speechgpt_train.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save a compact human-readable preview (1 truncated sample per task)
    preview = []
    seen = set()
    for r in records:
        if r["task"] not in seen:
            seen.add(r["task"])
            pt = r["plain_text"]
            # Truncate long token runs for readability in preview only
            import re
            short_pt = re.sub(
                r"(<s\d+_\d+>){6,}",
                lambda m: "".join(re.findall(r"<s\d+_\d+>", m.group(0))[:5]) + "...(more SNAC tokens)...",
                pt,
            )
            preview.append({"id": r["id"], "task": r["task"], "prefix": r["prefix"], "plain_text_preview": short_pt})
    (ROOT / "sample_preview.json").write_text(
        json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    counts = {t: sum(1 for r in records if r["task"] == t) for t in ["asr", "tts", "s2t", "s2s_com"]}
    print(f"✅ Saved {len(records)} SpeechGPT records: {counts}")


if __name__ == "__main__":
    main()
