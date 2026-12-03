"""
Qwen2.5-1.5B-Instruct + kyutai/mimi — Qwen-Moshi v2 (True 1-Step Acoustic Delay + 6L Depformer + Split LR).

Upgrades over v1:
  1. True Moshi 1-Step Acoustic Delay Pattern:
       - Semantic Codebook 0 has delay = 0  (target at step t: ai[0, t])
       - Acoustic Codebooks 1..7 have delay = +1 frame (target at step t: ai[1..7, t-1])
       - Gives Depformer 1-frame semantic lookahead (cb0[t-1] + cb0[t]) before predicting fine acoustics (cb1..7[t-1])!
  2. Deeper, Wider Depformer: 6 causal layers, d=768, 12 heads, dropout=0.1.
  3. Split Learning Rates + Regularization:
       - Qwen2.5 LoRA (r=64, dropout=0.1): conservative LR = 8e-5, wd = 0.05 (prevents early Epoch-4 overfitting)
       - Audio Embeddings + 6L Depformer:  higher LR = 4e-4, wd = 0.02 (rapid acoustic convergence)
  4. Clarity-Focused Loss: `text_loss + 1.5 * cb0_loss + 2.0 * acoustic_loss` with label_smoothing=0.05 on audio codebooks.
  5. Cleaner Inference: saves both `temp_audio=0.15` (top_k=12) and `temp_audio=0.0` (greedy) on UNSEEN validation dialogues.
"""

import json
import math
import os
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, MimiModel

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/qwen_moshi_v2"))
DATASET_ZIP = Path(os.environ.get("DATASET_ZIP", "/workspace/data_stereo.zip"))
STEREO_DIR = WORK_DIR / "data_stereo"
OUTPUT_DIR = WORK_DIR / "outputs"
CACHE_FILE = WORK_DIR / "mimi_cache_500.pt"

BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "14"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "4"))
LR_QWEN = float(os.environ.get("LR_QWEN", "8e-5"))
LR_AUDIO = float(os.environ.get("LR_AUDIO", "4e-4"))
VAL_COUNT = int(os.environ.get("VAL_COUNT", "25"))
LORA_RANK = int(os.environ.get("LORA_RANK", "64"))
DEP_DIM = int(os.environ.get("DEP_DIM", "768"))
DEP_LAYERS = int(os.environ.get("DEP_LAYERS", "6"))
DEP_HEADS = int(os.environ.get("DEP_HEADS", "12"))

N_Q = 8
CODEBOOK_SIZE = 2048
AUDIO_BOS = CODEBOOK_SIZE  # 2048 (also used as ignore_index for delayed padding slots)
MIMI_SR = 24000
FRAME_RATE = 12.5


def apply_acoustic_delay(codes: torch.Tensor) -> torch.Tensor:
    """
    Apply Moshi 1-step acoustic delay to (B, 8, T) -> (B, 8, T + 1):
      - k = 0 (semantic):    [c0[0],  ..., c0[T-1], BOS]
      - k = 1..7 (acoustic): [BOS,    c_k[0], ..., c_k[T-1]]
    """
    B, K, T = codes.shape
    delayed = torch.full((B, K, T + 1), AUDIO_BOS, dtype=codes.dtype, device=codes.device)
    delayed[:, 0, :T] = codes[:, 0, :]
    delayed[:, 1:, 1:] = codes[:, 1:, :]
    return delayed


def remove_acoustic_delay(delayed: torch.Tensor) -> torch.Tensor:
    """Invert 1-step acoustic delay: (B, 8, T + 1) -> (B, 8, T)."""
    B, K, Tp1 = delayed.shape
    T = Tp1 - 1
    out = torch.zeros((B, K, T), dtype=delayed.dtype, device=delayed.device)
    out[:, 0, :] = delayed[:, 0, :T]
    out[:, 1:, :] = delayed[:, 1:, 1 : T + 1]
    return out.clamp(0, CODEBOOK_SIZE - 1)


class QwenMoshiV2(nn.Module):
    """Full-Duplex Qwen2.5-1.5B + Persona Prefix + 6L Depformer with 1-Step Acoustic Delay."""

    def __init__(
        self,
        base_model_id: str,
        text_pad_id: int,
        d_dep: int = DEP_DIM,
        dep_layers: int = DEP_LAYERS,
        dep_heads: int = DEP_HEADS,
        lora_rank: int = LORA_RANK,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        self.text_pad_id = text_pad_id
        self.n_q = N_Q
        self.codebook_size = CODEBOOK_SIZE
        self.audio_bos = AUDIO_BOS

        # 1. Temporal Backbone: Qwen2.5-1.5B-Instruct + LoRA (use_kernels=False avoids HF Hub 429)
        base_qwen = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, use_kernels=False)
        base_qwen.config.use_cache = False
        base_qwen.gradient_checkpointing_enable()
        base_qwen.enable_input_require_grads()

        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            lora_dropout=0.10,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.qwen = get_peft_model(base_qwen, lora_cfg)
        self.d_model = base_qwen.config.hidden_size
        self.vocab_size = base_qwen.config.vocab_size

        # 2. Multi-stream audio input embeddings (AI delayed + User live, 8 codebooks each)
        self.ai_in_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, self.d_model) for _ in range(N_Q)])
        self.user_in_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, self.d_model) for _ in range(N_Q)])
        for emb in list(self.ai_in_embs) + list(self.user_in_embs):
            nn.init.normal_(emb.weight, std=0.02)
        self.audio_in_scale = 1.0 / math.sqrt(2 * N_Q)

        # 3. Deeper, Wider Depformer (6 layers, d=768, 12 heads)
        self.d_dep = d_dep
        self.h_to_dep = nn.Linear(self.d_model, d_dep)
        self.text_to_dep = nn.Linear(self.d_model, d_dep)
        self.dep_ai_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, d_dep) for _ in range(N_Q - 1)])
        for emb in self.dep_ai_embs:
            nn.init.normal_(emb.weight, std=0.02)
        self.dep_pos_emb = nn.Parameter(torch.randn(1, N_Q, d_dep) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_dep,
            nhead=dep_heads,
            dim_feedforward=d_dep * 4,
            dropout=0.10,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.depformer = nn.TransformerEncoder(enc_layer, num_layers=dep_layers)
        self.dep_norm = nn.LayerNorm(d_dep)
        self.dep_heads = nn.ModuleList([nn.Linear(d_dep, CODEBOOK_SIZE) for _ in range(N_Q)])

        mask = torch.triu(torch.ones(N_Q, N_Q, dtype=torch.bool), diagonal=1)
        self.register_buffer("dep_causal_mask", mask, persistent=False)

    def _text_embed(self, text_ids: torch.Tensor) -> torch.Tensor:
        return self.qwen.get_input_embeddings()(text_ids)

    def _build_temporal_inputs(self, prev_text: torch.Tensor, prev_ai: torch.Tensor, curr_user: torch.Tensor) -> torch.Tensor:
        x = self._text_embed(prev_text)
        audio_sum = torch.zeros_like(x)
        for k in range(self.n_q):
            audio_sum = audio_sum + self.ai_in_embs[k](prev_ai[:, k, :])
            audio_sum = audio_sum + self.user_in_embs[k](curr_user[:, k, :])
        return (x + audio_sum * self.audio_in_scale).to(self.qwen.dtype)

    def forward(
        self,
        persona_ids: torch.Tensor,     # (B, P)
        persona_mask: torch.Tensor,    # (B, P)
        text_stream: torch.Tensor,     # (B, T+1) (last valid slot is TEXT_PAD / ignored via text_valid)
        ai_delayed: torch.Tensor,      # (B, 8, T+1) 1-step acoustic-delayed targets (AUDIO_BOS = ignore)
        user_ext: torch.Tensor,        # (B, 8, T+1) live User Mimi codes (AUDIO_BOS at tail)
        frame_valid: torch.Tensor,     # (B, T+1) bool mask (True on 0..L_i inclusive)
        text_valid: torch.Tensor,      # (B, T+1) bool mask (True on 0..L_i-1)
    ):
        B, P = persona_ids.shape
        Tp1 = text_stream.shape[1]
        device = text_stream.device

        # Shift delayed AI stream & text right by 1 step for causal temporal input
        pad_t = torch.full((B, 1), self.text_pad_id, dtype=torch.long, device=device)
        prev_text = torch.cat([pad_t, text_stream[:, :-1]], dim=1)

        bos_a = torch.full((B, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)
        prev_ai = torch.cat([bos_a, ai_delayed[:, :, :-1]], dim=2)

        persona_embeds = self._text_embed(persona_ids).to(self.qwen.dtype)
        audio_embeds = self._build_temporal_inputs(prev_text, prev_ai, user_ext)

        full_embeds = torch.cat([persona_embeds, audio_embeds], dim=1)
        full_mask = torch.cat([persona_mask, frame_valid.long()], dim=1)

        # 1. Temporal Backbone forward
        out = self.qwen(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            use_cache=False,
            output_hidden_states=True,
        )
        h = out.hidden_states[-1][:, P:, :]       # (B, T+1, d_model)
        text_logits = out.logits[:, P:, :]        # (B, T+1, vocab_size)

        # 2. Inner Monologue Text Loss (only on text_valid frames)
        flat_tv = text_valid.reshape(-1)
        t_logits_v = text_logits.reshape(B * Tp1, self.vocab_size)[flat_tv].float()
        t_targets_v = text_stream.reshape(B * Tp1)[flat_tv]
        text_weights = torch.ones(self.vocab_size, device=device, dtype=torch.float32)
        text_weights[self.text_pad_id] = 0.2
        text_loss = F.cross_entropy(t_logits_v, t_targets_v, weight=text_weights)

        # 3. Depformer forward on valid frames (0..L_i)
        flat_fv = frame_valid.reshape(-1)
        h_v = h.reshape(B * Tp1, self.d_model)[flat_fv]
        text_v = text_stream.reshape(B * Tp1)[flat_fv]
        ai_v = ai_delayed.permute(0, 2, 1).reshape(B * Tp1, self.n_q)[flat_fv]  # (N_v, 8)

        h_dep = self.h_to_dep(h_v)
        t_dep = self.text_to_dep(self._text_embed(text_v))

        dep_steps = [h_dep + t_dep]
        for k in range(self.n_q - 1):
            dep_steps.append(h_dep + self.dep_ai_embs[k](ai_v[:, k]))

        dep_in = torch.stack(dep_steps, dim=1) + self.dep_pos_emb               # (N_v, 8, d_dep)
        dep_out = self.dep_norm(self.depformer(dep_in, mask=self.dep_causal_mask))

        # 4. Per-codebook Delayed RVQ Loss (ignore_index=AUDIO_BOS skips boundary slots cleanly!)
        cb_losses = []
        for k in range(self.n_q):
            logits_k = self.dep_heads[k](dep_out[:, k, :]).float()
            cb_losses.append(
                F.cross_entropy(
                    logits_k,
                    ai_v[:, k],
                    ignore_index=self.audio_bos,
                    label_smoothing=0.05,
                )
            )

        cb0_loss = cb_losses[0]
        acoustic_loss = sum(cb_losses[1:]) / (self.n_q - 1)
        # Clarity-focused balance: 1.5x semantic cb0 + 2.0x acoustic cb1..7
        audio_loss = 1.5 * cb0_loss + 2.0 * acoustic_loss
        total_loss = text_loss + audio_loss

        return {
            "loss": total_loss,
            "text_loss": text_loss.detach(),
            "cb0_loss": cb0_loss.detach(),
            "acoustic_loss": acoustic_loss.detach(),
        }

    @torch.inference_mode()
    def stream_generate(
        self,
        persona_ids: torch.Tensor,    # (1, P_raw)
        user_codes: torch.Tensor,     # (1, 8, T)
        temp_text: float = 0.0,
        temp_audio: float = 0.15,
        top_k_audio: int = 12,
    ):
        """Real-time frame-by-frame (12.5 Hz) full-duplex generation with 1-step Acoustic Delay."""
        self.eval()
        self.qwen.config.use_cache = True
        device = user_codes.device
        T = user_codes.shape[2]

        # Append 1 BOS frame to user_codes so we run T+1 steps to flush final delayed acoustic codes
        bos_u = torch.full((1, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)
        user_ext = torch.cat([user_codes, bos_u], dim=2)  # (1, 8, T+1)

        # Prefill Persona prompt into KV-cache
        pre = self.qwen(inputs_embeds=self._text_embed(persona_ids).to(self.qwen.dtype), use_cache=True)
        past_kv = pre.past_key_values

        prev_text = torch.tensor([[self.text_pad_id]], dtype=torch.long, device=device)
        prev_ai = torch.full((1, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)

        gen_text = []
        gen_delayed = []
        t_start = time.time()

        for t in range(T + 1):
            curr_user = user_ext[:, :, t : t + 1]
            x = self._build_temporal_inputs(prev_text, prev_ai, curr_user)

            out = self.qwen(
                inputs_embeds=x,
                past_key_values=past_kv,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = out.past_key_values
            h_t = out.hidden_states[-1][:, 0, :]
            t_logits = out.logits[:, 0, :].float()

            if t < T:
                if temp_text <= 0:
                    tok_t = t_logits.argmax(dim=-1)
                else:
                    tok_t = torch.multinomial(F.softmax(t_logits / temp_text, dim=-1), num_samples=1).squeeze(-1)
                gen_text.append(int(tok_t.item()))
            else:
                tok_t = torch.tensor([self.text_pad_id], dtype=torch.long, device=device)

            h_dep = self.h_to_dep(h_t)
            t_dep = self.text_to_dep(self._text_embed(tok_t))
            seq = [h_dep + t_dep]
            frame_codes = []

            for k in range(self.n_q):
                dep_in = torch.stack(seq, dim=1) + self.dep_pos_emb[:, : k + 1, :]
                dep_out = self.dep_norm(self.depformer(dep_in, mask=self.dep_causal_mask[: k + 1, : k + 1]))
                logits_k = self.dep_heads[k](dep_out[:, -1, :]).float()

                # Respect 1-step acoustic delay boundary slots
                if t == 0 and k >= 1:
                    c_k = torch.tensor([self.audio_bos], dtype=torch.long, device=device)
                elif t == T and k == 0:
                    c_k = torch.tensor([self.audio_bos], dtype=torch.long, device=device)
                else:
                    if temp_audio <= 0:
                        c_k = logits_k.argmax(dim=-1)
                    else:
                        logits_k = logits_k / temp_audio
                        if top_k_audio > 0:
                            v, _ = torch.topk(logits_k, min(top_k_audio, logits_k.size(-1)))
                            logits_k[logits_k < v[:, [-1]]] = -float("inf")
                        c_k = torch.multinomial(F.softmax(logits_k, dim=-1), num_samples=1).squeeze(-1)

                frame_codes.append(int(c_k.item()))
                if k < self.n_q - 1:
                    seq.append(h_dep + self.dep_ai_embs[k](c_k))

            gen_delayed.append(frame_codes)
            prev_text = tok_t.view(1, 1)
            prev_ai = torch.tensor(frame_codes, dtype=torch.long, device=device).view(1, self.n_q, 1)

        elapsed = time.time() - t_start
        ms_per_frame = (elapsed / (T + 1)) * 1000.0
        delayed_tensor = torch.tensor(gen_delayed, dtype=torch.long, device=device).T.unsqueeze(0)  # (1, 8, T+1)
        audio_tensor = remove_acoustic_delay(delayed_tensor)  # (1, 8, T)
        return gen_text, audio_tensor, ms_per_frame


def encode_all_dialogues(stereo_dir: Path, mimi: MimiModel, tokenizer, device: str):
    if CACHE_FILE.exists():
        print(f"Loading cached Mimi codes from {CACHE_FILE}...", flush=True)
        return torch.load(CACHE_FILE, weights_only=False)

    json_files = sorted(stereo_dir.glob("dialogue_*.json"))
    assert json_files, f"No dialogue_*.json files found in {stereo_dir}"
    text_pad_id = tokenizer.pad_token_id
    items = []
    t0 = time.time()

    for idx, jf in enumerate(json_files, 1):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        wav_path = jf.with_suffix(".wav")
        stereo, sr = sf.read(wav_path, dtype="float32")
        assert sr == MIMI_SR and stereo.ndim == 2

        both = torch.tensor(stereo.T, dtype=torch.float32).unsqueeze(1).to(device)
        with torch.inference_mode():
            codes = mimi.encode(both, num_quantizers=N_Q).audio_codes.cpu()
        ai_codes = codes[0].to(torch.int16)
        user_codes = codes[1].to(torch.int16)
        T = ai_codes.shape[1]

        persona_text = meta.get("persona", "คุณคือผู้ช่วยเสียงภาษาไทยที่สุภาพและเป็นกันเอง")
        persona_ids = torch.tensor(tokenizer.encode(f"[Persona]: {persona_text}\n", add_special_tokens=True), dtype=torch.int32)

        text_stream = torch.full((T,), text_pad_id, dtype=torch.int32)
        first_chunk = True
        for chunk_text, (s_sec, e_sec), spk in meta.get("alignments", []):
            if spk != "SPEAKER_MAIN":
                continue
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

        items.append({
            "id": meta["id"],
            "topic": meta.get("topic", ""),
            "persona": persona_text,
            "wav_path": str(wav_path),
            "T": T,
            "persona_ids": persona_ids,
            "text_stream": text_stream,
            "ai_codes": ai_codes,
            "user_codes": user_codes,
        })
        if idx % 100 == 0 or idx == len(json_files):
            print(f"  Encoded [{idx:03d}/{len(json_files):03d}] in {time.time() - t0:.1f}s", flush=True)

    torch.save(items, CACHE_FILE)
    return items


def make_delayed_batch(batch_items, pad_id: int, device: str):
    """Build batch with 1-step Acoustic Delay (length = max_T + 1) and exact valid masks."""
    B = len(batch_items)
    max_P = max(len(b["persona_ids"]) for b in batch_items)
    max_Tp1 = max(b["T"] for b in batch_items) + 1

    persona_ids = torch.full((B, max_P), pad_id, dtype=torch.long, device=device)
    persona_mask = torch.zeros((B, max_P), dtype=torch.long, device=device)
    text_b = torch.full((B, max_Tp1), pad_id, dtype=torch.long, device=device)
    ai_delayed = torch.full((B, N_Q, max_Tp1), AUDIO_BOS, dtype=torch.long, device=device)
    user_ext = torch.full((B, N_Q, max_Tp1), AUDIO_BOS, dtype=torch.long, device=device)
    frame_valid = torch.zeros((B, max_Tp1), dtype=torch.bool, device=device)
    text_valid = torch.zeros((B, max_Tp1), dtype=torch.bool, device=device)

    for i, b in enumerate(batch_items):
        p_len = len(b["persona_ids"])
        persona_ids[i, max_P - p_len :] = b["persona_ids"].long()
        persona_mask[i, max_P - p_len :] = 1

        L = b["T"]
        text_b[i, :L] = b["text_stream"].long()
        user_ext[i, :, :L] = b["user_codes"].long()
        # 1-step acoustic delay per sample: cb0 at [0..L-1], cb1..7 at [1..L]
        ai_delayed[i, 0, :L] = b["ai_codes"][0].long()
        ai_delayed[i, 1:, 1 : L + 1] = b["ai_codes"][1:].long()

        frame_valid[i, : L + 1] = True
        text_valid[i, :L] = True

    return persona_ids, persona_mask, text_b, ai_delayed, user_ext, frame_valid, text_valid


@torch.inference_mode()
def evaluate(model, val_items, pad_id: int, device: str, dtype):
    model.eval()
    tot = txt = cb0 = ac = 0.0
    n = 0
    for i in range(0, len(val_items), BATCH_SIZE):
        batch = val_items[i : i + BATCH_SIZE]
        args = make_delayed_batch(batch, pad_id, device)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model(*args)
        tot += float(out["loss"].item())
        txt += float(out["text_loss"].item())
        cb0 += float(out["cb0_loss"].item())
        ac += float(out["acoustic_loss"].item())
        n += 1
    model.train()
    return {"loss": tot / n, "text": txt / n, "cb0": cb0 / n, "ac": ac / n}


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

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    mimi = MimiModel.from_pretrained("kyutai/mimi", use_kernels=False).eval().to(device)

    items = encode_all_dialogues(STEREO_DIR, mimi, tokenizer, device)
    total_hours = sum(it["T"] for it in items) / FRAME_RATE / 3600.0
    print(f"Dataset ready: {len(items)} dialogues ({total_hours:.2f} hours stereo audio)", flush=True)

    # Identical split seed=42 so val_items[0..2] are the EXACT SAME unseen dialogues as v1 for apples-to-apples comparison!
    indices = list(range(len(items)))
    random.Random(42).shuffle(indices)
    val_items = [items[i] for i in indices[:VAL_COUNT]]
    train_items = [items[i] for i in indices[VAL_COUNT:]]
    print(f"Split: {len(train_items)} train / {len(val_items)} unseen val (exact same split as v1!)", flush=True)

    model = QwenMoshiV2(
        BASE_MODEL_ID,
        text_pad_id=tokenizer.pad_token_id,
        d_dep=DEP_DIM,
        dep_layers=DEP_LAYERS,
        dep_heads=DEP_HEADS,
        lora_rank=LORA_RANK,
        dtype=dtype,
    ).to(device)

    # Split parameter groups: lower LR + stronger decay on Qwen LoRA, higher LR on Audio/Depformer
    qwen_params, audio_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        p.data = p.data.float()
        if name.startswith("qwen."):
            qwen_params.append(p)
        else:
            audio_params.append(p)

    n_qwen = sum(p.numel() for p in qwen_params)
    n_audio = sum(p.numel() for p in audio_params)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: Qwen LoRA={n_qwen:,} (lr={LR_QWEN}) + Audio/Depformer={n_audio:,} (lr={LR_AUDIO}) | Total={n_qwen+n_audio:,}/{total_params:,}", flush=True)

    optimizer = torch.optim.AdamW(
        [
            {"params": qwen_params, "lr": LR_QWEN, "weight_decay": 0.05},
            {"params": audio_params, "lr": LR_AUDIO, "weight_decay": 0.02},
        ]
    )
    all_trainable = qwen_params + audio_params

    steps_per_epoch = math.ceil(len(train_items) / BATCH_SIZE)
    total_steps = NUM_EPOCHS * steps_per_epoch
    warmup_steps = max(25, int(0.06 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"\n=== STARTING V2 TRAINING ({NUM_EPOCHS} epochs, {total_steps} steps, bs={BATCH_SIZE}, 1-step acoustic delay) ===", flush=True)
    t_train = time.time()
    rng = np.random.default_rng(42)
    best_val_loss = float("inf")
    best_epoch = 0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        perm = rng.permutation(len(train_items))
        ep_tot = ep_txt = ep_cb0 = ep_ac = 0.0
        n_b = 0

        for i in range(0, len(train_items), BATCH_SIZE):
            batch = [train_items[j] for j in perm[i : i + BATCH_SIZE]]
            args = make_delayed_batch(batch, tokenizer.pad_token_id, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(*args)
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
            optimizer.step()
            scheduler.step()

            ep_tot += float(loss.item())
            ep_txt += float(out["text_loss"].item())
            ep_cb0 += float(out["cb0_loss"].item())
            ep_ac += float(out["acoustic_loss"].item())
            n_b += 1

        tr = {"loss": ep_tot / n_b, "text": ep_txt / n_b, "cb0": ep_cb0 / n_b, "ac": ep_ac / n_b}
        va = evaluate(model, val_items, tokenizer.pad_token_id, device, dtype)
        rec = {
            "epoch": epoch,
            "train_loss": round(tr["loss"], 4),
            "train_text": round(tr["text"], 4),
            "train_cb0": round(tr["cb0"], 4),
            "train_ac": round(tr["ac"], 4),
            "val_loss": round(va["loss"], 4),
            "val_text": round(va["text"], 4),
            "val_cb0": round(va["cb0"], 4),
            "val_ac": round(va["ac"], 4),
        }
        history.append(rec)

        marker = ""
        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]
            best_epoch = epoch
            marker = "  <-- BEST VAL"
            trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
            ckpt = {
                "version": "v2_acoustic_delay_1",
                "base_model_id": BASE_MODEL_ID,
                "text_pad_id": tokenizer.pad_token_id,
                "lora_rank": LORA_RANK,
                "d_dep": DEP_DIM,
                "dep_layers": DEP_LAYERS,
                "dep_heads": DEP_HEADS,
                "acoustic_delay": 1,
                "best_epoch": best_epoch,
                "best_val_loss": round(best_val_loss, 4),
                "trainable_state_dict": {k: v.cpu().to(torch.bfloat16) for k, v in model.state_dict().items() if k in trainable_names},
            }
            torch.save(ckpt, OUTPUT_DIR / "best_qwen_moshi_v2_thai.pt")

        print(
            f"Epoch [{epoch:02d}/{NUM_EPOCHS:02d}] | "
            f"TR: tot={tr['loss']:.3f} (txt={tr['text']:.3f}, cb0={tr['cb0']:.3f}, ac={tr['ac']:.3f}) | "
            f"VA: tot={va['loss']:.3f} (txt={va['text']:.3f}, cb0={va['cb0']:.3f}, ac={va['ac']:.3f}){marker}",
            flush=True,
        )

    train_sec = time.time() - t_train
    print(f"\nTraining finished in {train_sec:.1f}s! Best val_loss={best_val_loss:.4f} at epoch {best_epoch}", flush=True)

    # Reload best validation checkpoint for streaming inference
    best_ckpt = torch.load(OUTPUT_DIR / "best_qwen_moshi_v2_thai.pt", weights_only=False)
    model.load_state_dict(best_ckpt["trainable_state_dict"], strict=False)
    model.to(device)
    model.qwen.gradient_checkpointing_disable()

    print("\n=== RUNNING STREAMING INFERENCE ON SAME UNSEEN VAL DIALOGUES AS V1 ===", flush=True)
    test_targets = [("unseen_val", val_items[0]), ("unseen_val", val_items[1]), ("unseen_val", val_items[2]), ("seen_train", train_items[0])]
    test_results = []

    for split_tag, item in test_targets:
        p_ids = item["persona_ids"].long().unsqueeze(0).to(device)
        u_codes = item["user_codes"].long().unsqueeze(0).to(device)

        # Save BOTH low-temp (0.15) and greedy (0.0) on first unseen dialogue, and 0.15 on all
        temps = [0.15, 0.0] if item["id"] == val_items[2]["id"] else [0.15]
        for ta in temps:
            with torch.amp.autocast("cuda", dtype=dtype):
                gen_text_ids, gen_ai_codes, ms_per_frame = model.stream_generate(
                    p_ids, u_codes, temp_text=0.0, temp_audio=ta, top_k_audio=12
                )

            non_pad = [tid for tid in gen_text_ids if tid != tokenizer.pad_token_id]
            pred_text = tokenizer.decode(non_pad, skip_special_tokens=True).strip()
            gt_non_pad = [int(tid) for tid in item["text_stream"].tolist() if tid != tokenizer.pad_token_id]
            gt_text = tokenizer.decode(gt_non_pad, skip_special_tokens=True).strip()

            with torch.inference_mode():
                ai_wav = mimi.decode(gen_ai_codes).audio_values[0, 0].cpu().numpy()

            orig_stereo, _ = sf.read(item["wav_path"], dtype="float32")
            user_wav = orig_stereo[:, 1]
            L = min(len(ai_wav), len(user_wav))
            ai_norm = ai_wav[:L] / (np.max(np.abs(ai_wav[:L])) + 1e-6) * 0.85
            duplex_stereo = np.stack([ai_norm, user_wav[:L]], axis=1)

            tsuf = f"_t{str(ta).replace('.', '')}"
            out_duplex = OUTPUT_DIR / f"v2_{split_tag}_duplex_{item['id']}{tsuf}.wav"
            out_ai = OUTPUT_DIR / f"v2_{split_tag}_ai_{item['id']}{tsuf}.wav"
            sf.write(out_duplex, duplex_stereo, MIMI_SR, subtype="PCM_16")
            sf.write(out_ai, ai_norm, MIMI_SR, subtype="PCM_16")

            rec = {
                "split": split_tag,
                "id": item["id"],
                "topic": item["topic"],
                "temp_audio": ta,
                "duration_sec": round(L / MIMI_SR, 2),
                "ms_per_80ms_frame": round(ms_per_frame, 1),
                "rtf": round(ms_per_frame / 80.0, 3),
                "gt_inner_monologue": gt_text,
                "pred_inner_monologue": pred_text,
                "duplex_wav": out_duplex.name,
                "ai_only_wav": out_ai.name,
            }
            test_results.append(rec)
            print(f"\n[{split_tag} | {item['id']} | temp={ta}] {rec['duration_sec']}s | {rec['ms_per_80ms_frame']} ms/frame (RTF={rec['rtf']})", flush=True)
            print(f"  GT  : {gt_text[:130]}...", flush=True)
            print(f"  PRED: {pred_text[:130]}...", flush=True)

    summary = {
        "architecture": f"Qwen2.5-1.5B (LoRA r={LORA_RANK}, lr={LR_QWEN}) + {DEP_LAYERS}L Depformer (d={DEP_DIM}, lr={LR_AUDIO}) + 1-Step Acoustic Delay + Persona Prefix + kyutai/mimi",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "dataset": {"total_dialogues": len(items), "train": len(train_items), "val": len(val_items), "total_hours": round(total_hours, 2)},
        "trainable_params": {"qwen_lora": n_qwen, "audio_depformer": n_audio, "total": n_qwen + n_audio},
        "epochs": NUM_EPOCHS,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "train_runtime_sec": round(train_sec, 1),
        "history": history,
        "tests": test_results,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {summary['total_elapsed_sec']}s! Saved outputs & best v2 checkpoint to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
