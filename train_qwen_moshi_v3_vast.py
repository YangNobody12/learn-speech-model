#!/usr/bin/env python3
"""
Qwen-Moshi v3 — ~20% Trainable Bilingual (EN + TH) Full-Duplex Voice AI Trainer on H100/A100 80GB.

Architecture (~343M trainable / ~1.74B total = ~19.7%):
  - Temporal Backbone: Qwen/Qwen2.5-1.5B-Instruct (bf16, use_kernels=False)
    + LoRA r=128, alpha=256, dropout=0.05 on all 7 projections (~148M trainable)
  - 8-Layer Causal Depformer (d=1024, 16 heads) + User/AI 8-CB Embeddings + 8 RVQ Heads (~195M trainable)
  - Proven 1-Step Acoustic Delay (Text + CB0 @ t, CB1..7 @ t+1)
  - Language + Persona Conditioning Prefix (`[LANG:TH]` / `[LANG:EN]`)

2-Stage Curriculum Training:
  - Stage 1 (Epochs 1..6): EN 70% / TH 30% | LR Qwen 1e-4, Audio 4e-4 | label_smoothing=0.03
  - Stage 2 (Epochs 7..8): TH 70% / EN 30% (90% OmniVoice inside TH) | LR Qwen 3e-5, Audio 1e-4 | label_smoothing=0.01 + EMA (decay=0.998)

Outputs:
  - outputs/best_phase1.pt, best_phase2_thai.pt, best_ema_thai.pt
  - outputs/unseen_th_*.wav (10 unseen Thai Full-Duplex stereo WAVs)
  - outputs/unseen_en_*.wav (3 unseen English Full-Duplex stereo WAVs)
  - outputs/results_v3.json (loss curves, acoustic clarity metrics, optional Whisper Thai CER)
"""

import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, MimiModel

DATA_DIR = Path(os.environ.get("DATA_DIR", "/workspace/v3_data"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/workspace/v3_outputs"))
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")

# Architecture (~20% trainable)
LORA_RANK = int(os.environ.get("LORA_RANK", "128"))
DEP_DIM = int(os.environ.get("DEP_DIM", "1024"))
DEP_LAYERS = int(os.environ.get("DEP_LAYERS", "8"))
DEP_HEADS = int(os.environ.get("DEP_HEADS", "16"))

# Training hyperparams (tuned for H100 80GB)
STAGE1_EPOCHS = int(os.environ.get("STAGE1_EPOCHS", "6"))
STAGE2_EPOCHS = int(os.environ.get("STAGE2_EPOCHS", "2"))
SAMPLES_PER_EPOCH = int(os.environ.get("SAMPLES_PER_EPOCH", "9600"))  # ~100h equivalent per epoch
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "12"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "3"))  # effective batch = 36
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "500"))  # 40s window @ 12.5 Hz
USE_GRAD_CKPT = os.environ.get("USE_GRAD_CKPT", "0") == "1"

S1_LR_QWEN = float(os.environ.get("S1_LR_QWEN", "1e-4"))
S1_LR_AUDIO = float(os.environ.get("S1_LR_AUDIO", "4e-4"))
S2_LR_QWEN = float(os.environ.get("S2_LR_QWEN", "3e-5"))
S2_LR_AUDIO = float(os.environ.get("S2_LR_AUDIO", "1e-4"))
EMA_DECAY = float(os.environ.get("EMA_DECAY", "0.998"))

N_Q = 8
CODEBOOK_SIZE = 2048
AUDIO_BOS = CODEBOOK_SIZE
MIMI_SR = 24000
FRAME_RATE = 12.5


def remove_acoustic_delay(delayed: torch.Tensor) -> torch.Tensor:
    B, K, Tp1 = delayed.shape
    T = Tp1 - 1
    out = torch.zeros((B, K, T), dtype=delayed.dtype, device=delayed.device)
    out[:, 0, :] = delayed[:, 0, :T]
    out[:, 1:, :] = delayed[:, 1:, 1 : T + 1]
    return out.clamp(0, CODEBOOK_SIZE - 1)


class QwenMoshiV3(nn.Module):
    """Full-Duplex Qwen2.5-1.5B (LoRA r=128) + 8L d=1024 Depformer + 1-Step Acoustic Delay."""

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

        base_qwen = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            dtype=dtype,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        base_qwen.config.use_cache = False
        if USE_GRAD_CKPT:
            base_qwen.gradient_checkpointing_enable()
            base_qwen.enable_input_require_grads()

        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.qwen = get_peft_model(base_qwen, lora_cfg)
        self.d_model = base_qwen.config.hidden_size
        self.vocab_size = base_qwen.config.vocab_size

        # Multi-stream audio input embeddings (AI delayed + User live)
        self.ai_in_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, self.d_model) for _ in range(N_Q)])
        self.user_in_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, self.d_model) for _ in range(N_Q)])
        for emb in list(self.ai_in_embs) + list(self.user_in_embs):
            nn.init.normal_(emb.weight, std=0.02)
        self.audio_in_scale = 1.0 / math.sqrt(2 * N_Q)

        # 8-Layer d=1024 Causal Depformer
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
            dropout=0.05,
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
        persona_ids: torch.Tensor,
        persona_mask: torch.Tensor,
        text_stream: torch.Tensor,
        ai_delayed: torch.Tensor,
        user_ext: torch.Tensor,
        frame_valid: torch.Tensor,
        text_valid: torch.Tensor,
        label_smoothing: float = 0.03,
    ):
        B, P = persona_ids.shape
        Tp1 = text_stream.shape[1]
        device = text_stream.device

        pad_t = torch.full((B, 1), self.text_pad_id, dtype=torch.long, device=device)
        prev_text = torch.cat([pad_t, text_stream[:, :-1]], dim=1)

        bos_a = torch.full((B, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)
        prev_ai = torch.cat([bos_a, ai_delayed[:, :, :-1]], dim=2)

        persona_embeds = self._text_embed(persona_ids).to(self.qwen.dtype)
        audio_embeds = self._build_temporal_inputs(prev_text, prev_ai, user_ext)

        full_embeds = torch.cat([persona_embeds, audio_embeds], dim=1)
        full_mask = torch.cat([persona_mask, frame_valid.long()], dim=1)

        out = self.qwen(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            use_cache=False,
            output_hidden_states=True,
        )
        h = out.hidden_states[-1][:, P:, :]
        text_logits = out.logits[:, P:, :]

        # Inner Monologue Text Loss
        flat_tv = text_valid.reshape(-1)
        t_logits_v = text_logits.reshape(B * Tp1, self.vocab_size)[flat_tv].float()
        t_targets_v = text_stream.reshape(B * Tp1)[flat_tv]
        text_weights = torch.ones(self.vocab_size, device=device, dtype=torch.float32)
        text_weights[self.text_pad_id] = 0.2
        text_loss = F.cross_entropy(t_logits_v, t_targets_v, weight=text_weights)

        # Depformer on valid frames
        flat_fv = frame_valid.reshape(-1)
        h_v = h.reshape(B * Tp1, self.d_model)[flat_fv]
        text_v = text_stream.reshape(B * Tp1)[flat_fv]
        ai_v = ai_delayed.permute(0, 2, 1).reshape(B * Tp1, self.n_q)[flat_fv]

        h_dep = self.h_to_dep(h_v)
        t_dep = self.text_to_dep(self._text_embed(text_v))
        dep_steps = [h_dep + t_dep]
        for k in range(self.n_q - 1):
            dep_steps.append(h_dep + self.dep_ai_embs[k](ai_v[:, k]))

        dep_in = torch.stack(dep_steps, dim=1) + self.dep_pos_emb
        dep_out = self.dep_norm(self.depformer(dep_in, mask=self.dep_causal_mask))

        cb_losses = []
        for k in range(self.n_q):
            logits_k = self.dep_heads[k](dep_out[:, k, :]).float()
            cb_losses.append(
                F.cross_entropy(
                    logits_k,
                    ai_v[:, k],
                    ignore_index=self.audio_bos,
                    label_smoothing=label_smoothing,
                )
            )

        cb0_loss = cb_losses[0]
        acoustic_loss = sum(cb_losses[1:]) / (self.n_q - 1)
        # v3 Clarity Balance: 2.0*text + 2.0*cb0 + 1.0*acoustic (normalized scale)
        total_loss = 2.0 * text_loss + 2.0 * cb0_loss + 1.0 * acoustic_loss

        return {
            "loss": total_loss,
            "text_loss": text_loss.detach(),
            "cb0_loss": cb0_loss.detach(),
            "acoustic_loss": acoustic_loss.detach(),
        }

    @torch.inference_mode()
    def stream_generate(
        self,
        persona_ids: torch.Tensor,
        user_codes: torch.Tensor,
        temp_text: float = 0.0,
        temp_audio: float = 0.15,
        top_k_audio: int = 12,
    ):
        self.eval()
        self.qwen.config.use_cache = True
        device = user_codes.device
        T = user_codes.shape[2]

        bos_u = torch.full((1, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)
        user_ext = torch.cat([user_codes, bos_u], dim=2)

        pre = self.qwen(inputs_embeds=self._text_embed(persona_ids).to(self.qwen.dtype), use_cache=True)
        past_kv = pre.past_key_values

        prev_text = torch.tensor([[self.text_pad_id]], dtype=torch.long, device=device)
        prev_ai = torch.full((1, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)

        gen_text, gen_delayed = [], []
        t_start = time.time()

        for t in range(T + 1):
            curr_user = user_ext[:, :, t : t + 1]
            with torch.amp.autocast("cuda", dtype=self.qwen.dtype):
                x = self._build_temporal_inputs(prev_text, prev_ai, curr_user)
                out = self.qwen(inputs_embeds=x, past_key_values=past_kv, use_cache=True, output_hidden_states=True)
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
        delayed_tensor = torch.tensor(gen_delayed, dtype=torch.long, device=device).T.unsqueeze(0)
        audio_tensor = remove_acoustic_delay(delayed_tensor)
        self.qwen.config.use_cache = False
        return gen_text, audio_tensor, ms_per_frame


def make_delayed_batch(batch_items, pad_id: int, device: str, max_frames: int = MAX_FRAMES, random_crop: bool = True):
    """Build batch with 1-step Acoustic Delay and optional random window cropping for long dialogues."""
    B = len(batch_items)
    cropped = []
    for b in batch_items:
        L = b["T"]
        if L > max_frames:
            s = random.randint(0, L - max_frames) if random_crop else 0
            e = s + max_frames
            cropped.append((b["persona_ids"], b["text_stream"][s:e], b["ai_codes"][:, s:e], b["user_codes"][:, s:e], max_frames))
        else:
            cropped.append((b["persona_ids"], b["text_stream"], b["ai_codes"], b["user_codes"], L))

    max_P = max(len(c[0]) for c in cropped)
    max_Tp1 = max(c[4] for c in cropped) + 1

    persona_ids = torch.full((B, max_P), pad_id, dtype=torch.long, device=device)
    persona_mask = torch.zeros((B, max_P), dtype=torch.long, device=device)
    text_b = torch.full((B, max_Tp1), pad_id, dtype=torch.long, device=device)
    ai_delayed = torch.full((B, N_Q, max_Tp1), AUDIO_BOS, dtype=torch.long, device=device)
    user_ext = torch.full((B, N_Q, max_Tp1), AUDIO_BOS, dtype=torch.long, device=device)
    frame_valid = torch.zeros((B, max_Tp1), dtype=torch.bool, device=device)
    text_valid = torch.zeros((B, max_Tp1), dtype=torch.bool, device=device)

    for i, (p_ids, t_st, ai_c, usr_c, L) in enumerate(cropped):
        p_len = len(p_ids)
        persona_ids[i, max_P - p_len :] = p_ids.long()
        persona_mask[i, max_P - p_len :] = 1
        text_b[i, :L] = t_st.long()
        user_ext[i, :, :L] = usr_c.long()
        ai_delayed[i, 0, :L] = ai_c[0].long()
        ai_delayed[i, 1:, 1 : L + 1] = ai_c[1:].long()
        frame_valid[i, : L + 1] = True
        text_valid[i, :L] = True

    return persona_ids, persona_mask, text_b, ai_delayed, user_ext, frame_valid, text_valid


def sample_epoch_pool(
    th_omni: list,
    th_f5: list,
    en_all: list,
    total_samples: int,
    th_ratio: float,
    omni_ratio_in_th: float,
    rng: random.Random,
) -> list:
    """Create a shuffled epoch sample list with exact EN/TH ratio and OmniVoice priority inside TH."""
    n_th = int(round(total_samples * th_ratio))
    n_en = total_samples - n_th

    n_omni = int(round(n_th * omni_ratio_in_th)) if th_f5 else n_th
    n_f5 = n_th - n_omni

    def draw(pool, k):
        if not pool or k <= 0:
            return []
        res = []
        while len(res) < k:
            shuffled = list(pool)
            rng.shuffle(shuffled)
            res.extend(shuffled)
        return res[:k]

    epoch_items = draw(th_omni, n_omni) + draw(th_f5, n_f5) + draw(en_all, n_en)
    rng.shuffle(epoch_items)
    return epoch_items


@torch.inference_mode()
def evaluate(model, val_items, pad_id: int, device: str, dtype, label_smoothing: float = 0.0):
    model.eval()
    tot = txt = cb0 = ac = 0.0
    n = 0
    for i in range(0, len(val_items), BATCH_SIZE):
        batch = val_items[i : i + BATCH_SIZE]
        args = make_delayed_batch(batch, pad_id, device, max_frames=MAX_FRAMES, random_crop=False)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model(*args, label_smoothing=label_smoothing)
        tot += float(out["loss"].item())
        txt += float(out["text_loss"].item())
        cb0 += float(out["cb0_loss"].item())
        ac += float(out["acoustic_loss"].item())
        n += 1
    model.train()
    return {"loss": tot / max(n, 1), "text": txt / max(n, 1), "cb0": cb0 / max(n, 1), "ac": ac / max(n, 1)}


def extract_trainable_state(model: nn.Module) -> dict:
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.state_dict().items() if k in names}


def spectral_clarity_metrics(wav: np.ndarray, sr: int = MIMI_SR) -> dict:
    """Measure RMS, spectral flatness, and high-frequency (>4 kHz) energy ratio."""
    rms = float(np.sqrt(np.mean(wav**2)) + 1e-9)
    spec = np.abs(np.fft.rfft(wav)) + 1e-9
    freqs = np.fft.rfftfreq(len(wav), 1.0 / sr)
    pow_s = spec**2
    flatness = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    hf_ratio = float(np.sum(pow_s[freqs >= 4000.0]) / (np.sum(pow_s) + 1e-9))
    return {"rms": round(rms, 4), "spectral_flatness": round(flatness, 5), "hf_energy_ratio": round(hf_ratio, 4)}


def run_stage(
    stage_name: str,
    model: QwenMoshiV3,
    th_omni: list,
    th_f5: list,
    en_all: list,
    val_th: list,
    val_en: list,
    pad_id: int,
    device: str,
    dtype,
    num_epochs: int,
    th_ratio: float,
    omni_ratio_in_th: float,
    lr_qwen: float,
    lr_audio: float,
    label_smoothing: float,
    use_ema: bool,
    best_save_path: Path,
    ema_save_path: Path | None,
    epoch_offset: int,
    history: list,
):
    qwen_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("qwen.")]
    audio_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("qwen.")]
    all_trainable = qwen_params + audio_params

    optimizer = torch.optim.AdamW(
        [
            {"params": qwen_params, "lr": lr_qwen, "weight_decay": 0.03},
            {"params": audio_params, "lr": lr_audio, "weight_decay": 0.02},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    steps_per_epoch = math.ceil(SAMPLES_PER_EPOCH / (BATCH_SIZE * GRAD_ACCUM))
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = max(20, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    ema_state = None
    if use_ema:
        ema_state = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad}

    print(
        f"\n================ {stage_name} ================\n"
        f"Epochs={num_epochs} | Mix=TH {th_ratio*100:.0f}% / EN {(1-th_ratio)*100:.0f}% | "
        f"LR=(qwen={lr_qwen}, audio={lr_audio}) | smooth={label_smoothing} | EMA={use_ema} | "
        f"bs={BATCH_SIZE}x{GRAD_ACCUM}={BATCH_SIZE*GRAD_ACCUM} | steps/ep={steps_per_epoch}",
        flush=True,
    )

    best_metric = float("inf")
    rng = random.Random(100 + epoch_offset)

    for ep in range(1, num_epochs + 1):
        global_ep = epoch_offset + ep
        t_ep = time.time()
        model.train()
        pool = sample_epoch_pool(th_omni, th_f5, en_all, SAMPLES_PER_EPOCH, th_ratio, omni_ratio_in_th, rng)

        optimizer.zero_grad(set_to_none=True)
        run_loss = run_txt = run_cb0 = run_ac = 0.0
        n_micro = 0
        opt_step = 0

        for i in range(0, len(pool), BATCH_SIZE):
            batch = pool[i : i + BATCH_SIZE]
            if len(batch) < 2:
                continue
            args = make_delayed_batch(batch, pad_id, device, max_frames=MAX_FRAMES, random_crop=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(*args, label_smoothing=label_smoothing)
                loss = out["loss"] / GRAD_ACCUM
            loss.backward()

            run_loss += float(out["loss"].item())
            run_txt += float(out["text_loss"].item())
            run_cb0 += float(out["cb0_loss"].item())
            run_ac += float(out["acoustic_loss"].item())
            n_micro += 1

            if n_micro % GRAD_ACCUM == 0 or (i + BATCH_SIZE) >= len(pool):
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if ema_state is not None:
                    with torch.no_grad():
                        for n, p in model.named_parameters():
                            if p.requires_grad:
                                ema_state[n].mul_(EMA_DECAY).add_(p.detach().float(), alpha=1.0 - EMA_DECAY)

                if opt_step % 50 == 0:
                    elapsed = time.time() - t_ep
                    print(
                        f"  [Ep {global_ep:02d} step {opt_step:3d}/{steps_per_epoch}] "
                        f"loss={run_loss/n_micro:.4f} (txt={run_txt/n_micro:.3f}, cb0={run_cb0/n_micro:.3f}, ac={run_ac/n_micro:.3f}) | "
                        f"lr_a={scheduler.get_last_lr()[1]:.2e} | {elapsed:.0f}s",
                        flush=True,
                    )

        # Evaluate BOTH unseen Thai & unseen English (zero smoothing for pure net cross-entropy)
        v_th = evaluate(model, val_th, pad_id, device, dtype, label_smoothing=0.0)
        v_en = evaluate(model, val_en, pad_id, device, dtype, label_smoothing=0.0)
        ep_sec = time.time() - t_ep

        # Selection metric: bilingual in Stage 1, Thai-focused in Stage 2
        sel_metric = (0.5 * v_th["loss"] + 0.5 * v_en["loss"]) if th_ratio < 0.5 else v_th["loss"]
        marker = ""
        if sel_metric < best_metric:
            best_metric = sel_metric
            torch.save(
                {
                    "stage": stage_name,
                    "epoch": global_ep,
                    "val_th": v_th,
                    "val_en": v_en,
                    "config": {
                        "base_model_id": BASE_MODEL_ID,
                        "lora_rank": LORA_RANK,
                        "dep_dim": DEP_DIM,
                        "dep_layers": DEP_LAYERS,
                        "dep_heads": DEP_HEADS,
                    },
                    "trainable_state_dict": extract_trainable_state(model),
                },
                best_save_path,
            )
            marker = " *BEST*"

        row = {
            "stage": stage_name,
            "epoch": global_ep,
            "train_loss": round(run_loss / max(n_micro, 1), 4),
            "val_th": {k: round(v, 4) for k, v in v_th.items()},
            "val_en": {k: round(v, 4) for k, v in v_en.items()},
            "epoch_sec": round(ep_sec, 1),
        }
        history.append(row)
        print(
            f"Epoch [{global_ep:02d}] ({ep_sec:.0f}s) | train={row['train_loss']:.4f} | "
            f"val_TH={v_th['loss']:.4f} (txt={v_th['text']:.3f}, cb0={v_th['cb0']:.3f}, ac={v_th['ac']:.3f}) | "
            f"val_EN={v_en['loss']:.4f} (txt={v_en['text']:.3f}, cb0={v_en['cb0']:.3f}, ac={v_en['ac']:.3f}){marker}",
            flush=True,
        )

    # Evaluate & save EMA model at end of Stage 2
    if ema_state is not None and ema_save_path is not None:
        raw_backup = extract_trainable_state(model)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(ema_state[n].to(p.dtype))
        v_th_ema = evaluate(model, val_th, pad_id, device, dtype, label_smoothing=0.0)
        v_en_ema = evaluate(model, val_en, pad_id, device, dtype, label_smoothing=0.0)
        print(
            f"[EMA Eval] val_TH={v_th_ema['loss']:.4f} (txt={v_th_ema['text']:.3f}, cb0={v_th_ema['cb0']:.3f}, ac={v_th_ema['ac']:.3f}) | "
            f"val_EN={v_en_ema['loss']:.4f}",
            flush=True,
        )
        torch.save(
            {
                "stage": stage_name + "_EMA",
                "epoch": epoch_offset + num_epochs,
                "val_th": v_th_ema,
                "val_en": v_en_ema,
                "config": {
                    "base_model_id": BASE_MODEL_ID,
                    "lora_rank": LORA_RANK,
                    "dep_dim": DEP_DIM,
                    "dep_layers": DEP_LAYERS,
                    "dep_heads": DEP_HEADS,
                },
                "trainable_state_dict": extract_trainable_state(model),
            },
            ema_save_path,
        )
        return v_th_ema, v_en_ema, raw_backup
    return None, None, None


def main():
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = "cuda"
    dtype = torch.bfloat16
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB",
        flush=True,
    )

    # Load pre-tokenized caches
    th_train = torch.load(DATA_DIR / "cache_train_th.pt", weights_only=False)
    th_val = torch.load(DATA_DIR / "cache_val_th.pt", weights_only=False)
    en_train = torch.load(DATA_DIR / "cache_train_en.pt", weights_only=False)
    en_val = torch.load(DATA_DIR / "cache_val_en.pt", weights_only=False)

    th_omni = [x for x in th_train if x.get("source") == "omnivoice_3k"]
    th_f5 = [x for x in th_train if x.get("source") != "omnivoice_3k"]
    print(
        f"Loaded caches: TH_train={len(th_train)} (omni={len(th_omni)}, f5={len(th_f5)}) | "
        f"EN_train={len(en_train)} | val_TH={len(th_val)} | val_EN={len(en_val)}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    model = QwenMoshiV3(BASE_MODEL_ID, text_pad_id=pad_id, dtype=dtype).to(device)
    n_qwen = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("qwen."))
    n_audio = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and not n.startswith("qwen."))
    n_tot = sum(p.numel() for p in model.parameters())
    print(
        f"Params: Qwen_LoRA={n_qwen:,} + Audio_Depformer={n_audio:,} = {n_qwen+n_audio:,} / {n_tot:,} "
        f"({(n_qwen+n_audio)/n_tot*100:.2f}% trainable)",
        flush=True,
    )

    history = []
    ckpt_p1 = OUTPUT_DIR / "best_phase1.pt"
    ckpt_p2 = OUTPUT_DIR / "best_phase2_thai.pt"
    ckpt_ema = OUTPUT_DIR / "best_ema_thai.pt"

    # Stage 1: EN 70% / TH 30% (6 Epochs)
    run_stage(
        stage_name="STAGE_1_EN70_TH30",
        model=model,
        th_omni=th_omni,
        th_f5=th_f5,
        en_all=en_train,
        val_th=th_val,
        val_en=en_val,
        pad_id=pad_id,
        device=device,
        dtype=dtype,
        num_epochs=STAGE1_EPOCHS,
        th_ratio=0.30,
        omni_ratio_in_th=0.85,
        lr_qwen=S1_LR_QWEN,
        lr_audio=S1_LR_AUDIO,
        label_smoothing=0.03,
        use_ema=False,
        best_save_path=ckpt_p1,
        ema_save_path=None,
        epoch_offset=0,
        history=history,
    )

    # Reload best Stage 1 checkpoint before Stage 2
    p1_ckpt = torch.load(ckpt_p1, weights_only=False)
    model.load_state_dict(p1_ckpt["trainable_state_dict"], strict=False)
    print(f"\nLoaded best Stage 1 ckpt (epoch={p1_ckpt['epoch']}) for Stage 2 Thai Polish!", flush=True)

    # Stage 2: TH 70% / EN 30% (2 Final Epochs + EMA)
    v_th_ema, v_en_ema, _ = run_stage(
        stage_name="STAGE_2_TH70_EN30",
        model=model,
        th_omni=th_omni,
        th_f5=th_f5,
        en_all=en_train,
        val_th=th_val,
        val_en=en_val,
        pad_id=pad_id,
        device=device,
        dtype=dtype,
        num_epochs=STAGE2_EPOCHS,
        th_ratio=0.70,
        omni_ratio_in_th=0.92,
        lr_qwen=S2_LR_QWEN,
        lr_audio=S2_LR_AUDIO,
        label_smoothing=0.01,
        use_ema=True,
        best_save_path=ckpt_p2,
        ema_save_path=ckpt_ema,
        epoch_offset=STAGE1_EPOCHS,
        history=history,
    )

    # Choose best between Phase 2 regular vs EMA for unseen inference
    p2_ckpt = torch.load(ckpt_p2, weights_only=False)
    ema_ckpt = torch.load(ckpt_ema, weights_only=False)
    if ema_ckpt["val_th"]["loss"] <= p2_ckpt["val_th"]["loss"]:
        chosen_name = "best_ema_thai.pt"
        chosen_ckpt = ema_ckpt
    else:
        chosen_name = "best_phase2_thai.pt"
        chosen_ckpt = p2_ckpt
    model.load_state_dict(chosen_ckpt["trainable_state_dict"], strict=False)
    print(f"\n=== UNSEEN FULL-DUPLEX INFERENCE using {chosen_name} (val_TH={chosen_ckpt['val_th']['loss']:.4f}) ===", flush=True)

    # Load Mimi decoder for WAV generation
    mimi = MimiModel.from_pretrained("kyutai/mimi", use_kernels=False).to(device).eval()

    # Select 8 unseen OmniVoice TH + 2 unseen F5-TTS TH + 3 unseen DailyTalk EN
    val_th_omni = [x for x in th_val if x.get("source") == "omnivoice_3k"][:8]
    val_th_f5 = [x for x in th_val if x.get("source") != "omnivoice_3k"][:2]
    val_en_samples = en_val[:3]
    infer_samples = val_th_omni + val_th_f5 + val_en_samples

    infer_reports = []
    for idx, item in enumerate(infer_samples, 1):
        p_ids = item["persona_ids"].long().unsqueeze(0).to(device)
        u_codes = item["user_codes"][:, : min(item["T"], 375)].long().unsqueeze(0).to(device)  # up to 30s

        # Decode reference user channel from Mimi codes
        with torch.inference_mode():
            user_wav = mimi.decode(u_codes).audio_values[0, 0].cpu().numpy()

        # Generate AI channel (temp_audio=0.15, top_k=12)
        gen_text_ids, ai_codes, ms_f = model.stream_generate(
            p_ids, u_codes, temp_text=0.0, temp_audio=0.15, top_k_audio=12
        )
        with torch.inference_mode():
            ai_wav = mimi.decode(ai_codes).audio_values[0, 0].cpu().numpy()

        n = min(len(ai_wav), len(user_wav))
        stereo = np.stack([ai_wav[:n], user_wav[:n]], axis=1)
        out_name = f"unseen_{item['lang']}_{idx:02d}_{item['id']}.wav"
        sf.write(OUTPUT_DIR / out_name, np.clip(stereo, -1.0, 1.0), MIMI_SR, subtype="PCM_16")

        non_pad = [t for t in gen_text_ids if t != pad_id]
        gen_str = tokenizer.decode(non_pad, skip_special_tokens=True).strip()
        gt_non_pad = [int(t) for t in item["text_stream"][: u_codes.shape[2]] if int(t) != pad_id]
        gt_str = tokenizer.decode(gt_non_pad, skip_special_tokens=True).strip()

        metrics = spectral_clarity_metrics(ai_wav[:n], MIMI_SR)
        rep = {
            "file": out_name,
            "lang": item["lang"],
            "source": item["source"],
            "ms_per_frame": round(ms_f, 2),
            "rtf": round(ms_f / 80.0, 3),
            "clarity": metrics,
            "gen_text": gen_str[:300],
            "gt_text": gt_str[:300],
        }
        infer_reports.append(rep)
        print(
            f"  [{idx:02d}] {out_name} | {ms_f:.1f}ms/f (RTF={ms_f/80:.2f}) | "
            f"flat={metrics['spectral_flatness']:.5f} hf={metrics['hf_energy_ratio']:.3f} | gen='{gen_str[:80]}'",
            flush=True,
        )

    results = {
        "architecture": f"Qwen2.5-1.5B (LoRA r={LORA_RANK}) + {DEP_LAYERS}L Depformer (d={DEP_DIM}) + 1-Step Acoustic Delay + kyutai/mimi",
        "trainable_params": {"qwen_lora": n_qwen, "audio_depformer": n_audio, "total": n_qwen + n_audio, "pct": round((n_qwen + n_audio) / n_tot * 100, 2)},
        "chosen_checkpoint": chosen_name,
        "best_phase1_val_th": p1_ckpt["val_th"],
        "best_phase1_val_en": p1_ckpt["val_en"],
        "best_phase2_val_th": p2_ckpt["val_th"],
        "best_phase2_val_en": p2_ckpt["val_en"],
        "ema_val_th": ema_ckpt["val_th"],
        "ema_val_en": ema_ckpt["val_en"],
        "history": history,
        "inference_samples": infer_reports,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (OUTPUT_DIR / "results_v3.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ALL TRAINING & EVALUATION COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
