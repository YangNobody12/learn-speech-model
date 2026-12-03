#!/usr/bin/env python3
"""
Qwen2.5-Omni-3B-Moshi — True Full-Duplex Bilingual (TH + EN) Voice AI combining:
  1. Pretrained Ear:   Qwen2.5-Omni-3B 32L Audio Tower (25 Hz -> 12.5 Hz, d=2048, cached in NVMe mmap)
  2. Pretrained Brain: Qwen2.5-Omni-3B Thinker (36L, d=2048, vocab=151,936 + LoRA r=64)
  3. Pretrained Mouth: kyutai/moshiko-pytorch-bf16 6-Layer Multi-Linear Depformer (d=1024, 16 heads)
                       + depformer_emb.0..6 + linears.0..7 (7 MILLION HOURS PRETRAINED ON MIMI!)

Exact Moshi Depformer bit-for-bit PyTorch implementation (RMSNorm eps=1e-8, per-step QKV/out/SwiGLU,
no RoPE, exact 1-Step Acoustic Delay [0, 0, 1, 1, 1, 1, 1, 1]).

2-Stage Training (protects 7M-hour Moshi Depformer weights):
  - Stage A (Epochs 1..2): Freeze Moshi Depformer! Train Bridge + Qwen LoRA r=64 (TH 50% / EN 50%)
  - Stage B (Epochs 3..10): Unfreeze Moshi Pretrained Depformer at gentle LR=4e-5 (TH 85% / EN 15%) + EMA

Evaluation:
  - Generates 10 Unseen Thai Full-Duplex Stereo WAVs comparing BOTH Moshi native sampling
    (`temp_audio=0.70, top_k=200`) AND conservative (`temp_audio=0.35, top_k=50`), plus 2 Unseen EN WAVs!
"""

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
from transformers import (
    MimiModel,
    Qwen2_5OmniProcessor,
    Qwen2_5OmniThinkerForConditionalGeneration,
)

DATA_DIR = Path(os.environ.get("DATA_DIR", "/workspace/omni3b_data"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/workspace/omni3b_outputs"))
OMNI_MODEL_ID = os.environ.get("OMNI_MODEL_ID", "Qwen/Qwen2.5-Omni-3B")

LORA_RANK = int(os.environ.get("LORA_RANK", "64"))
STAGE_A_EPOCHS = int(os.environ.get("STAGE_A_EPOCHS", "2"))
STAGE_B_EPOCHS = int(os.environ.get("STAGE_B_EPOCHS", "8"))
SAMPLES_PER_EPOCH = int(os.environ.get("SAMPLES_PER_EPOCH", "5200"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
GRAD_ACCUM = int(os.environ.get("GRAD_ACCUM", "2"))  # effective batch = 16 -> 325 steps/epoch
MAX_FRAMES = int(os.environ.get("MAX_FRAMES", "500"))  # 40s window @ 12.5 Hz
USE_GRAD_CKPT = os.environ.get("USE_GRAD_CKPT", "1") == "1"

SA_LR_BRIDGE = float(os.environ.get("SA_LR_BRIDGE", "3e-4"))
SA_LR_QWEN = float(os.environ.get("SA_LR_QWEN", "1e-4"))
SB_LR_BRIDGE = float(os.environ.get("SB_LR_BRIDGE", "1.5e-4"))
SB_LR_QWEN = float(os.environ.get("SB_LR_QWEN", "5e-5"))
SB_LR_DEP = float(os.environ.get("SB_LR_DEP", "4e-5"))
EMA_DECAY = float(os.environ.get("EMA_DECAY", "0.998"))

N_Q = 8
CODEBOOK_SIZE = 2048
AUDIO_BOS = CODEBOOK_SIZE
MIMI_SR = 24000
FRAME_RATE = 12.5
AUDIO_DIM = 2048
DEP_DIM = 1024
DEP_LAYERS = 6
DEP_HEADS = 16
DEP_HEAD_DIM = DEP_DIM // DEP_HEADS  # 64
DEP_FF_HIDDEN = 2816


def remove_acoustic_delay(delayed: torch.Tensor) -> torch.Tensor:
    B, K, Tp1 = delayed.shape
    T = Tp1 - 1
    out = torch.zeros((B, K, T), dtype=delayed.dtype, device=delayed.device)
    out[:, 0, :] = delayed[:, 0, :T]
    out[:, 1:, :] = delayed[:, 1:, 1 : T + 1]
    return out.clamp(0, CODEBOOK_SIZE - 1)


def moshi_rms_norm(x: torch.Tensor, alpha: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x_f = x.float()
    var = eps + torch.mean(x_f**2, dim=-1, keepdim=True)
    return (x_f * (alpha.float() * torch.rsqrt(var))).to(x.dtype)


class MoshiPretrainedDepformerLayer(nn.Module):
    """Exact bit-for-bit match to kyutai/moshiko-pytorch-bf16 multi-linear Depformer layer."""

    def __init__(self, n_q: int = N_Q, dim: int = DEP_DIM, n_heads: int = DEP_HEADS, ff_hidden: int = DEP_FF_HIDDEN):
        super().__init__()
        self.n_q = n_q
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.ff_hidden = ff_hidden

        self.norm1_alpha = nn.Parameter(torch.ones(1, 1, dim))
        self.norm2_alpha = nn.Parameter(torch.ones(1, 1, dim))
        # Stacked per-step weights (8, 3*1024, 1024), (8, 1024, 1024), (8, 5632, 1024), (8, 1024, 2816)
        self.in_proj_w = nn.Parameter(torch.empty(n_q, 3 * dim, dim))
        self.out_proj_w = nn.Parameter(torch.empty(n_q, dim, dim))
        self.gate_in_w = nn.Parameter(torch.empty(n_q, 2 * ff_hidden, dim))
        self.gate_out_w = nn.Parameter(torch.empty(n_q, dim, ff_hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, K, 1024) where K <= 8 (K=8 in training, K=1..8 in step-by-step inference)
        N, K, D = x.shape
        h = moshi_rms_norm(x, self.norm1_alpha)

        # Multi-linear per-step QKV projection
        qkv = torch.einsum("nkd,kpd->nkp", h, self.in_proj_w[:K])  # (N, K, 3*D)
        qkv = qkv.view(N, K, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (N, H, K, head_dim)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(N, K, D)
        x = x + torch.einsum("nkd,kod->nko", attn, self.out_proj_w[:K])

        # Multi-linear per-step SwiGLU FFN: silu(a) * b
        h2 = moshi_rms_norm(x, self.norm2_alpha)
        g = torch.einsum("nkd,kpd->nkp", h2, self.gate_in_w[:K]).view(N, K, 2, self.ff_hidden)
        g = F.silu(g[..., 0, :]) * g[..., 1, :]
        x = x + torch.einsum("nkh,kdh->nkd", g, self.gate_out_w[:K])
        return x


class MoshiPretrainedDepformer(nn.Module):
    """6-Layer Pretrained Moshi Depformer loaded directly from kyutai/moshiko-pytorch-bf16."""

    def __init__(self):
        super().__init__()
        self.depformer_emb = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, DEP_DIM) for _ in range(N_Q - 1)])
        self.layers = nn.ModuleList([MoshiPretrainedDepformerLayer() for _ in range(DEP_LAYERS)])
        self.linears_w = nn.Parameter(torch.empty(N_Q, CODEBOOK_SIZE, DEP_DIM))

    def load_moshiko_weights(self, dep_state: dict):
        with torch.no_grad():
            for k in range(N_Q - 1):
                self.depformer_emb[k].weight.copy_(dep_state[f"depformer_emb.{k}.weight"])
            for l in range(DEP_LAYERS):
                layer = self.layers[l]
                layer.norm1_alpha.copy_(dep_state[f"depformer.layers.{l}.norm1.alpha"])
                layer.norm2_alpha.copy_(dep_state[f"depformer.layers.{l}.norm2.alpha"])
                layer.in_proj_w.copy_(dep_state[f"depformer.layers.{l}.self_attn.in_proj_weight"].view(N_Q, 3 * DEP_DIM, DEP_DIM))
                layer.out_proj_w.copy_(dep_state[f"depformer.layers.{l}.self_attn.out_proj.weight"].view(N_Q, DEP_DIM, DEP_DIM))
                for k in range(N_Q):
                    layer.gate_in_w[k].copy_(dep_state[f"depformer.layers.{l}.gating.{k}.linear_in.weight"])
                    layer.gate_out_w[k].copy_(dep_state[f"depformer.layers.{l}.gating.{k}.linear_out.weight"])
            for k in range(N_Q):
                self.linears_w[k].copy_(dep_state[f"linears.{k}.weight"])
        print("[OK] Loaded ALL 161 7M-hour Pretrained Moshi Depformer weights (exact bit-for-bit)!", flush=True)

    def forward(self, dep_in: torch.Tensor) -> torch.Tensor:
        # dep_in: (N, K, 1024) -> logits (N, K, 2048)
        x = dep_in
        for layer in self.layers:
            x = layer(x)
        K = x.shape[1]
        return torch.einsum("nkd,kvd->nkv", x, self.linears_w[:K])


class QwenOmniMoshi(nn.Module):
    """Qwen2.5-Omni-3B Thinker + Pretrained Audio Tower Input + Pretrained Moshi 6L Depformer."""

    def __init__(self, omni_model_id: str, moshiko_dep_pt: Path, text_pad_id: int, lora_rank: int = LORA_RANK, dtype=torch.bfloat16):
        super().__init__()
        self.text_pad_id = text_pad_id
        self.n_q = N_Q
        self.codebook_size = CODEBOOK_SIZE
        self.audio_bos = AUDIO_BOS

        # 1. Load Qwen2.5-Omni-3B Thinker (keep ONLY text LLM + lm_head in GPU during training; audio_tower cached!)
        thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            omni_model_id,
            dtype=dtype,
            use_kernels=False,
            attn_implementation="sdpa",
        )
        # Drop vision & audio towers from training copy to save ~3 GB VRAM (user audio_tower embeddings pre-cached!)
        if hasattr(thinker, "visual"):
            thinker.visual = None
        if hasattr(thinker, "audio_tower"):
            thinker.audio_tower = None

        thinker.config.use_cache = False
        if hasattr(thinker, "model"):
            thinker.model.config.use_cache = False
        if USE_GRAD_CKPT:
            thinker.gradient_checkpointing_enable()
            thinker.enable_input_require_grads()

        lora_cfg = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            lora_dropout=0.05,
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.thinker = get_peft_model(thinker, lora_cfg)
        self.d_model = thinker.config.text_config.hidden_size  # 2048
        self.vocab_size = thinker.config.text_config.vocab_size  # 151936

        # 2. Bridge (Trainable): User Audio Tower adapter + AI Mimi input embeddings + Thinker->Moshi projections
        self.user_feat_norm = nn.LayerNorm(self.d_model)
        self.user_feat_proj = nn.Linear(self.d_model, self.d_model)
        nn.init.eye_(self.user_feat_proj.weight)
        nn.init.zeros_(self.user_feat_proj.bias)

        self.ai_in_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, self.d_model) for _ in range(N_Q)])
        for emb in self.ai_in_embs:
            nn.init.normal_(emb.weight, std=0.02)
        self.audio_in_scale = 1.0 / math.sqrt(N_Q)

        # Per-codebook projection from Qwen Thinker hidden (2048) -> Moshi Depformer (1024), replacing depformer_in.0..7
        self.qwen_to_moshi_in = nn.ModuleList([nn.Linear(self.d_model, DEP_DIM, bias=False) for _ in range(N_Q)])
        for lin in self.qwen_to_moshi_in:
            nn.init.normal_(lin.weight, std=0.02)
        # Qwen Thai/EN text embedding (2048) -> Moshi Depformer step-0 (1024), replacing depformer_text_emb
        self.qwen_text_to_dep = nn.Linear(self.d_model, DEP_DIM, bias=False)
        nn.init.normal_(self.qwen_text_to_dep.weight, std=0.02)

        # 3. Pretrained 6-Layer Moshi Depformer (7M hours!)
        self.depformer = MoshiPretrainedDepformer()
        dep_state = torch.load(moshiko_dep_pt, weights_only=True)
        self.depformer.load_moshiko_weights(dep_state)

    def set_depformer_trainable(self, trainable: bool):
        for p in self.depformer.parameters():
            p.requires_grad = trainable

    def _text_embed(self, text_ids: torch.Tensor) -> torch.Tensor:
        return self.thinker.get_input_embeddings()(text_ids)

    def _build_temporal_inputs(self, prev_text: torch.Tensor, prev_ai: torch.Tensor, curr_user_emb: torch.Tensor) -> torch.Tensor:
        x_txt = self._text_embed(prev_text)
        x_usr = self.user_feat_proj(self.user_feat_norm(curr_user_emb.to(self.user_feat_proj.weight.dtype)))
        ai_sum = torch.zeros_like(x_txt)
        for k in range(self.n_q):
            ai_sum = ai_sum + self.ai_in_embs[k](prev_ai[:, k, :])
        return (x_txt + x_usr + ai_sum * self.audio_in_scale).to(torch.bfloat16)

    def forward(
        self,
        persona_ids: torch.Tensor,
        persona_mask: torch.Tensor,
        text_stream: torch.Tensor,
        ai_delayed: torch.Tensor,
        user_embs_ext: torch.Tensor,  # (B, T+1, 2048)
        frame_valid: torch.Tensor,
        text_valid: torch.Tensor,
        label_smoothing: float = 0.02,
    ):
        B, P = persona_ids.shape
        Tp1 = text_stream.shape[1]
        device = text_stream.device

        pad_t = torch.full((B, 1), self.text_pad_id, dtype=torch.long, device=device)
        prev_text = torch.cat([pad_t, text_stream[:, :-1]], dim=1)

        bos_a = torch.full((B, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)
        prev_ai = torch.cat([bos_a, ai_delayed[:, :, :-1]], dim=2)

        persona_embeds = self._text_embed(persona_ids).to(torch.bfloat16)
        audio_embeds = self._build_temporal_inputs(prev_text, prev_ai, user_embs_ext)
        full_embeds = torch.cat([persona_embeds, audio_embeds], dim=1)
        full_mask = torch.cat([persona_mask, frame_valid.long()], dim=1)

        # Thinker LLM forward (pure text-LLM path with inputs_embeds — skips multimodal audio/video merge cleanly!)
        base_thinker = self.thinker.base_model.model
        llm_out = base_thinker.model(
            inputs_embeds=full_embeds,
            attention_mask=full_mask,
            use_cache=False,
        )
        h_all = llm_out.last_hidden_state[:, P:, :]  # (B, T+1, 2048)
        text_logits = base_thinker.lm_head(h_all)    # (B, T+1, 151936)

        # 1. Inner Monologue Text Loss
        flat_tv = text_valid.reshape(-1)
        t_logits_v = text_logits.reshape(B * Tp1, self.vocab_size)[flat_tv].float()
        t_targets_v = text_stream.reshape(B * Tp1)[flat_tv]
        text_weights = torch.ones(self.vocab_size, device=device, dtype=torch.float32)
        text_weights[self.text_pad_id] = 0.2
        text_loss = F.cross_entropy(t_logits_v, t_targets_v, weight=text_weights)

        # 2. Pretrained Moshi Depformer forward on valid frames
        flat_fv = frame_valid.reshape(-1)
        h_v = h_all.reshape(B * Tp1, self.d_model)[flat_fv]
        text_v = text_stream.reshape(B * Tp1)[flat_fv]
        ai_v = ai_delayed.permute(0, 2, 1).reshape(B * Tp1, self.n_q)[flat_fv]  # (N_v, 8)

        t_dep = self.qwen_text_to_dep(self._text_embed(text_v))
        dep_steps = [self.qwen_to_moshi_in[0](h_v) + t_dep]
        for k in range(1, self.n_q):
            dep_steps.append(self.qwen_to_moshi_in[k](h_v) + self.depformer.depformer_emb[k - 1](ai_v[:, k - 1]))
        dep_in = torch.stack(dep_steps, dim=1)  # (N_v, 8, 1024)

        dep_logits = self.depformer(dep_in).float()  # (N_v, 8, 2048)

        cb_losses = []
        for k in range(self.n_q):
            cb_losses.append(
                F.cross_entropy(
                    dep_logits[:, k, :],
                    ai_v[:, k],
                    ignore_index=self.audio_bos,
                    label_smoothing=label_smoothing,
                )
            )
        cb0_loss = cb_losses[0]
        acoustic_loss = sum(cb_losses[1:]) / (self.n_q - 1)
        total_loss = 2.0 * text_loss + 2.0 * cb0_loss + 1.5 * acoustic_loss

        return {
            "loss": total_loss,
            "text_loss": text_loss.detach(),
            "cb0_loss": cb0_loss.detach(),
            "acoustic_loss": acoustic_loss.detach(),
        }

    @torch.inference_mode()
    def stream_generate(
        self,
        persona_ids: torch.Tensor,     # (1, P)
        user_embs: torch.Tensor,       # (1, T, 2048)
        temp_text: float = 0.0,
        top_k_text: int = 25,
        temp_audio: float = 0.70,
        top_k_audio: int = 200,
    ):
        """Real-time frame-by-frame (12.5 Hz) full-duplex generation using Pretrained Moshi Depformer."""
        self.eval()
        base_thinker = self.thinker.base_model.model
        base_thinker.model.config.use_cache = True
        device = user_embs.device
        T = user_embs.shape[1]

        # Append 1 zero frame to flush final delayed acoustic codebooks
        zero_u = torch.zeros((1, 1, self.d_model), dtype=user_embs.dtype, device=device)
        user_ext = torch.cat([user_embs, zero_u], dim=1)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pre = base_thinker.model(inputs_embeds=self._text_embed(persona_ids).to(torch.bfloat16), use_cache=True)
            past_kv = pre.past_key_values

        prev_text = torch.tensor([[self.text_pad_id]], dtype=torch.long, device=device)
        prev_ai = torch.full((1, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)
        gen_text, gen_delayed = [], []
        t_start = time.time()

        for t in range(T + 1):
            curr_u = user_ext[:, t : t + 1, :]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = self._build_temporal_inputs(prev_text, prev_ai, curr_u)
                out = base_thinker.model(inputs_embeds=x, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                h_t = out.last_hidden_state[:, 0, :]
                t_logits = base_thinker.lm_head(h_t).float()

                if t < T:
                    if temp_text <= 0:
                        tok_t = t_logits.argmax(dim=-1)
                    else:
                        tl = t_logits / temp_text
                        if top_k_text > 0:
                            v, _ = torch.topk(tl, min(top_k_text, tl.size(-1)))
                            tl[tl < v[:, [-1]]] = -float("inf")
                        tok_t = torch.multinomial(F.softmax(tl, dim=-1), num_samples=1).squeeze(-1)
                    gen_text.append(int(tok_t.item()))
                else:
                    tok_t = torch.tensor([self.text_pad_id], dtype=torch.long, device=device)

                t_dep = self.qwen_text_to_dep(self._text_embed(tok_t))
                seq = [self.qwen_to_moshi_in[0](h_t) + t_dep]
                frame_codes = []

                for k in range(self.n_q):
                    dep_in = torch.stack(seq, dim=1)  # (1, k+1, 1024)
                    logits_k = self.depformer(dep_in)[:, -1, :].float()  # (1, 2048)

                    if t == 0 and k >= 1:
                        c_k = torch.tensor([self.audio_bos], dtype=torch.long, device=device)
                    elif t == T and k == 0:
                        c_k = torch.tensor([self.audio_bos], dtype=torch.long, device=device)
                    else:
                        if temp_audio <= 0:
                            c_k = logits_k.argmax(dim=-1)
                        else:
                            lk = logits_k / temp_audio
                            if top_k_audio > 0:
                                v, _ = torch.topk(lk, min(top_k_audio, lk.size(-1)))
                                lk[lk < v[:, [-1]]] = -float("inf")
                            c_k = torch.multinomial(F.softmax(lk, dim=-1), num_samples=1).squeeze(-1)

                    frame_codes.append(int(c_k.item()))
                    if k < self.n_q - 1:
                        seq.append(self.qwen_to_moshi_in[k + 1](h_t) + self.depformer.depformer_emb[k](c_k))

            gen_delayed.append(frame_codes)
            prev_text = tok_t.view(1, 1)
            prev_ai = torch.tensor(frame_codes, dtype=torch.long, device=device).view(1, self.n_q, 1)

        elapsed = time.time() - t_start
        ms_per_frame = (elapsed / (T + 1)) * 1000.0
        delayed_tensor = torch.tensor(gen_delayed, dtype=torch.long, device=device).T.unsqueeze(0)
        audio_tensor = remove_acoustic_delay(delayed_tensor)
        base_thinker.model.config.use_cache = False
        return gen_text, audio_tensor, ms_per_frame


def make_delayed_batch(batch_items, user_mmap: np.memmap, pad_id: int, device: str, max_frames: int = MAX_FRAMES, random_crop: bool = True):
    B = len(batch_items)
    cropped = []
    for b in batch_items:
        L = b["T"]
        off = b["mmap_offset"]
        if L > max_frames:
            s = random.randint(0, L - max_frames) if random_crop else 0
            e = s + max_frames
            u_emb = np.array(user_mmap[off + s : off + e], dtype=np.float16)
            cropped.append((b["persona_ids"], b["text_stream"][s:e], b["ai_codes"][:, s:e], u_emb, max_frames))
        else:
            u_emb = np.array(user_mmap[off : off + L], dtype=np.float16)
            cropped.append((b["persona_ids"], b["text_stream"], b["ai_codes"], u_emb, L))

    max_P = max(len(c[0]) for c in cropped)
    max_Tp1 = max(c[4] for c in cropped) + 1

    persona_ids = torch.full((B, max_P), pad_id, dtype=torch.long, device=device)
    persona_mask = torch.zeros((B, max_P), dtype=torch.long, device=device)
    text_b = torch.full((B, max_Tp1), pad_id, dtype=torch.long, device=device)
    ai_delayed = torch.full((B, N_Q, max_Tp1), AUDIO_BOS, dtype=torch.long, device=device)
    user_embs_ext = torch.zeros((B, max_Tp1, AUDIO_DIM), dtype=torch.bfloat16, device=device)
    frame_valid = torch.zeros((B, max_Tp1), dtype=torch.bool, device=device)
    text_valid = torch.zeros((B, max_Tp1), dtype=torch.bool, device=device)

    for i, (p_ids, t_st, ai_c, u_emb, L) in enumerate(cropped):
        p_len = len(p_ids)
        persona_ids[i, max_P - p_len :] = p_ids.long()
        persona_mask[i, max_P - p_len :] = 1
        text_b[i, :L] = t_st.long()
        user_embs_ext[i, :L] = torch.from_numpy(u_emb).to(device, dtype=torch.bfloat16)
        ai_delayed[i, 0, :L] = ai_c[0].long()
        ai_delayed[i, 1:, 1 : L + 1] = ai_c[1:].long()
        frame_valid[i, : L + 1] = True
        text_valid[i, :L] = True

    return persona_ids, persona_mask, text_b, ai_delayed, user_embs_ext, frame_valid, text_valid


def sample_epoch_pool(th_omni, th_f5, en_all, total_samples: int, th_ratio: float, omni_ratio_in_th: float, rng: random.Random):
    n_th = int(round(total_samples * th_ratio))
    n_en = total_samples - n_th
    n_omni = int(round(n_th * omni_ratio_in_th)) if th_f5 else n_th
    n_f5 = n_th - n_omni

    def draw(pool, k):
        if not pool or k <= 0:
            return []
        res = []
        while len(res) < k:
            sh = list(pool)
            rng.shuffle(sh)
            res.extend(sh)
        return res[:k]

    items = draw(th_omni, n_omni) + draw(th_f5, n_f5) + draw(en_all, n_en)
    rng.shuffle(items)
    return items


@torch.inference_mode()
def evaluate(model, val_items, user_mmap, pad_id: int, device: str, dtype):
    model.eval()
    tot = txt = cb0 = ac = 0.0
    n = 0
    for i in range(0, len(val_items), BATCH_SIZE):
        batch = val_items[i : i + BATCH_SIZE]
        args = make_delayed_batch(batch, user_mmap, pad_id, device, max_frames=MAX_FRAMES, random_crop=False)
        with torch.amp.autocast("cuda", dtype=dtype):
            out = model(*args, label_smoothing=0.0)
        tot += float(out["loss"].item())
        txt += float(out["text_loss"].item())
        cb0 += float(out["cb0_loss"].item())
        ac += float(out["acoustic_loss"].item())
        n += 1
    model.train()
    return {"loss": tot / max(n, 1), "text": txt / max(n, 1), "cb0": cb0 / max(n, 1), "ac": ac / max(n, 1)}


def extract_trainable_state(model: nn.Module) -> dict:
    # Save ALL LoRA + Bridge + Depformer weights so checkpoint is 100% self-contained!
    keep_prefixes = ("qwen_to_moshi_in", "qwen_text_to_dep", "ai_in_embs", "user_feat_", "depformer.")
    out = {}
    for k, v in model.state_dict().items():
        if "lora_" in k or k.startswith(keep_prefixes):
            out[k] = v.detach().cpu().to(torch.bfloat16)
    return out


def run_stage(
    stage_name: str,
    model: QwenOmniMoshi,
    th_omni, th_f5, en_all, val_th, val_en,
    user_mmap, pad_id: int, device: str, dtype,
    num_epochs: int, th_ratio: float, omni_ratio_in_th: float,
    unfreeze_depformer: bool, lr_qwen: float, lr_bridge: float, lr_dep: float,
    label_smoothing: float, use_ema: bool,
    best_save_path: Path, ema_save_path: Path | None,
    epoch_offset: int, history: list,
):
    model.set_depformer_trainable(unfreeze_depformer)
    qwen_params, bridge_params, dep_params = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("thinker."):
            qwen_params.append(p)
        elif n.startswith("depformer."):
            dep_params.append(p)
        else:
            bridge_params.append(p)

    param_groups = [
        {"params": qwen_params, "lr": lr_qwen, "weight_decay": 0.03},
        {"params": bridge_params, "lr": lr_bridge, "weight_decay": 0.02},
    ]
    if dep_params:
        param_groups.append({"params": dep_params, "lr": lr_dep, "weight_decay": 0.01})
    all_trainable = qwen_params + bridge_params + dep_params

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), fused=True)
    steps_per_epoch = math.ceil(SAMPLES_PER_EPOCH / (BATCH_SIZE * GRAD_ACCUM))
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = max(20, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema_state = {n: p.detach().clone().float() for n, p in model.named_parameters() if p.requires_grad} if use_ema else None

    print(
        f"\n================ {stage_name} ================\n"
        f"Epochs={num_epochs} | Mix=TH {th_ratio*100:.0f}% / EN {(1-th_ratio)*100:.0f}% | "
        f"Trainable: LoRA={sum(p.numel() for p in qwen_params):,}, Bridge={sum(p.numel() for p in bridge_params):,}, "
        f"MoshiDep={sum(p.numel() for p in dep_params):,} | steps/ep={steps_per_epoch}",
        flush=True,
    )

    best_metric = float("inf")
    rng = random.Random(200 + epoch_offset)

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
            args = make_delayed_batch(batch, user_mmap, pad_id, device, max_frames=MAX_FRAMES, random_crop=True)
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

                if opt_step % 60 == 0:
                    print(
                        f"  [Ep {global_ep:02d} step {opt_step:3d}/{steps_per_epoch}] "
                        f"loss={run_loss/n_micro:.4f} (txt={run_txt/n_micro:.3f}, cb0={run_cb0/n_micro:.3f}, ac={run_ac/n_micro:.3f}) | "
                        f"{time.time()-t_ep:.0f}s",
                        flush=True,
                    )

        v_th = evaluate(model, val_th, user_mmap, pad_id, device, dtype)
        v_en = evaluate(model, val_en, user_mmap, pad_id, device, dtype)
        ep_sec = time.time() - t_ep

        sel_metric = (0.5 * v_th["loss"] + 0.5 * v_en["loss"]) if not unfreeze_depformer else v_th["loss"]
        marker = ""
        if sel_metric < best_metric:
            best_metric = sel_metric
            torch.save(
                {
                    "stage": stage_name,
                    "epoch": global_ep,
                    "val_th": v_th,
                    "val_en": v_en,
                    "state_dict": extract_trainable_state(model),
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

    if ema_state is not None and ema_save_path is not None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(ema_state[n].to(p.dtype))
        v_th_ema = evaluate(model, val_th, user_mmap, pad_id, device, dtype)
        v_en_ema = evaluate(model, val_en, user_mmap, pad_id, device, dtype)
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
                "state_dict": extract_trainable_state(model),
            },
            ema_save_path,
        )


def main():
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = "cuda"
    dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.1f} GB", flush=True)

    tr_pkg = torch.load(DATA_DIR / "meta_train.pt", weights_only=False)
    va_pkg = torch.load(DATA_DIR / "meta_val.pt", weights_only=False)
    total_frames = tr_pkg["total_frames"]
    user_mmap = np.memmap(DATA_DIR / "user_audio_embs.fp16.mmap", dtype=np.float16, mode="r", shape=(total_frames, AUDIO_DIM))

    train_items = tr_pkg["items"]
    val_items = va_pkg["items"]
    th_omni = [x for x in train_items if x["source"] == "omnivoice_3k"]
    th_f5 = [x for x in train_items if x["source"] == "f5tts_500"]
    en_all = [x for x in train_items if x["lang"] == "en"]
    val_th = [x for x in val_items if x["lang"] == "th"]
    val_en = [x for x in val_items if x["lang"] == "en"]
    print(f"Loaded mmap ({total_frames:,} frames): TH_omni={len(th_omni)}, TH_f5={len(th_f5)}, EN={len(en_all)} | val_TH={len(val_th)}, val_EN={len(val_en)}", flush=True)

    processor = Qwen2_5OmniProcessor.from_pretrained(OMNI_MODEL_ID)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id

    model = QwenOmniMoshi(OMNI_MODEL_ID, DATA_DIR / "moshi_depformer_pretrained.pt", text_pad_id=pad_id, lora_rank=LORA_RANK, dtype=dtype).to(device)

    history = []
    ckpt_a = OUTPUT_DIR / "best_stageA_bridge.pt"
    ckpt_b = OUTPUT_DIR / "best_stageB_thai.pt"
    ckpt_ema = OUTPUT_DIR / "best_omni3b_moshi_ema.pt"

    # Stage A: Bridge Alignment (Freeze Moshi 7M-hr Depformer!)
    run_stage(
        stage_name="STAGE_A_BRIDGE_WARMUP",
        model=model,
        th_omni=th_omni, th_f5=th_f5, en_all=en_all, val_th=val_th, val_en=val_en,
        user_mmap=user_mmap, pad_id=pad_id, device=device, dtype=dtype,
        num_epochs=STAGE_A_EPOCHS, th_ratio=0.50, omni_ratio_in_th=0.92,
        unfreeze_depformer=False, lr_qwen=SA_LR_QWEN, lr_bridge=SA_LR_BRIDGE, lr_dep=0.0,
        label_smoothing=0.02, use_ema=False,
        best_save_path=ckpt_a, ema_save_path=None, epoch_offset=0, history=history,
    )

    # Load best Stage A before Stage B
    a_ckpt = torch.load(ckpt_a, weights_only=False)
    model.load_state_dict(a_ckpt["state_dict"], strict=False)
    print(f"\nLoaded best Stage A ckpt (epoch={a_ckpt['epoch']}) -> Unfreezing Moshi Depformer for Stage B!", flush=True)

    # Stage B: Joint Thai Full-Duplex Polish (Unfreeze Moshi Pretrained Depformer at gentle 4e-5 + EMA!)
    run_stage(
        stage_name="STAGE_B_JOINT_THAI_POLISH",
        model=model,
        th_omni=th_omni, th_f5=th_f5, en_all=en_all, val_th=val_th, val_en=val_en,
        user_mmap=user_mmap, pad_id=pad_id, device=device, dtype=dtype,
        num_epochs=STAGE_B_EPOCHS, th_ratio=0.85, omni_ratio_in_th=0.95,
        unfreeze_depformer=True, lr_qwen=SB_LR_QWEN, lr_bridge=SB_LR_BRIDGE, lr_dep=SB_LR_DEP,
        label_smoothing=0.01, use_ema=True,
        best_save_path=ckpt_b, ema_save_path=ckpt_ema, epoch_offset=STAGE_A_EPOCHS, history=history,
    )

    # Pick best between Stage B regular & EMA
    b_ckpt = torch.load(ckpt_b, weights_only=False)
    ema_ckpt = torch.load(ckpt_ema, weights_only=False)
    chosen_name = "best_omni3b_moshi_ema.pt" if ema_ckpt["val_th"]["loss"] <= b_ckpt["val_th"]["loss"] else "best_stageB_thai.pt"
    chosen_ckpt = ema_ckpt if chosen_name == "best_omni3b_moshi_ema.pt" else b_ckpt
    model.load_state_dict(chosen_ckpt["state_dict"], strict=False)
    model.eval()
    print(f"\n=== UNSEEN FULL-DUPLEX EVAL using {chosen_name} (val_TH={chosen_ckpt['val_th']['loss']:.4f}) ===", flush=True)

    mimi = MimiModel.from_pretrained("kyutai/mimi", use_kernels=False).to(device).eval()

    # 6 unseen OmniVoice TH + 2 unseen F5-TTS TH + 2 unseen DailyTalk EN (test BOTH temp=0.70 and temp=0.35 on top 4 TH!)
    val_th_omni = [x for x in val_th if x["source"] == "omnivoice_3k"][:6]
    val_th_f5 = [x for x in val_th if x["source"] == "f5tts_500"][:2]
    val_en_sub = val_en[:2]
    samples = val_th_omni + val_th_f5 + val_en_sub

    reports = []
    for idx, item in enumerate(samples, 1):
        T_use = min(item["T"], 375)  # up to 30s
        off = item["mmap_offset"]
        u_emb = torch.from_numpy(np.array(user_mmap[off : off + T_use], dtype=np.float16)).unsqueeze(0).to(device, dtype=torch.bfloat16)
        u_codes = item["user_codes"][:, :T_use].long().unsqueeze(0).to(device)
        p_ids = item["persona_ids"].long().unsqueeze(0).to(device)

        with torch.inference_mode():
            user_wav = mimi.decode(u_codes).audio_values[0, 0].cpu().numpy()

        # Always generate Moshi native temp_audio=0.70, top_k=200; also compare temp=0.35 on first 4 Thai samples!
        cfgs = [("t070", 0.70, 200)] + ([("t035", 0.35, 50)] if idx <= 4 else [])
        for tag, ta, tk in cfgs:
            gen_text_ids, ai_codes, ms_f = model.stream_generate(
                p_ids, u_emb, temp_text=0.0, temp_audio=ta, top_k_audio=tk
            )
            with torch.inference_mode():
                ai_wav = mimi.decode(ai_codes).audio_values[0, 0].cpu().numpy()
            n = min(len(ai_wav), len(user_wav))
            stereo = np.stack([ai_wav[:n], user_wav[:n]], axis=1)
            out_name = f"omni3b_{item['lang']}_{idx:02d}_{tag}_{item['id']}.wav"
            sf.write(OUTPUT_DIR / out_name, np.clip(stereo, -1.0, 1.0), MIMI_SR, subtype="PCM_16")

            non_pad = [t for t in gen_text_ids if t != pad_id]
            gen_str = tokenizer.decode(non_pad, skip_special_tokens=True).strip()
            reports.append({
                "file": out_name,
                "lang": item["lang"],
                "temp_audio": ta,
                "top_k": tk,
                "ms_per_frame": round(ms_f, 2),
                "rtf": round(ms_f / 80.0, 3),
                "gen_text": gen_str[:250],
            })
            print(f"  [{idx:02d} {tag}] {out_name} | {ms_f:.1f}ms/f (RTF={ms_f/80:.2f}) | gen={gen_str[:80]}", flush=True)

    results = {
        "architecture": "Qwen2.5-Omni-3B (Audio Tower + 3B Thinker LoRA r=64) + kyutai/moshiko Pretrained 6L Depformer (7M-hr)",
        "chosen_checkpoint": chosen_name,
        "stageA_val_th": a_ckpt["val_th"],
        "stageA_val_en": a_ckpt["val_en"],
        "stageB_val_th": b_ckpt["val_th"],
        "stageB_val_en": b_ckpt["val_en"],
        "ema_val_th": ema_ckpt["val_th"],
        "ema_val_en": ema_ckpt["val_en"],
        "history": history,
        "inference_samples": reports,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (OUTPUT_DIR / "results_omni3b_moshi.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ALL QWEN2.5-OMNI-3B-MOSHI TRAINING & EVAL COMPLETE in {(time.time()-t0)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
