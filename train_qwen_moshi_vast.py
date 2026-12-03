"""
Qwen2.5-1.5B-Instruct + kyutai/mimi — True Moshi-Style Full-Duplex Thai Speech-to-Speech.

Architecture (faithful to Kyutai Moshi):
  1. Mimi Neural Audio Codec (`kyutai/mimi`, 24 kHz, 12.5 Hz frame rate, 8 RVQ codebooks x 2048):
       - Channel 0 (Left)  -> AI audio codes   `ai_codes`   (8, T)
       - Channel 1 (Right) -> User audio codes `user_codes` (8, T)
  2. Inner Monologue Text Stream (`text_stream` at 12.5 Hz):
       - Native Qwen2.5 Thai text tokens aligned to SPEAKER_MAIN timestamps (+ TEXT_PAD on silent frames)
  3. Temporal Backbone (`Qwen/Qwen2.5-1.5B-Instruct` + LoRA):
       - At each 80ms frame t, sums embeddings of (text_{t-1}, ai_codes_{0..7, t-1}, user_codes_{0..7, t})
       - Predicts Inner Monologue `text_t` via Qwen's native `lm_head`
       - Outputs temporal hidden state `h_t` (dim=1536)
  4. Depth Transformer / Depformer (4-layer causal transformer, d=512, 8 heads):
       - Conditioned on `h_t` and `text_t`, autoregressively predicts all 8 Mimi codebooks `ai_codes_{0..7, t}`
       - Codebook 0 (semantic) gets higher loss weight (like Moshi's first_codebook_weight_multiplier)
  5. Streaming Full-Duplex Inference:
       - Feeds real User audio stream frame-by-frame (12.5 Hz with KV-cache)
       - Generates live Thai Inner Monologue + 8 Mimi codebooks -> decodes via `kyutai/mimi`
       - Saves Stereo WAV (Left = Model AI voice, Right = User voice) + metrics JSON.
"""

import json
import math
import os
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

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/qwen_moshi_run"))
DATASET_ZIP = Path(os.environ.get("DATASET_ZIP", "/workspace/thai_duplex_dataset.zip"))
DATASET_DIR = WORK_DIR / "thai_duplex_dataset"
OUTPUT_DIR = WORK_DIR / "outputs"
BASE_MODEL_ID = os.environ.get("BASE_MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "60"))
LR = float(os.environ.get("LR", "3e-4"))
N_Q = 8
CODEBOOK_SIZE = 2048
AUDIO_BOS = CODEBOOK_SIZE  # 2048
MIMI_SR = 24000
FRAME_RATE = 12.5


class QwenMoshi(nn.Module):
    """Moshi-style Dual-Stream Full-Duplex model using Qwen2.5-1.5B-Instruct as Temporal Backbone."""

    def __init__(self, base_model_id: str, text_pad_id: int, d_dep: int = 512, dep_layers: int = 4, dtype=torch.bfloat16):
        super().__init__()
        self.text_pad_id = text_pad_id
        self.n_q = N_Q
        self.codebook_size = CODEBOOK_SIZE
        self.audio_bos = AUDIO_BOS

        # 1. Temporal Backbone: Qwen2.5-1.5B-Instruct + LoRA
        base_qwen = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=dtype)
        base_qwen.config.use_cache = False
        lora_cfg = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.qwen = get_peft_model(base_qwen, lora_cfg)
        self.d_model = base_qwen.config.hidden_size
        self.vocab_size = base_qwen.config.vocab_size

        # 2. Multi-stream audio input embeddings for Temporal Backbone (AI + User, 8 codebooks each)
        self.ai_in_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, self.d_model) for _ in range(N_Q)])
        self.user_in_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, self.d_model) for _ in range(N_Q)])
        for emb in list(self.ai_in_embs) + list(self.user_in_embs):
            nn.init.normal_(emb.weight, std=0.02)
        self.audio_in_scale = 1.0 / math.sqrt(2 * N_Q)

        # 3. Depformer (Depth Transformer) for autoregressive RVQ prediction (k = 0 .. 7)
        self.d_dep = d_dep
        self.h_to_dep = nn.Linear(self.d_model, d_dep)
        self.text_to_dep = nn.Linear(self.d_model, d_dep)
        self.dep_ai_embs = nn.ModuleList([nn.Embedding(CODEBOOK_SIZE + 1, d_dep) for _ in range(N_Q - 1)])
        for emb in self.dep_ai_embs:
            nn.init.normal_(emb.weight, std=0.02)
        self.dep_pos_emb = nn.Parameter(torch.randn(1, N_Q, d_dep) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_dep,
            nhead=8,
            dim_feedforward=d_dep * 4,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.depformer = nn.TransformerEncoder(enc_layer, num_layers=dep_layers)
        self.dep_norm = nn.LayerNorm(d_dep)
        self.dep_heads = nn.ModuleList([nn.Linear(d_dep, CODEBOOK_SIZE) for _ in range(N_Q)])

        # Precompute causal mask for Depformer (8 x 8)
        mask = torch.triu(torch.ones(N_Q, N_Q, dtype=torch.bool), diagonal=1)
        self.register_buffer("dep_causal_mask", mask, persistent=False)

    def _text_embed(self, text_ids: torch.Tensor) -> torch.Tensor:
        return self.qwen.get_input_embeddings()(text_ids)

    def _build_temporal_inputs(
        self,
        prev_text: torch.Tensor,   # (B, T)
        prev_ai: torch.Tensor,     # (B, 8, T)
        curr_user: torch.Tensor,   # (B, 8, T)
    ) -> torch.Tensor:
        x = self._text_embed(prev_text)
        audio_sum = torch.zeros_like(x)
        for k in range(self.n_q):
            audio_sum = audio_sum + self.ai_in_embs[k](prev_ai[:, k, :])
            audio_sum = audio_sum + self.user_in_embs[k](curr_user[:, k, :])
        return (x + audio_sum * self.audio_in_scale).to(self.qwen.dtype)

    def forward(
        self,
        text_stream: torch.Tensor,  # (B, T) target inner monologue tokens
        ai_codes: torch.Tensor,     # (B, 8, T) target AI Mimi codes
        user_codes: torch.Tensor,   # (B, 8, T) live User Mimi codes
    ):
        B, T = text_stream.shape
        device = text_stream.device

        # Shift AI streams right by 1 frame (prepend PAD/BOS at t=0); User stream is live at frame t
        pad_t = torch.full((B, 1), self.text_pad_id, dtype=torch.long, device=device)
        prev_text = torch.cat([pad_t, text_stream[:, :-1]], dim=1)

        bos_a = torch.full((B, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)
        prev_ai = torch.cat([bos_a, ai_codes[:, :, :-1]], dim=2)

        x = self._build_temporal_inputs(prev_text, prev_ai, user_codes)

        # 1. Temporal Transformer forward
        out = self.qwen(inputs_embeds=x, use_cache=False, output_hidden_states=True)
        h = out.hidden_states[-1]       # (B, T, d_model)
        text_logits = out.logits        # (B, T, vocab_size)

        # 2. Inner Monologue Text Loss (downweight TEXT_PAD just like Moshi)
        text_weights = torch.ones(self.vocab_size, device=device, dtype=torch.float32)
        text_weights[self.text_pad_id] = 0.2
        text_loss = F.cross_entropy(
            text_logits.float().reshape(-1, self.vocab_size),
            text_stream.reshape(-1),
            weight=text_weights,
        )

        # 3. Depformer forward across all B*T frames in parallel
        N = B * T
        h_flat = self.h_to_dep(h.reshape(N, self.d_model))                  # (N, d_dep)
        t_flat = self.text_to_dep(self._text_embed(text_stream).reshape(N, self.d_model))

        dep_steps = [h_flat + t_flat]
        for k in range(self.n_q - 1):
            c_k = ai_codes[:, k, :].reshape(N)                              # (N,)
            dep_steps.append(h_flat + self.dep_ai_embs[k](c_k))

        dep_in = torch.stack(dep_steps, dim=1) + self.dep_pos_emb           # (N, 8, d_dep)
        dep_out = self.dep_norm(self.depformer(dep_in, mask=self.dep_causal_mask))

        # 4. Per-codebook RVQ Cross-Entropy Loss (upweight semantic codebook 0)
        cb_losses = []
        for k in range(self.n_q):
            logits_k = self.dep_heads[k](dep_out[:, k, :]).float()          # (N, 2048)
            target_k = ai_codes[:, k, :].reshape(N)
            cb_losses.append(F.cross_entropy(logits_k, target_k))

        cb0_loss = cb_losses[0]
        acoustic_loss = sum(cb_losses[1:]) / (self.n_q - 1)
        audio_loss = 3.0 * cb0_loss + acoustic_loss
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
        user_codes: torch.Tensor,   # (1, 8, T) incoming User Mimi codes
        temp_text: float = 0.0,
        temp_audio: float = 0.3,
        top_k_audio: int = 32,
    ):
        """Real-time frame-by-frame (12.5 Hz) full-duplex generation using KV-cache."""
        self.eval()
        self.qwen.config.use_cache = True
        device = user_codes.device
        T = user_codes.shape[2]

        prev_text = torch.tensor([[self.text_pad_id]], dtype=torch.long, device=device)
        prev_ai = torch.full((1, self.n_q, 1), self.audio_bos, dtype=torch.long, device=device)

        gen_text = []
        gen_audio = []
        past_kv = None
        t_start = time.time()

        for t in range(T):
            curr_user = user_codes[:, :, t : t + 1]                         # (1, 8, 1)
            x = self._build_temporal_inputs(prev_text, prev_ai, curr_user)  # (1, 1, d_model)

            out = self.qwen(
                inputs_embeds=x,
                past_key_values=past_kv,
                use_cache=True,
                output_hidden_states=True,
            )
            past_kv = out.past_key_values
            h_t = out.hidden_states[-1][:, 0, :]                            # (1, d_model)
            t_logits = out.logits[:, 0, :].float()                          # (1, vocab_size)

            # Sample or argmax Inner Monologue text token
            if temp_text <= 0:
                tok_t = t_logits.argmax(dim=-1)
            else:
                probs = F.softmax(t_logits / temp_text, dim=-1)
                tok_t = torch.multinomial(probs, num_samples=1).squeeze(-1)
            gen_text.append(int(tok_t.item()))

            # Autoregressively run Depformer for k = 0 .. 7
            h_dep = self.h_to_dep(h_t)                                      # (1, d_dep)
            t_dep = self.text_to_dep(self._text_embed(tok_t))               # (1, d_dep)
            seq = [h_dep + t_dep]
            frame_codes = []

            for k in range(self.n_q):
                dep_in = torch.stack(seq, dim=1) + self.dep_pos_emb[:, : k + 1, :]
                dep_out = self.dep_norm(self.depformer(dep_in, mask=self.dep_causal_mask[: k + 1, : k + 1]))
                logits_k = self.dep_heads[k](dep_out[:, -1, :]).float()     # (1, 2048)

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

            gen_audio.append(frame_codes)
            prev_text = tok_t.view(1, 1)
            prev_ai = torch.tensor(frame_codes, dtype=torch.long, device=device).view(1, self.n_q, 1)

        elapsed = time.time() - t_start
        ms_per_frame = (elapsed / T) * 1000.0
        audio_tensor = torch.tensor(gen_audio, dtype=torch.long, device=device).T.unsqueeze(0)  # (1, 8, T)
        return gen_text, audio_tensor, ms_per_frame


def build_aligned_dataset(dataset_dir: Path, mimi: MimiModel, tokenizer, device: str):
    """Encode all stereo Thai dialogues with kyutai/mimi + align Thai Inner Monologue at 12.5 Hz."""
    manifest = [json.loads(l) for l in (dataset_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    text_pad_id = tokenizer.pad_token_id
    items = []

    for row in manifest:
        wav_path = dataset_dir / row["path"]
        json_path = wav_path.with_suffix(".json")
        meta = json.loads(json_path.read_text(encoding="utf-8"))

        stereo, sr = sf.read(wav_path, dtype="float32")
        assert sr == MIMI_SR and stereo.ndim == 2

        left = torch.tensor(stereo[:, 0]).unsqueeze(0).unsqueeze(0).to(device)
        right = torch.tensor(stereo[:, 1]).unsqueeze(0).unsqueeze(0).to(device)
        with torch.inference_mode():
            ai_codes = mimi.encode(left, num_quantizers=N_Q).audio_codes[0].cpu()    # (8, T)
            user_codes = mimi.encode(right, num_quantizers=N_Q).audio_codes[0].cpu() # (8, T)

        T = min(ai_codes.shape[1], user_codes.shape[1])
        ai_codes = ai_codes[:, :T]
        user_codes = user_codes[:, :T]

        # Build 12.5 Hz Inner Monologue text stream for SPEAKER_MAIN
        text_stream = torch.full((T,), text_pad_id, dtype=torch.long)
        first_chunk = True
        for chunk_text, (s_sec, e_sec), spk in meta["alignments"]:
            if spk != "SPEAKER_MAIN":
                continue
            txt = chunk_text if first_chunk else (" " + chunk_text)
            first_chunk = False
            tok_ids = tokenizer.encode(txt, add_special_tokens=False)
            pos = max(0, int(round(s_sec * FRAME_RATE)))
            for tid in tok_ids:
                while pos < T and text_stream[pos] != text_pad_id:
                    pos += 1
                if pos >= T:
                    break
                text_stream[pos] = tid
                pos += 1

        n_text_toks = int((text_stream != text_pad_id).sum().item())
        items.append({
            "id": meta["id"],
            "wav_path": str(wav_path),
            "T": T,
            "duration": round(T / FRAME_RATE, 2),
            "n_text_toks": n_text_toks,
            "text_stream": text_stream,
            "ai_codes": ai_codes,
            "user_codes": user_codes,
        })
        print(f"  Encoded {meta['id']}: {T} frames ({T/FRAME_RATE:.1f}s) | {n_text_toks} Thai text tokens", flush=True)

    return items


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

    # 1. Unzip stereo Thai duplex dataset
    if not DATASET_DIR.exists():
        assert DATASET_ZIP.exists(), f"Missing {DATASET_ZIP}"
        with zipfile.ZipFile(DATASET_ZIP, "r") as zf:
            zf.extractall(WORK_DIR)

    # 2. Load Qwen tokenizer + kyutai/mimi codec
    print("Loading Qwen2.5 tokenizer & kyutai/mimi codec...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    mimi = MimiModel.from_pretrained("kyutai/mimi").eval().to(device)

    print("Encoding stereo Thai dialogues with kyutai/mimi (12.5 Hz, 8 codebooks)...", flush=True)
    items = build_aligned_dataset(DATASET_DIR, mimi, tokenizer, device)

    # 3. Build Qwen2.5-Moshi model
    print("Building Qwen2.5-1.5B + Moshi Depformer architecture...", flush=True)
    model = QwenMoshi(BASE_MODEL_ID, text_pad_id=tokenizer.pad_token_id, d_dep=512, dep_layers=4, dtype=dtype).to(device)
    # Keep trainable audio/depformer params in fp32 for rock-solid AdamW stability (autocast handles bf16 compute)
    for name, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable:,} / {total_params:,} ({100.0 * trainable / total_params:.2f}%)", flush=True)

    # 4. Training loop (batch_size=2 dialogues with length padding, gradient clipping, cosine LR)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(items) / 2)
    total_steps = NUM_EPOCHS * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=LR * 0.05)

    print(f"\n=== STARTING FULL-DUPLEX TRAINING ({NUM_EPOCHS} epochs, {total_steps} steps) ===", flush=True)
    t_train = time.time()
    model.train()
    rng = np.random.default_rng(42)
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        perm = rng.permutation(len(items))
        ep_loss = ep_txt = ep_cb0 = ep_ac = 0.0
        n_batches = 0

        for i in range(0, len(items), 2):
            batch = [items[j] for j in perm[i : i + 2]]
            max_T = max(b["T"] for b in batch)
            B = len(batch)

            text_b = torch.full((B, max_T), tokenizer.pad_token_id, dtype=torch.long, device=device)
            ai_b = torch.zeros((B, N_Q, max_T), dtype=torch.long, device=device)
            user_b = torch.zeros((B, N_Q, max_T), dtype=torch.long, device=device)
            for bi, b in enumerate(batch):
                L = b["T"]
                text_b[bi, :L] = b["text_stream"]
                ai_b[bi, :, :L] = b["ai_codes"]
                user_b[bi, :, :L] = b["user_codes"]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                out = model(text_b, ai_b, user_b)
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            ep_txt += float(out["text_loss"].item())
            ep_cb0 += float(out["cb0_loss"].item())
            ep_ac += float(out["acoustic_loss"].item())
            n_batches += 1

        ep_loss /= n_batches
        ep_txt /= n_batches
        ep_cb0 /= n_batches
        ep_ac /= n_batches
        history.append({"epoch": epoch, "loss": round(ep_loss, 4), "text": round(ep_txt, 4), "cb0": round(ep_cb0, 4), "ac": round(ep_ac, 4)})
        if epoch == 1 or epoch % 5 == 0 or epoch == NUM_EPOCHS:
            print(
                f"Epoch [{epoch:02d}/{NUM_EPOCHS:02d}] | total={ep_loss:.4f} | text={ep_txt:.4f} | cb0={ep_cb0:.4f} | ac(1-7)={ep_ac:.4f} | lr={scheduler.get_last_lr()[0]:.2e}",
                flush=True,
            )

    train_sec = time.time() - t_train
    print(f"Training completed in {train_sec:.1f}s!", flush=True)

    # Save lightweight checkpoint (LoRA + audio embeddings + Depformer)
    ckpt = {
        "base_model_id": BASE_MODEL_ID,
        "text_pad_id": tokenizer.pad_token_id,
        "trainable_state_dict": {k: v.cpu().to(torch.bfloat16) for k, v in model.state_dict().items() if any(k == n for n, p in model.named_parameters() if p.requires_grad)},
    }
    torch.save(ckpt, OUTPUT_DIR / "qwen_moshi_thai_ckpt.pt")

    # 5. Live Full-Duplex Streaming Inference Test on 2 dialogues
    print("\n=== RUNNING STREAMING FULL-DUPLEX INFERENCE TESTS (12.5 Hz) ===", flush=True)
    test_results = []
    for test_idx in [0, 4]:  # dialogue_001 (Cafe) & dialogue_005 (AI Tutor Full-Duplex)
        item = items[test_idx]
        u_codes = item["user_codes"].unsqueeze(0).to(device)  # (1, 8, T)
        with torch.amp.autocast("cuda", dtype=dtype):
            gen_text_ids, gen_ai_codes, ms_per_frame = model.stream_generate(
                u_codes, temp_text=0.0, temp_audio=0.25, top_k_audio=32
            )

        # Decode Inner Monologue Thai text (strip PAD tokens)
        non_pad_ids = [tid for tid in gen_text_ids if tid != tokenizer.pad_token_id]
        gen_thai_text = tokenizer.decode(non_pad_ids, skip_special_tokens=True).strip()
        gt_non_pad = [int(tid) for tid in item["text_stream"].tolist() if tid != tokenizer.pad_token_id]
        gt_thai_text = tokenizer.decode(gt_non_pad, skip_special_tokens=True).strip()

        # Decode generated AI Mimi codes -> 24 kHz waveform
        with torch.inference_mode():
            ai_wav = mimi.decode(gen_ai_codes).audio_values[0, 0].cpu().numpy()

        # Load original User right channel to build a live Full-Duplex Stereo WAV (Left=Model AI, Right=Original User)
        orig_stereo, _ = sf.read(item["wav_path"], dtype="float32")
        user_wav = orig_stereo[:, 1]
        L = min(len(ai_wav), len(user_wav))
        ai_wav_norm = ai_wav[:L] / (np.max(np.abs(ai_wav[:L])) + 1e-6) * 0.85
        duplex_stereo = np.stack([ai_wav_norm, user_wav[:L]], axis=1)

        out_duplex = OUTPUT_DIR / f"duplex_{item['id']}.wav"
        out_ai = OUTPUT_DIR / f"ai_only_{item['id']}.wav"
        sf.write(out_duplex, duplex_stereo, MIMI_SR, subtype="PCM_16")
        sf.write(out_ai, ai_wav_norm, MIMI_SR, subtype="PCM_16")

        rtf = ms_per_frame / 80.0  # 1 frame = 80 ms -> RTF < 1.0 means faster than real-time!
        rec = {
            "id": item["id"],
            "frames": item["T"],
            "duration_sec": round(L / MIMI_SR, 2),
            "ms_per_80ms_frame": round(ms_per_frame, 1),
            "rtf": round(rtf, 3),
            "gt_inner_monologue": gt_thai_text,
            "pred_inner_monologue": gen_thai_text,
            "duplex_wav": out_duplex.name,
            "ai_only_wav": out_ai.name,
        }
        test_results.append(rec)
        print(f"\n[{item['id']}] {rec['duration_sec']}s | speed={rec['ms_per_80ms_frame']} ms/frame (RTF={rec['rtf']})", flush=True)
        print(f"  GT Inner Monologue  : {gt_thai_text[:120]}...", flush=True)
        print(f"  PRED Inner Monologue: {gen_thai_text[:120]}...", flush=True)

    summary = {
        "architecture": "Qwen2.5-1.5B-Instruct (LoRA Temporal) + 4-layer Moshi Depformer + kyutai/mimi (12.5Hz RVQ-8)",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "trainable_params": trainable,
        "total_params": total_params,
        "epochs": NUM_EPOCHS,
        "train_runtime_sec": round(train_sec, 1),
        "initial_loss": history[0],
        "final_loss": history[-1],
        "tests": test_results,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (OUTPUT_DIR / "results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {summary['total_elapsed_sec']}s! Saved outputs to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
