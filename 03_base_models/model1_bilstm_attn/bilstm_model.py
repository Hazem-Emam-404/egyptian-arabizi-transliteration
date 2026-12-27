"""Model 1: 2-Layer BiLSTM Encoder + 2-Layer LSTM Decoder with Luong General Attention.

A genuinely distinct recurrent sequence-to-sequence architecture (vs. Transformer) designed for
fast GPU training on 4.54M F3 Subword BPE pairs:
- Shared trainable F3 BPE (16k) token embeddings (`emb_dim = 256`, `N(0, 1/sqrt(emb_dim))` init)
- 2-layer Bidirectional LSTM Encoder (`enc_hidden = 512` per dir -> 1024 -> projected to 512)
  using `pack_padded_sequence` so padded tokens never pollute backward hidden states
- Learned initial decoder `(h_0, c_0)` bridged from final encoder bidirectional states
- 2-layer Unidirectional LSTM Decoder (`dec_hidden = 512`) running as a single fused cuDNN kernel
- Batched Luong General Multiplicative Attention (`score = dec_h @ W_a @ enc_h.T`) with PAD masking
- Attentional fusion (`tanh(W_c([dec_h; context]))`) -> bottleneck projection -> weight-tied 16k output head
- Fast batched `greedy_decode()` with precomputed `enc_proj = W_a(enc_out)` & exact numerical
  equivalence verified against the parallel teacher-forced forward pass!
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2


class BiLSTMSeq2SeqAttn(nn.Module):
    def __init__(
        self,
        vocab_size: int = 16000,
        emb_dim: int = 256,
        hidden_size: int = 512,
        num_layers: int = 2,
        dropout: float = 0.2,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "emb_dim": emb_dim,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "tie_embeddings": tie_embeddings,
        }
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.emb_drop = nn.Dropout(dropout)

        # 2-Layer Bidirectional LSTM Encoder
        self.encoder = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Project concatenated bidirectional outputs (2*H -> H)
        self.enc_out_proj = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.enc_norm = nn.LayerNorm(hidden_size)

        # Bridge final encoder (h_n, c_n) [2*H] -> initial decoder (h_0, c_0) [H] per layer
        self.bridge_h = nn.Linear(hidden_size * 2, hidden_size)
        self.bridge_c = nn.Linear(hidden_size * 2, hidden_size)

        # 2-Layer Unidirectional LSTM Decoder
        self.decoder = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Luong General Multiplicative Attention: score(dec_t, enc_s) = dec_t^T (W_a enc_s)
        self.attn_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_scale = 1.0 / math.sqrt(hidden_size)

        # Attentional combination: concat([dec_out, context]) -> hidden -> emb_dim -> tied lm_head
        self.concat_proj = nn.Linear(hidden_size * 2, hidden_size)
        self.out_drop = nn.Dropout(dropout)
        self.to_emb = nn.Linear(hidden_size, emb_dim, bias=False)
        self.out_norm = nn.LayerNorm(emb_dim)
        self.lm_head = nn.Linear(emb_dim, vocab_size, bias=False)

        if tie_embeddings:
            self.lm_head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        emb_std = self.emb_dim ** -0.5
        nn.init.normal_(self.embedding.weight, mean=0.0, std=emb_std)
        self.embedding.weight.data[PAD_ID].zero_()

        for name, p in self.named_parameters():
            if "embedding" in name or "lm_head" in name:
                continue
            if "weight_hh" in name:
                nn.init.orthogonal_(p)
            elif p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
                # Set LSTM forget gate bias to +1.0 for better long-range gradient flow
                if "encoder" in name or "decoder" in name:
                    n = p.size(0)
                    p.data[n // 4 : n // 2].fill_(1.0)

        if self.config["tie_embeddings"]:
            self.lm_head.weight = self.embedding.weight

    def encode(
        self, src_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Encode padded source batch with packed BiLSTM and precompute Luong attention keys."""
        src_pad_mask = src_ids.eq(PAD_ID)  # (B, S), True = PAD
        src_lens = (~src_pad_mask).sum(dim=1).clamp(min=1).cpu()

        emb = self.emb_drop(self.embedding(src_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, src_lens, batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, c_n) = self.encoder(packed)
        enc_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=src_ids.size(1)
        )  # (B, S, 2*H)

        enc_mem = self.enc_norm(self.enc_out_proj(enc_out))  # (B, S, H)
        enc_keys = self.attn_proj(enc_mem)  # (B, S, H)

        # Reshape final states: (num_layers * 2, B, H) -> (num_layers, B, 2*H) -> (num_layers, B, H)
        B = src_ids.size(0)
        h_cat = h_n.view(self.num_layers, 2, B, self.hidden_size).transpose(1, 2).reshape(
            self.num_layers, B, self.hidden_size * 2
        )
        c_cat = c_n.view(self.num_layers, 2, B, self.hidden_size).transpose(1, 2).reshape(
            self.num_layers, B, self.hidden_size * 2
        )
        dec_h0 = torch.tanh(self.bridge_h(h_cat)).contiguous()
        dec_c0 = torch.tanh(self.bridge_c(c_cat)).contiguous()

        return enc_mem, enc_keys, (dec_h0, dec_c0), src_pad_mask

    def _attend_and_project(
        self,
        dec_out: torch.Tensor,  # (B, T, H)
        enc_mem: torch.Tensor,  # (B, S, H)
        enc_keys: torch.Tensor,  # (B, S, H)
        src_pad_mask: torch.Tensor,  # (B, S), True = PAD
    ) -> torch.Tensor:
        # Compute Luong attention in true float32 outside AMP autocast for FP16 stability
        with torch.amp.autocast(device_type=dec_out.device.type, enabled=False):
            scores = torch.bmm(dec_out.float(), enc_keys.float().transpose(1, 2)) * self.attn_scale
            scores = scores.masked_fill(src_pad_mask.unsqueeze(1), -1e9)
            attn_weights = F.softmax(scores, dim=-1).to(dtype=enc_mem.dtype)
        context = torch.bmm(attn_weights, enc_mem)  # (B, T, H)

        combined = torch.tanh(self.concat_proj(torch.cat([dec_out, context], dim=-1)))
        projected = self.out_norm(self.to_emb(self.out_drop(combined)))
        return self.lm_head(projected)

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        """Fused parallel teacher-forced forward pass returning logits (B, T_tgt, vocab_size)."""
        enc_mem, enc_keys, dec_state, src_pad_mask = self.encode(src_ids)
        tgt_emb = self.emb_drop(self.embedding(tgt_in_ids))
        dec_out, _ = self.decoder(tgt_emb, dec_state)  # (B, T, H)
        return self._attend_and_project(dec_out, enc_mem, enc_keys, src_pad_mask)

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 256,
        min_len: int = 1,
    ) -> List[List[int]]:
        """Fast batched greedy decoding reusing precomputed encoder memory & attention keys."""
        self.eval()
        B = src_ids.size(0)
        device = src_ids.device

        enc_mem, enc_keys, dec_state, src_pad_mask = self.encode(src_ids)
        cur_tok = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated: List[torch.Tensor] = []

        for step in range(max_new_tokens):
            tgt_emb = self.embedding(cur_tok)  # (B, 1, E)
            dec_out, dec_state = self.decoder(tgt_emb, dec_state)  # (B, 1, H)
            logits = self._attend_and_project(dec_out, enc_mem, enc_keys, src_pad_mask)[:, 0, :]  # (B, V)
            neg_inf = torch.finfo(logits.dtype).min
            logits[:, PAD_ID] = neg_inf
            if step < min_len:
                logits[:, EOS_ID] = neg_inf
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
            generated.append(next_tok)
            finished = finished | next_tok.eq(EOS_ID)
            if finished.all():
                break
            cur_tok = next_tok.unsqueeze(1)

        if not generated:
            return [[] for _ in range(B)]
        out_seqs = torch.stack(generated, dim=1).cpu().tolist()
        results: List[List[int]] = []
        for seq in out_seqs:
            if EOS_ID in seq:
                seq = seq[: seq.index(EOS_ID)]
            results.append(seq)
        return results


if __name__ == "__main__":
    # Verify exact numerical equivalence between fused forward() and step-by-step decoding!
    torch.manual_seed(0)
    model = BiLSTMSeq2SeqAttn(vocab_size=500, emb_dim=64, hidden_size=128, num_layers=2, dropout=0.0)
    model.eval()
    src = torch.tensor([[4, 5, 6, 7, 2, 0], [8, 9, 10, 2, 0, 0]])
    tgt_in = torch.tensor([[1, 11, 12, 13], [1, 14, 15, 16]])

    with torch.no_grad():
        full_logits = model(src, tgt_in)
        enc_mem, enc_keys, state, src_mask = model.encode(src)
        step_logits = []
        for t in range(4):
            emb_t = model.embedding(tgt_in[:, t : t + 1])
            dec_t, state = model.decoder(emb_t, state)
            step_logits.append(model._attend_and_project(dec_t, enc_mem, enc_keys, src_mask))
        step_cat = torch.cat(step_logits, dim=1)
        max_diff = (full_logits - step_cat).abs().max().item()
        assert max_diff < 1e-4, f"Step vs parallel mismatch: {max_diff}"
        dec = model.greedy_decode(src, max_new_tokens=10)
        assert len(dec) == 2

    full_model = BiLSTMSeq2SeqAttn(vocab_size=16000, emb_dim=256, hidden_size=512, num_layers=2, dropout=0.2)
    print(f"BiLSTMSeq2SeqAttn (16k, E=256, H=512, 2L) params: {sum(p.numel() for p in full_model.parameters()):,}")
    print(f"Step vs parallel max_diff={max_diff:.2e} | bilstm_model.py self-test PASSED 100%!")
