"""Model 3: Conformer Seq2Seq (6L Macaron Conformer Encoder + 6L Transformer Decoder, d=512, 8h)
with Fast Batched KV-Cached Greedy & Beam Search (`beam_size=4`, length penalty).

Each Conformer Encoder layer combines:
  1. Half-step Macaron Feed-Forward (0.5 * FFN1)
  2. Multi-Head Self-Attention (MHSA, SDPA-accelerated)
  3. Convolution Module: LayerNorm -> Pointwise(2*D) -> GLU -> Pad-Masked DepthwiseConv1d(k=7)
     -> LayerNorm -> SiLU -> Pointwise(D) -> Dropout (captures local Arabizi phoneme context!)
  4. Half-step Macaron Feed-Forward (0.5 * FFN2) + Final LayerNorm
"""

import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_M2_DIR = _HERE.parent / "model2_transformer_large"
if not (_HERE / "transformer_large_model.py").exists() and _M2_DIR.exists() and str(_M2_DIR) not in sys.path:
    sys.path.insert(0, str(_M2_DIR))

from transformer_large_model import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    MultiHeadAttention,
    PreLNDecoderLayer,
    SinusoidalPositionalEncoding,
)


class ConformerConvModule(nn.Module):
    """Pad-masked Conformer Convolution Module (uses LayerNorm for variable-length text)."""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.1):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd for symmetric padding"
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, d_model * 2)
        self.dw_conv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.post_norm = nn.LayerNorm(d_model)
        self.act = nn.SiLU()
        self.pw_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, src_pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, D)
        h = self.norm(x)
        h = F.glu(self.pw_in(h), dim=-1)  # (B, T, D)
        if src_pad_mask is not None:
            valid = (~src_pad_mask).unsqueeze(-1).to(dtype=h.dtype)
            h = h * valid
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)  # (B, T, D)
        h = self.act(self.post_norm(h))
        h = self.dropout(self.pw_out(h))
        if src_pad_mask is not None:
            h = h * (~src_pad_mask).unsqueeze(-1).to(dtype=h.dtype)
        return h


class ConformerEncoderLayer(nn.Module):
    """Macaron-style Conformer Encoder Block (FFN/2 -> MHSA -> Conv -> FFN/2 -> LN)."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        d_ff: int,
        conv_kernel: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_module = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))
        attn_out, _ = self.self_attn(self.attn_norm(x), key_padding_mask=src_key_padding_mask, is_causal=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.conv_module(x, src_pad_mask=src_key_padding_mask)
        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x)


class ConformerSeq2Seq(nn.Module):
    """6L Conformer Encoder + 6L Transformer Decoder (d=512) with KV-cached Greedy & Beam Search."""

    def __init__(
        self,
        vocab_size: int = 16000,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        d_ff: int = 2048,
        conv_kernel: int = 7,
        dropout: float = 0.1,
        max_len: int = 1024,
    ):
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "nhead": nhead,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "d_ff": d_ff,
            "conv_kernel": conv_kernel,
            "dropout": dropout,
            "max_len": max_len,
        }
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.emb_scale = math.sqrt(d_model)

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.emb_drop = nn.Dropout(dropout)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)

        self.encoder_layers = nn.ModuleList(
            [
                ConformerEncoderLayer(d_model, nhead, d_ff, conv_kernel=conv_kernel, dropout=dropout)
                for _ in range(num_encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(d_model)

        self.decoder_layers = nn.ModuleList(
            [PreLNDecoderLayer(d_model, nhead, d_ff, dropout) for _ in range(num_decoder_layers)]
        )
        self.decoder_norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        emb_std = self.d_model ** -0.5
        nn.init.normal_(self.embedding.weight, mean=0.0, std=emb_std)
        self.embedding.weight.data[PAD_ID].zero_()
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.lm_head.weight = self.embedding.weight

    def _embed(self, ids: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return self.emb_drop(self.pos_enc(self.embedding(ids) * self.emb_scale, offset=offset))

    def encode(self, src_ids: torch.Tensor, src_pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if src_pad_mask is None:
            src_pad_mask = src_ids.eq(PAD_ID)
        x = self._embed(src_ids, offset=0)
        for layer in self.encoder_layers:
            x = layer(x, src_key_padding_mask=src_pad_mask)
        return self.encoder_norm(x)

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        src_pad_mask = src_ids.eq(PAD_ID)
        memory = self.encode(src_ids, src_pad_mask=src_pad_mask)
        y = self._embed(tgt_in_ids, offset=0)
        for layer in self.decoder_layers:
            y, _, _ = layer(y, memory, src_key_padding_mask=src_pad_mask, use_cache=False)
        return self.lm_head(self.decoder_norm(y))

    @torch.no_grad()
    def greedy_decode(self, src_ids: torch.Tensor, max_new_tokens: int = 256, min_len: int = 1) -> List[List[int]]:
        self.eval()
        B = src_ids.size(0)
        device = src_ids.device
        src_pad_mask = src_ids.eq(PAD_ID)
        memory = self.encode(src_ids, src_pad_mask=src_pad_mask)

        cur = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated: List[torch.Tensor] = []

        p_self: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.decoder_layers)
        p_cross: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.decoder_layers)

        for step in range(max_new_tokens):
            y = self._embed(cur, offset=step)
            for li, layer in enumerate(self.decoder_layers):
                y, p_self[li], p_cross[li] = layer(
                    y, memory, src_key_padding_mask=src_pad_mask,
                    past_self_kv=p_self[li], past_cross_kv=p_cross[li], use_cache=True,
                )
            logits = self.lm_head(self.decoder_norm(y[:, -1, :])).float()
            logits[:, PAD_ID] = -1e9
            if step < min_len:
                logits[:, EOS_ID] = -1e9
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, EOS_ID), nxt)
            generated.append(nxt)
            finished = finished | nxt.eq(EOS_ID)
            if finished.all():
                break
            cur = nxt.unsqueeze(1)

        if not generated:
            return [[] for _ in range(B)]
        out = torch.stack(generated, dim=1).cpu().tolist()
        return [seq[: seq.index(EOS_ID)] if EOS_ID in seq else seq for seq in out]

    @torch.no_grad()
    def beam_search_decode(
        self,
        src_ids: torch.Tensor,
        beam_size: int = 4,
        max_new_tokens: int = 256,
        length_penalty: float = 0.6,
        min_len: int = 1,
    ) -> List[List[int]]:
        if beam_size <= 1:
            return self.greedy_decode(src_ids, max_new_tokens=max_new_tokens, min_len=min_len)

        self.eval()
        B = src_ids.size(0)
        K = beam_size
        V = self.vocab_size
        device = src_ids.device

        src_pad_mask = src_ids.eq(PAD_ID)
        memory = self.encode(src_ids, src_pad_mask=src_pad_mask)
        mem_exp = memory.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, memory.size(1), self.d_model)
        mask_exp = src_pad_mask.unsqueeze(1).expand(B, K, -1).reshape(B * K, src_pad_mask.size(1))

        p_cross = [layer.cross_attn.project_kv(mem_exp) for layer in self.decoder_layers]
        p_self: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.decoder_layers)

        beam_scores = torch.full((B, K), -1e9, dtype=torch.float32, device=device)
        beam_scores[:, 0] = 0.0
        beam_seqs = torch.full((B, K, 1), BOS_ID, dtype=torch.long, device=device)
        beam_finished = torch.zeros((B, K), dtype=torch.bool, device=device)
        beam_lens = torch.zeros((B, K), dtype=torch.float32, device=device)
        cur_tokens = torch.full((B * K, 1), BOS_ID, dtype=torch.long, device=device)

        for step in range(max_new_tokens):
            y = self._embed(cur_tokens, offset=step)
            for li, layer in enumerate(self.decoder_layers):
                y, p_self[li], _ = layer(
                    y, mem_exp, src_key_padding_mask=mask_exp,
                    past_self_kv=p_self[li], past_cross_kv=p_cross[li], use_cache=True,
                )
            logits = self.lm_head(self.decoder_norm(y[:, -1, :])).float()
            logits[:, PAD_ID] = -1e9
            if step < min_len:
                logits[:, EOS_ID] = -1e9
            log_probs = F.log_softmax(logits, dim=-1).view(B, K, V)

            if beam_finished.any():
                fin_lp = torch.full((V,), -1e9, dtype=torch.float32, device=device)
                fin_lp[EOS_ID] = 0.0
                log_probs = torch.where(beam_finished.unsqueeze(-1), fin_lp.view(1, 1, V), log_probs)

            cand_scores = (beam_scores.unsqueeze(-1) + log_probs).view(B, K * V)
            top_scores, top_indices = torch.topk(cand_scores, k=K, dim=-1)

            parent_beam = top_indices // V
            next_token = top_indices % V

            batch_base = (torch.arange(B, device=device) * K).unsqueeze(1)
            flat_gather = (batch_base + parent_beam).reshape(B * K)

            for li in range(len(self.decoder_layers)):
                pk, pv = p_self[li]
                p_self[li] = (pk.index_select(0, flat_gather), pv.index_select(0, flat_gather))

            prev_seqs = beam_seqs.view(B * K, -1).index_select(0, flat_gather).view(B, K, -1)
            beam_seqs = torch.cat([prev_seqs, next_token.unsqueeze(-1)], dim=-1)
            prev_fin = beam_finished.view(B * K).index_select(0, flat_gather).view(B, K)
            prev_lens = beam_lens.view(B * K).index_select(0, flat_gather).view(B, K)

            beam_lens = prev_lens + (~prev_fin).float()
            beam_finished = prev_fin | next_token.eq(EOS_ID)
            beam_scores = top_scores
            cur_tokens = next_token.reshape(B * K, 1)

            if beam_finished.all():
                break

        lp_norm = ((5.0 + beam_lens.clamp(min=1.0)) / 6.0) ** length_penalty
        best_beam = (beam_scores / lp_norm).argmax(dim=-1)

        results: List[List[int]] = []
        for b in range(B):
            seq = beam_seqs[b, best_beam[b], 1:].cpu().tolist()
            if EOS_ID in seq:
                seq = seq[: seq.index(EOS_ID)]
            results.append(seq)
        return results


if __name__ == "__main__":
    torch.manual_seed(0)
    m = ConformerSeq2Seq(vocab_size=500, d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2, d_ff=128, conv_kernel=7, dropout=0.0)
    m.eval()
    src = torch.tensor([[4, 5, 6, 7, 2, 0], [8, 9, 10, 2, 0, 0]])
    with torch.no_grad():
        g = m.greedy_decode(src, max_new_tokens=12)
        b1 = m.beam_search_decode(src, beam_size=1, max_new_tokens=12)
        b4 = m.beam_search_decode(src, beam_size=4, max_new_tokens=12)
        assert g == b1 and len(b4) == 2

    full = ConformerSeq2Seq(vocab_size=16000, d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, d_ff=2048, conv_kernel=7)
    print(f"ConformerSeq2Seq (6L Conf Enc + 6L Dec, d=512, k=7, 16k) params: {sum(p.numel() for p in full.parameters()):,}")
    print("conformer_model.py self-test PASSED 100%!")
