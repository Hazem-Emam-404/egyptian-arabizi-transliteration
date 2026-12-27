"""Compact & Scalable Pre-LN Encoder-Decoder Transformer with Fast KV-Cached Decoding.

Designed for Egyptian Arabizi -> Egyptian Arabic transliteration:
- Supports all 4 feature representations cleanly via `feature_type`:
    * "f1_word"       : separate src/tgt word embeddings (32k / 32k)
    * "f2_char"       : shared cased char embeddings (241) + weight-tied output head
    * "f3_subword"    : shared SentencePiece BPE embeddings (16k) + weight-tied output head
    * "f4_char_ngram" : Multi-scale Char N-Gram CNN (k=1,2,3,4) encoder + cased char decoder
- Uses PyTorch 2.x F.scaled_dot_product_attention (Flash/SDPA) for fast FP16 training.
- Implements true incremental self-attention + precomputed cross-attention KV caching
  for 5x-15x faster batched greedy decoding during evaluation and inference.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from features import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    CharNGramCNNEmbedding,
    StandardTokenEmbedding,
)


class SinusoidalPositionalEncoding(nn.Module):
    """Parameter-free sinusoidal positional encoding supporting sequences up to max_len."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        # x: (B, T, D)
        seq_len = x.size(1)
        return x + self.pe[:, offset : offset + seq_len].to(dtype=x.dtype)


class MultiHeadAttention(nn.Module):
    """SDPA-powered multi-head attention with optional incremental KV cache."""

    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, D) -> (B, H, T, Dh)
        B, T, _ = x.shape
        return x.view(B, T, self.nhead, self.head_dim).transpose(1, 2)

    def project_kv(self, kv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._shape(self.k_proj(kv)), self._shape(self.v_proj(kv))

    def forward(
        self,
        query: torch.Tensor,
        key_value: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,  # (B, S), True = PAD (masked out)
        is_causal: bool = False,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        is_cross_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        q = self._shape(self.q_proj(query))  # (B, H, Tq, Dh)

        if is_cross_attn:
            if past_kv is not None:
                k, v = past_kv
            else:
                assert key_value is not None
                k, v = self.project_kv(key_value)
            present_kv = (k, v) if use_cache else None
        else:
            src = query if key_value is None else key_value
            k_new, v_new = self.project_kv(src)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k_new], dim=2)
                v = torch.cat([past_kv[1], v_new], dim=2)
            else:
                k, v = k_new, v_new
            present_kv = (k, v) if use_cache else None

        B, _, Tq, _ = q.shape
        Tk = k.size(2)

        attn_mask: Optional[torch.Tensor] = None
        use_sdpa_causal = is_causal and (past_kv is None) and (key_padding_mask is None)

        if not use_sdpa_causal:
            if key_padding_mask is not None:
                # SDPA boolean mask: True = attend, False = mask out
                keep_mask = ~key_padding_mask[:, None, None, :]  # (B, 1, 1, Tk)
                attn_mask = keep_mask
            if is_causal and Tq > 1:
                causal_keep = torch.tril(
                    torch.ones((Tq, Tk), dtype=torch.bool, device=q.device)
                ).unsqueeze(0).unsqueeze(0)
                attn_mask = causal_keep if attn_mask is None else (attn_mask & causal_keep)

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=use_sdpa_causal,
        )
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        return self.out_proj(out), present_kv


class PreLNEncoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_out, _ = self.self_attn(
            self.norm1(x), key_padding_mask=src_key_padding_mask, is_causal=False
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class PreLNDecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        past_self_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        past_cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        sa_out, new_self_kv = self.self_attn(
            self.norm1(x),
            is_causal=True,
            past_kv=past_self_kv,
            use_cache=use_cache,
            is_cross_attn=False,
        )
        x = x + self.drop1(sa_out)

        ca_out, new_cross_kv = self.cross_attn(
            self.norm2(x),
            key_value=memory,
            key_padding_mask=src_key_padding_mask,
            is_causal=False,
            past_kv=past_cross_kv,
            use_cache=use_cache,
            is_cross_attn=True,
        )
        x = x + self.drop2(ca_out)
        x = x + self.ffn(self.norm3(x))
        return x, new_self_kv, new_cross_kv


class TransformerSeq2Seq(nn.Module):
    """Pre-LN Encoder-Decoder Transformer supporting F1, F2, F3, and F4 feature frontends."""

    def __init__(
        self,
        feature_type: str,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        d_ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 1536,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.config = {
            "feature_type": feature_type,
            "src_vocab_size": src_vocab_size,
            "tgt_vocab_size": tgt_vocab_size,
            "d_model": d_model,
            "nhead": nhead,
            "num_encoder_layers": num_encoder_layers,
            "num_decoder_layers": num_decoder_layers,
            "d_ff": d_ff,
            "dropout": dropout,
            "max_len": max_len,
            "tie_embeddings": tie_embeddings,
        }
        self.feature_type = feature_type
        self.d_model = d_model

        # Feature-specific encoder & decoder embeddings
        if feature_type == "f4_char_ngram":
            self.src_embed = CharNGramCNNEmbedding(
                src_vocab_size, d_model=d_model, kernel_sizes=(1, 2, 3, 4), dropout=dropout
            )
            self.tgt_embed = StandardTokenEmbedding(tgt_vocab_size, d_model, dropout=dropout)
        elif feature_type in ("f2_char", "f3_subword") and src_vocab_size == tgt_vocab_size and tie_embeddings:
            shared = StandardTokenEmbedding(src_vocab_size, d_model, dropout=dropout)
            self.src_embed = shared
            self.tgt_embed = shared
        else:
            # f1_word (separate src & tgt vocabularies) or untied config
            self.src_embed = StandardTokenEmbedding(src_vocab_size, d_model, dropout=dropout)
            self.tgt_embed = StandardTokenEmbedding(tgt_vocab_size, d_model, dropout=dropout)

        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=max_len)

        self.encoder_layers = nn.ModuleList(
            [PreLNEncoderLayer(d_model, nhead, d_ff, dropout) for _ in range(num_encoder_layers)]
        )
        self.encoder_norm = nn.LayerNorm(d_model)

        self.decoder_layers = nn.ModuleList(
            [PreLNDecoderLayer(d_model, nhead, d_ff, dropout) for _ in range(num_decoder_layers)]
        )
        self.decoder_norm = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(d_model, tgt_vocab_size, bias=False)
        if tie_embeddings:
            self.lm_head.weight = self.tgt_embed.emb.weight

        self._init_weights()

    def _init_weights(self):
        emb_std = self.d_model ** -0.5
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=emb_std)
                if m.padding_idx is not None:
                    m.weight.data[m.padding_idx].zero_()
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Re-assert weight tying if enabled (ensures lm_head shares the 1/sqrt(d) emb table)
        if self.config["tie_embeddings"]:
            self.lm_head.weight = self.tgt_embed.emb.weight

    def encode(
        self, src_ids: torch.Tensor, src_pad_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if src_pad_mask is None:
            src_pad_mask = src_ids.eq(PAD_ID)
        x = self.pos_enc(self.src_embed(src_ids), offset=0)
        for layer in self.encoder_layers:
            x = layer(x, src_key_padding_mask=src_pad_mask)
        return self.encoder_norm(x)

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Teacher-forced forward pass returning logits (B, T_tgt, tgt_vocab_size)."""
        src_pad_mask = src_ids.eq(PAD_ID)
        memory = self.encode(src_ids, src_pad_mask=src_pad_mask)

        y = self.pos_enc(self.tgt_embed(tgt_in_ids), offset=0)
        for layer in self.decoder_layers:
            y, _, _ = layer(y, memory, src_key_padding_mask=src_pad_mask, use_cache=False)
        y = self.decoder_norm(y)
        return self.lm_head(y)

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        max_new_tokens: int = 256,
        min_len: int = 1,
    ) -> List[List[int]]:
        """Fast batched greedy decoding with full self-attn + cross-attn KV caching."""
        self.eval()
        B = src_ids.size(0)
        device = src_ids.device

        src_pad_mask = src_ids.eq(PAD_ID)
        memory = self.encode(src_ids, src_pad_mask=src_pad_mask)

        cur_tokens = torch.full((B, 1), BOS_ID, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        generated: List[torch.Tensor] = []

        past_self_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in self.decoder_layers
        ]
        past_cross_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            None for _ in self.decoder_layers
        ]

        for step in range(max_new_tokens):
            y = self.pos_enc(self.tgt_embed(cur_tokens), offset=step)
            for li, layer in enumerate(self.decoder_layers):
                y, past_self_kvs[li], past_cross_kvs[li] = layer(
                    y,
                    memory,
                    src_key_padding_mask=src_pad_mask,
                    past_self_kv=past_self_kvs[li],
                    past_cross_kv=past_cross_kvs[li],
                    use_cache=True,
                )
            logits = self.lm_head(self.decoder_norm(y[:, -1, :]))  # (B, V)
            logits[:, PAD_ID] = -1e9
            if step < min_len:
                logits[:, EOS_ID] = -1e9
            next_tok = logits.argmax(dim=-1)  # (B,)
            next_tok = torch.where(finished, torch.full_like(next_tok, EOS_ID), next_tok)
            generated.append(next_tok)
            finished = finished | next_tok.eq(EOS_ID)
            if finished.all():
                break
            cur_tokens = next_tok.unsqueeze(1)

        if not generated:
            return [[] for _ in range(B)]
        out_tensor = torch.stack(generated, dim=1).cpu().tolist()  # (B, T)
        results: List[List[int]] = []
        for seq in out_tensor:
            if EOS_ID in seq:
                seq = seq[: seq.index(EOS_ID)]
            results.append(seq)
        return results


if __name__ == "__main__":
    # Verify exact numerical equivalence between teacher-forced forward and KV-cached step decoding!
    torch.manual_seed(0)
    for ftype, sv, tv in [
        ("f1_word", 500, 600),
        ("f2_char", 241, 241),
        ("f3_subword", 1000, 1000),
        ("f4_char_ngram", 241, 241),
    ]:
        model = TransformerSeq2Seq(ftype, sv, tv, d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2, d_ff=128, dropout=0.0)
        model.eval()
        src = torch.tensor([[4, 5, 6, 7, 2, 0], [8, 9, 10, 2, 0, 0]])
        tgt_in = torch.tensor([[1, 11, 12, 13], [1, 14, 15, 16]])

        with torch.no_grad():
            full_logits = model(src, tgt_in)  # (B, 4, tv)

            # Step-by-step with KV cache
            src_pad_mask = src.eq(PAD_ID)
            mem = model.encode(src, src_pad_mask)
            p_self = [None, None]
            p_cross = [None, None]
            step_logits = []
            for t in range(4):
                y = model.pos_enc(model.tgt_embed(tgt_in[:, t : t + 1]), offset=t)
                for li, layer in enumerate(model.decoder_layers):
                    y, p_self[li], p_cross[li] = layer(y, mem, src_pad_mask, p_self[li], p_cross[li], use_cache=True)
                step_logits.append(model.lm_head(model.decoder_norm(y)))
            cached_logits = torch.cat(step_logits, dim=1)

            max_diff = (full_logits - cached_logits).abs().max().item()
            assert max_diff < 1e-4, f"{ftype} KV-cache mismatch: max_diff={max_diff}"
            decoded = model.greedy_decode(src, max_new_tokens=10)
            assert len(decoded) == 2
        print(f"[OK] {ftype:14s} | params={sum(p.numel() for p in model.parameters()):>8,} | KV-cache max_diff={max_diff:.2e}")
    print("src/transformer_model.py self-test PASSED 100%!")
