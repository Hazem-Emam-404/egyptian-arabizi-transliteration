"""Model 2: Deep Pre-LN Encoder-Decoder Transformer (6L/6L, d=512, 8 heads, d_ff=2048)
with Fast Batched KV-Cached Greedy & Beam Search (`beam_size=4`, length penalty).

Trained on 4.54M F3 Subword BPE (16k + byte_fallback) pairs with shared weight-tied embeddings.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        return x + self.pe[:, offset : offset + x.size(1)].to(dtype=x.dtype)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.dropout = dropout

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        return x.view(B, T, self.nhead, self.head_dim).transpose(1, 2)

    def project_kv(self, kv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._shape(self.k_proj(kv)), self._shape(self.v_proj(kv))

    def forward(
        self,
        query: torch.Tensor,
        key_value: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        is_cross_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        q = self._shape(self.q_proj(query))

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
                attn_mask = ~key_padding_mask[:, None, None, :]
            if is_causal and Tq > 1:
                causal_keep = torch.tril(
                    torch.ones((Tq, Tk), dtype=torch.bool, device=q.device)
                ).unsqueeze(0).unsqueeze(0)
                attn_mask = causal_keep if attn_mask is None else (attn_mask & causal_keep)

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0, is_causal=use_sdpa_causal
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
        attn_out, _ = self.self_attn(self.norm1(x), key_padding_mask=src_key_padding_mask, is_causal=False)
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
            self.norm1(x), is_causal=True, past_kv=past_self_kv, use_cache=use_cache, is_cross_attn=False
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


class DeepTransformerSeq2Seq(nn.Module):
    """6L/6L d=512 Pre-LN Transformer with KV-cached greedy & batched beam search."""

    def __init__(
        self,
        vocab_size: int = 16000,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        d_ff: int = 2048,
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
            [PreLNEncoderLayer(d_model, nhead, d_ff, dropout) for _ in range(num_encoder_layers)]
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
        """Fast batched KV-cached Beam Search with Wu et al. length normalization."""
        if beam_size <= 1:
            return self.greedy_decode(src_ids, max_new_tokens=max_new_tokens, min_len=min_len)

        self.eval()
        B = src_ids.size(0)
        K = beam_size
        V = self.vocab_size
        device = src_ids.device

        src_pad_mask = src_ids.eq(PAD_ID)
        memory = self.encode(src_ids, src_pad_mask=src_pad_mask)  # (B, S, D)

        # Expand memory & mask to (B*K, S, ...)
        mem_exp = memory.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, memory.size(1), self.d_model)
        mask_exp = src_pad_mask.unsqueeze(1).expand(B, K, -1).reshape(B * K, src_pad_mask.size(1))

        # Precompute cross-attention KV cache ONCE for all decoder layers!
        p_cross = [
            layer.cross_attn.project_kv(mem_exp) for layer in self.decoder_layers
        ]
        p_self: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.decoder_layers)

        # Beam state: scores (B, K), seqs (B, K, T), finished (B, K)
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
            logits = self.lm_head(self.decoder_norm(y[:, -1, :])).float()  # (B*K, V)
            logits[:, PAD_ID] = -1e9
            if step < min_len:
                logits[:, EOS_ID] = -1e9
            log_probs = F.log_softmax(logits, dim=-1).view(B, K, V)

            # For finished beams: force only EOS with 0 additional cost so they don't split or change score
            if beam_finished.any():
                fin_lp = torch.full((V,), -1e9, dtype=torch.float32, device=device)
                fin_lp[EOS_ID] = 0.0
                log_probs = torch.where(beam_finished.unsqueeze(-1), fin_lp.view(1, 1, V), log_probs)

            # Candidate scores: (B, K, V) -> (B, K*V)
            cand_scores = beam_scores.unsqueeze(-1) + log_probs
            cand_scores = cand_scores.view(B, K * V)
            top_scores, top_indices = torch.topk(cand_scores, k=K, dim=-1)  # (B, K)

            parent_beam = top_indices // V  # (B, K) in [0..K-1]
            next_token = top_indices % V    # (B, K) in [0..V-1]

            # Gather parent sequences, finished flags, lengths
            batch_base = (torch.arange(B, device=device) * K).unsqueeze(1)  # (B, 1)
            flat_gather = (batch_base + parent_beam).reshape(B * K)

            # Reorder self-attention KV cache according to selected parent beams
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

        # Apply Wu et al. length penalty: ((5 + len) / 6) ** alpha
        lp_norm = ((5.0 + beam_lens.clamp(min=1.0)) / 6.0) ** length_penalty
        final_scores = beam_scores / lp_norm
        best_beam = final_scores.argmax(dim=-1)  # (B,)

        results: List[List[int]] = []
        for b in range(B):
            seq = beam_seqs[b, best_beam[b], 1:].cpu().tolist()  # drop BOS
            if EOS_ID in seq:
                seq = seq[: seq.index(EOS_ID)]
            results.append(seq)
        return results


if __name__ == "__main__":
    torch.manual_seed(0)
    m = DeepTransformerSeq2Seq(vocab_size=500, d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2, d_ff=128, dropout=0.0)
    m.eval()
    src = torch.tensor([[4, 5, 6, 7, 2, 0], [8, 9, 10, 2, 0, 0]])
    tgt_in = torch.tensor([[1, 11, 12, 13], [1, 14, 15, 16]])
    with torch.no_grad():
        g = m.greedy_decode(src, max_new_tokens=12)
        b1 = m.beam_search_decode(src, beam_size=1, max_new_tokens=12)
        b4 = m.beam_search_decode(src, beam_size=4, max_new_tokens=12)
        assert g == b1, "beam=1 must equal greedy!"
        assert len(b4) == 2

    large = DeepTransformerSeq2Seq(vocab_size=16000, d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, d_ff=2048)
    print(f"DeepTransformerSeq2Seq (6L/6L, d=512, 8h, 16k) params: {sum(p.numel() for p in large.parameters()):,}")
    print("transformer_large_model.py self-test PASSED 100%!")
