"""Unified Feature Extraction Module for Egyptian Arabizi -> Egyptian Arabic.

Implements all 4 feature representations required for controlled ablations:
  F1: Word-Level Tokenizer & Trainable Word Embeddings (punctuation-detached, lowercased FR)
  F2: Character-Level Tokenizer & Trainable Char Embeddings (cased, ~200-char shared vocab)
  F3: Subword SentencePiece BPE Tokenizer & Embeddings (16k vocab, split_digits=False, byte_fallback=True)
  F4: Multi-Scale Character N-Gram CNN Feature Extractor (parallel Conv1D k=1,2,3,4 + residual)

Special token IDs are standardized across all 4 representations:
  PAD_ID = 0, BOS_ID = 1, EOS_ID = 2, UNK_ID = 3
"""

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]

# Word-level tokenizer: detach outer punctuation while keeping Arabizi apostrophe digraphs (7', 3', 2')
_WORD_TOKEN_RE = re.compile(
    r"[A-Za-z0-9\u0600-\u06FF]+(?:['’][A-Za-z0-9\u0600-\u06FF]*)*|[^\s]"
)
_NO_SPACE_BEFORE = set(".,!?;:؟،؛)]}%»")
_NO_SPACE_AFTER = set("([{«")


# ---------------------------------------------------------------------------
# F1: Word-Level Tokenizer
# ---------------------------------------------------------------------------
class WordTokenizer:
    """Word-level tokenizer with outer punctuation splitting (protects 7', 3')."""

    def __init__(self, token_to_id: Dict[str, int], lowercase: bool = False):
        self.token_to_id = token_to_id
        self.id_to_token = {v: k for k, v in token_to_id.items()}
        self.lowercase = lowercase

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def tokenize(self, text: str) -> List[str]:
        if self.lowercase:
            text = text.lower()
        return _WORD_TOKEN_RE.findall(text)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [self.token_to_id.get(tok, UNK_ID) for tok in self.tokenize(text)]
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        toks: List[str] = []
        for idx in ids:
            if idx == EOS_ID and skip_special:
                break
            if skip_special and idx in (PAD_ID, BOS_ID):
                continue
            toks.append(self.id_to_token.get(idx, "<UNK>"))
        return self.detokenize(toks)

    @staticmethod
    def detokenize(tokens: List[str]) -> str:
        if not tokens:
            return ""
        out = [tokens[0]]
        for tok in tokens[1:]:
            if tok in _NO_SPACE_BEFORE or out[-1] in _NO_SPACE_AFTER:
                out.append(tok)
            else:
                out.append(" " + tok)
        return "".join(out)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"lowercase": self.lowercase, "token_to_id": self.token_to_id}
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "WordTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["token_to_id"], lowercase=payload.get("lowercase", False))


# ---------------------------------------------------------------------------
# F2 & F4: Character-Level Tokenizer (Cased, Shared Franco + Arabic)
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Pure cased character-level tokenizer covering Franco + Arabic + Latin + digits."""

    def __init__(self, char_to_id: Dict[str, int]):
        self.char_to_id = char_to_id
        self.id_to_char = {v: k for k, v in char_to_id.items()}

    @property
    def vocab_size(self) -> int:
        return len(self.char_to_id)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = [self.char_to_id.get(ch, UNK_ID) for ch in text]
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        chars: List[str] = []
        for idx in ids:
            if idx == EOS_ID and skip_special:
                break
            if skip_special and idx in (PAD_ID, BOS_ID):
                continue
            ch = self.id_to_char.get(idx, "")
            if skip_special and ch == "<UNK>":
                continue
            chars.append(ch)
        return "".join(chars)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"char_to_id": self.char_to_id}, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["char_to_id"])


# ---------------------------------------------------------------------------
# F3: Subword SentencePiece BPE Tokenizer (split_digits=False, byte_fallback=True)
# ---------------------------------------------------------------------------
class SubwordTokenizer:
    """Wrapper around SentencePiece BPE with standardized PAD/BOS/EOS/UNK IDs."""

    def __init__(self, model_path: Path):
        import sentencepiece as spm

        self.model_path = Path(model_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(self.model_path))
        assert self.sp.pad_id() == PAD_ID
        assert self.sp.bos_id() == BOS_ID
        assert self.sp.eos_id() == EOS_ID
        assert self.sp.unk_id() == UNK_ID

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def tokenize(self, text: str) -> List[str]:
        return self.sp.encode_as_pieces(text)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        return self.sp.encode_as_ids(text, add_bos=add_bos, add_eos=add_eos)

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        clean_ids: List[int] = []
        for idx in ids:
            if idx == EOS_ID and skip_special:
                break
            if skip_special and idx in (PAD_ID, BOS_ID):
                continue
            clean_ids.append(int(idx))
        return self.sp.decode_ids(clean_ids)


# ---------------------------------------------------------------------------
# PyTorch Feature Embedding Layers (Pluggable into ANY Seq2Seq Model)
# ---------------------------------------------------------------------------
class StandardTokenEmbedding(nn.Module):
    """Trainable embedding layer for F1 (Word), F2 (Char), or F3 (Subword)."""

    def __init__(self, vocab_size: int, d_model: int, dropout: float = 0.1, scale: bool = True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.scale = math.sqrt(d_model) if scale else 1.0
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.emb(x) * self.scale)


class CharNGramCNNEmbedding(nn.Module):
    """F4: Multi-Scale Character N-Gram CNN Feature Extractor (k = 1, 2, 3, 4).

    Directly extracts local Arabizi character n-gram features:
      - k=1: single characters (a, 3, 7, 2)
      - k=2: digraphs (sh, kh, gh, 7', 3', ee, oo)
      - k=3: trigrams / prefixes (el-, wel, oon, een)
      - k=4: 4-grams (el-g, 3ash, msh )
    Concatenates all 4 scales, projects to d_model, and adds a residual connection
    from the base character embedding so every position keeps crisp single-char identity
    plus rich multi-scale local n-gram context.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        char_emb_dim: Optional[int] = None,
        kernel_sizes: Tuple[int, ...] = (1, 2, 3, 4),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.char_emb_dim = char_emb_dim or d_model
        self.kernel_sizes = kernel_sizes

        self.char_emb = nn.Embedding(vocab_size, self.char_emb_dim, padding_idx=PAD_ID)
        self.base_proj = (
            nn.Identity()
            if self.char_emb_dim == d_model
            else nn.Linear(self.char_emb_dim, d_model)
        )

        # Distribute channels evenly across the n-gram kernel widths
        per_branch = d_model // len(kernel_sizes)
        branch_dims = [per_branch] * len(kernel_sizes)
        branch_dims[0] += d_model - sum(branch_dims)

        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=self.char_emb_dim,
                    out_channels=out_c,
                    kernel_size=k,
                    padding=0,  # manual symmetric padding below for exact length preservation
                )
                for k, out_c in zip(kernel_sizes, branch_dims)
            ]
        )
        self.act = nn.GELU()
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T)
        pad_mask = (x != PAD_ID).unsqueeze(-1).to(dtype=self.char_emb.weight.dtype)  # (B, T, 1)
        base = self.char_emb(x) * pad_mask  # (B, T, E)
        base_t = base.transpose(1, 2)  # (B, E, T)

        feats = []
        for k, conv in zip(self.kernel_sizes, self.convs):
            pad_left = (k - 1) // 2
            pad_right = k - 1 - pad_left
            if pad_left or pad_right:
                inp = nn.functional.pad(base_t, (pad_left, pad_right))
            else:
                inp = base_t
            feats.append(self.act(conv(inp)))

        cat = torch.cat(feats, dim=1).transpose(1, 2)  # (B, T, d_model)
        out = self.norm(self.base_proj(base) + self.dropout(self.out_proj(cat)))
        return out * pad_mask


if __name__ == "__main__":
    # Quick local sanity check on Word, Char, and CharNGramCNNEmbedding
    wt = WordTokenizer({"<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<UNK>": 3, "ana": 4, "3ayz": 5, "7'alas": 6, "?": 7}, lowercase=True)
    assert wt.tokenize("Ana 3ayz 7'alas?") == ["ana", "3ayz", "7'alas", "?"]
    assert wt.decode(wt.encode("Ana 3ayz 7'alas?", add_bos=True, add_eos=True)) == "ana 3ayz 7'alas?"

    ct = CharTokenizer({"<PAD>": 0, "<BOS>": 1, "<EOS>": 2, "<UNK>": 3, "a": 4, "3": 5, " ": 6})
    assert ct.decode(ct.encode("a3 a", add_bos=True, add_eos=True)) == "a3 a"

    cnn_emb = CharNGramCNNEmbedding(vocab_size=200, d_model=256)
    dummy = torch.tensor([[1, 4, 5, 6, 2, 0, 0], [1, 5, 4, 2, 0, 0, 0]])
    y = cnn_emb(dummy)
    assert y.shape == (2, 7, 256)
    assert torch.allclose(y[0, 5:], torch.zeros_like(y[0, 5:]))
    print("src/features.py self-test PASSED!")
