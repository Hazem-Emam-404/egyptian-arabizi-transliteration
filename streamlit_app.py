"""Streamlit Web App — Egyptian Arabizi to Egyptian Arabic Transliteration.

Deploy for free on Streamlit Community Cloud (https://share.streamlit.io/):
  - Main file path: streamlit_app.py
  - Automatically downloads `model3_best.pt` (69.7M Macaron Conformer) and
    `spm_bpe_16k.model` from Hugging Face Hub:
    https://huggingface.co/HazemEmam404/egyptian-arabizi-transliteration
"""

import gc
import html
import os
import sys
import time
from pathlib import Path
from typing import Tuple

import streamlit as st
import torch

_REPO = Path(__file__).resolve().parent
for _sub in (
    _REPO / "src",
    _REPO / "03_base_models" / "model2_transformer_large",
    _REPO / "03_base_models" / "model3_conformer_seq2seq",
):
    if _sub.exists() and str(_sub) not in sys.path:
        sys.path.insert(0, str(_sub))

from conformer_model import ConformerSeq2Seq  # noqa: E402
from features import SubwordTokenizer  # noqa: E402
from text_utils import reconstruct_document, split_document_to_chunks  # noqa: E402

HF_MODEL_REPO = os.environ.get("HF_MODEL_REPO", "HazemEmam404/egyptian-arabizi-transliteration")
MAX_CHUNK_CHARS = 900
LENGTH_PENALTY = 0.6

EXAMPLES = [
    "ana 3ayz aroo7 el gam3a",
    "enta 3amel eh?",
    "ana mesh fahm el mawdoo3",
    "momken tesa3edny?",
    "el PDF da feeh kol el tafaseel 3an el project bta3na",
    "el naharda kan youm gameel gedan w ro7na el nady ma3 so7abna",
]


def _resolve_weights() -> Tuple[Path, Path]:
    """Use local checkpoints if present; otherwise download from Hugging Face Hub."""
    local_candidates = [
        _REPO / "checkpoints" / "final_ensemble",
        _REPO.parent / "submission_documents" / "final_models",
    ]
    for cand in local_candidates:
        m3 = cand / "model3_best.pt"
        spm = cand / "spm_bpe_16k.model"
        if m3.exists() and spm.exists():
            return m3, spm

    from huggingface_hub import hf_hub_download

    m3_p = Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename="model3_best.pt"))
    spm_p = Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename="spm_bpe_16k.model"))
    return m3_p, spm_p


@st.cache_resource(show_spinner="Loading Conformer model & BPE-16k tokenizer...")
def load_model_and_tokenizer():
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m3_path, spm_path = _resolve_weights()

    tok = SubwordTokenizer(spm_path)
    ckpt = torch.load(m3_path, map_location=device, weights_only=False)
    model = ConformerSeq2Seq(**ckpt["model_config"])
    # assign=True avoids duplicating tensor memory during load_state_dict (safe for 1 GB cloud RAM)
    model.load_state_dict(ckpt["model_state_dict"], assign=True)
    del ckpt
    gc.collect()
    model.to(device).eval()
    return model, tok, device


@torch.no_grad()
def transliterate(text: str, beam_size: int = 4) -> Tuple[str, float]:
    if not text or not text.strip():
        return "", 0.0
    model, tok, device = load_model_and_tokenizer()
    t0 = time.time()

    chunks, layout = split_document_to_chunks(text, max_chars=MAX_CHUNK_CHARS)
    if not chunks:
        return "", 0.0

    cap = model.config["max_len"] - 4
    encoded = [tok.encode(c, add_bos=False, add_eos=True)[:cap] for c in chunks]
    max_s = max(len(s) for s in encoded)
    src = torch.zeros((len(encoded), max_s), dtype=torch.long, device=device)
    for bi, seq in enumerate(encoded):
        src[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)

    max_new = min(int(max_s * 1.40) + 16, cap)
    if beam_size > 1:
        pred_seqs = model.beam_search_decode(
            src, beam_size=beam_size, max_new_tokens=max_new, length_penalty=LENGTH_PENALTY
        )
    else:
        pred_seqs = model.greedy_decode(src, max_new_tokens=max_new)

    decoded = [tok.decode(p_ids, skip_special=True) for p_ids in pred_seqs]
    result = reconstruct_document(decoded, layout)
    return result, time.time() - t0


def main():
    st.set_page_config(
        page_title="Egyptian Arabizi to Arabic",
        page_icon="🇪🇬",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        .arabic-box {
            direction: rtl;
            text-align: right;
            font-family: "Segoe UI", "Tahoma", "Noto Naskh Arabic", Arial, sans-serif;
            font-size: 1.4rem;
            line-height: 1.9;
            background-color: #f0fdf4;
            border: 1.5px solid #2e7d5b;
            border-radius: 10px;
            padding: 18px 20px;
            min-height: 155px;
            color: #0f172a;
            white-space: pre-wrap;
        }
        .arabic-placeholder {
            direction: ltr;
            text-align: left;
            color: #64748b;
            font-size: 1rem;
            font-style: italic;
            background-color: #f8fafc;
            border: 1.5px solid #cbd5e1;
            border-radius: 10px;
            padding: 18px 20px;
            min-height: 155px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("Egyptian Arabizi → Egyptian Arabic Transliteration")
    st.caption(
        "From-scratch 6L/6L Macaron Conformer (`69.7M` params, `BPE-16k`, `0% OOV`) trained on `542,947` documents | "
        f"Final Ensemble Competition CER: **0.02194** | "
        f"[Model Weights on Hugging Face](https://huggingface.co/{HF_MODEL_REPO})"
    )

    if "franco_input" not in st.session_state:
        st.session_state["franco_input"] = EXAMPLES[0]
    if "arabic_output" not in st.session_state:
        st.session_state["arabic_output"] = ""
    if "latency" not in st.session_state:
        st.session_state["latency"] = None

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("Input (Arabizi / Franco)")
        text_in = st.text_area(
            "Enter Egyptian Arabizi text",
            key="franco_input",
            height=155,
            label_visibility="collapsed",
            placeholder="e.g. ana 3ayz aroo7 el gam3a",
        )
        c_beam, c_btn = st.columns([2, 1])
        with c_beam:
            beam_size = st.select_slider(
                "Beam size",
                options=[1, 4, 6],
                value=4,
                help="1 = Greedy (fastest), 4 = Balanced (recommended), 6 = Wider search",
            )
        with c_btn:
            st.write("")
            run_clicked = st.button("Transliterate", type="primary", use_container_width=True)

    if run_clicked:
        out, dt = transliterate(text_in, beam_size=beam_size)
        st.session_state["arabic_output"] = out
        st.session_state["latency"] = dt

    with col2:
        st.subheader("Output (Egyptian Arabic)")
        out_val = st.session_state["arabic_output"]
        if out_val:
            safe_html = html.escape(out_val)
            st.markdown(f'<div class="arabic-box">&#x200F;{safe_html}</div>', unsafe_allow_html=True)
            if st.session_state["latency"] is not None:
                st.caption(f"Decoded in `{st.session_state['latency']:.2f}s` (Conformer L2R, beam={beam_size})")
        else:
            st.markdown(
                '<div class="arabic-placeholder">Click <b>Transliterate</b> or pick an example below...</div>',
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown("**Try an example:**")
    ex_cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        if ex_cols[i % 3].button(ex, key=f"ex_{i}", use_container_width=True):
            st.session_state["franco_input"] = ex
            out, dt = transliterate(ex, beam_size=beam_size)
            st.session_state["arabic_output"] = out
            st.session_state["latency"] = dt
            st.rerun()


if __name__ == "__main__":
    main()
