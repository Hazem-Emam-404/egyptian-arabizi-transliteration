"""Multi-GPU parallel inference and CSV verification script for test.csv.

Runs the 2-stage bidirectional ensemble (L2R Conformer + Deep Transformer beam search
followed by parallel R2L Conformer reranking) across all available GPUs, merges shards,
and verifies submission integrity (row count, ID order, UTF-8 without BOM, zero newlines).

Example:
    python generate_submission.py \
        --models-dir ./checkpoints/final_ensemble \
        --test-csv ./data/test.csv \
        --output ./sample_submission.csv \
        --w-m3 0.58 --w-m2 0.42 --w-r2l 0.08 --beam-size 4
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
_REPO = _DIR.parent

_WORKER_SRC = r'''
import csv, json, re, sys, time
from pathlib import Path
import torch

max_int = sys.maxsize
while True:
    try:
        csv.field_size_limit(max_int)
        break
    except OverflowError:
        max_int //= 10

repo_root, models_dir, test_csv, start_i, end_i, out_json, gpu_id, beam_sz, w3, w2, wr = (
    sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]),
    sys.argv[6], sys.argv[7], int(sys.argv[8]),
    float(sys.argv[9]), float(sys.argv[10]), float(sys.argv[11]),
)

repo = Path(repo_root)
for sub in (
    repo / "shared",
    repo / "stage4_base_models" / "model2_transformer_large",
    repo / "stage4_base_models" / "model3_conformer_seq2seq",
    repo / "stage5_finetuning_and_ensemble",
):
    sys.path.insert(0, str(sub))

import bidirectional_ensemble_inference as inf
from conformer_model import ConformerSeq2Seq
from features import SubwordTokenizer
from transformer_large_model import DeepTransformerSeq2Seq

mdir = Path(models_dir)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
    use_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    inf._AMP_DTYPE = torch.bfloat16 if use_bf16 else torch.float16
    inf.DECODE_BATCH_SIZE = 12 if (vram_gb >= 20.0 or beam_sz <= 4) else (8 if beam_sz <= 6 else 6)
    inf.RESCORE_SUBBATCH = 32 if vram_gb >= 20.0 else 16
else:
    inf._AMP_DTYPE = torch.float32
    inf.DECODE_BATCH_SIZE = 4
    inf.RESCORE_SUBBATCH = 8

spm_path = mdir / "spm_bpe_16k.model"
if not spm_path.exists():
    spm_path = mdir / "feature_artifacts" / "spm_bpe_16k.model"

inf._DEVICE = device
inf._TOK = SubwordTokenizer(spm_path)

ck3 = torch.load(mdir / "model3_best.pt", map_location=device, weights_only=False)
m3 = ConformerSeq2Seq(**ck3["model_config"]); m3.load_state_dict(ck3["model_state_dict"]); m3.to(device).eval()

ck2 = torch.load(mdir / "model2_best.pt", map_location=device, weights_only=False)
m2 = DeepTransformerSeq2Seq(**ck2["model_config"]); m2.load_state_dict(ck2["model_state_dict"]); m2.to(device).eval()

ckr = torch.load(mdir / "model5_r2l_best.pt", map_location=device, weights_only=False)
r2l = ConformerSeq2Seq(**ckr["model_config"]); r2l.load_state_dict(ckr["model_state_dict"]); r2l.to(device).eval()

inf._M3, inf._M2, inf._R2L = m3, m2, r2l
inf.W_M3, inf.W_M2, inf.W_R2L, inf.BEAM_SIZE = w3, w2, wr, beam_sz

print(
    f"[GPU {gpu_id}] READY | w3={w3:.2f}, w2={w2:.2f}, wr={wr:.2f} | beam={beam_sz} | bs={inf.DECODE_BATCH_SIZE}",
    flush=True,
)

with open(test_csv, "r", encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))[start_i:end_i]

francos = [r["Franco"] for r in rows]
ws_re = re.compile(r"\s+")
preds, t0 = [], time.time()

for s in range(0, len(francos), 64):
    out = inf.predict_batch(francos[s : s + 64])
    preds.extend(ws_re.sub(" ", str(x).replace("\r", " ").replace("\n", " ")).strip() for x in out)
    done = len(preds)
    if done % 192 == 0 or done == len(francos):
        el = time.time() - t0
        rate = done / max(el, 1e-6)
        eta = (len(francos) - done) / max(rate, 1e-6) / 60.0
        print(f"  [GPU {gpu_id}] {done:,}/{len(francos):,} ({100*done/len(francos):5.1f}%) | {rate:.2f} docs/s | ETA={eta:.1f}m", flush=True)

Path(out_json).write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
'''


def main():
    p = argparse.ArgumentParser(description="Run parallel test-set inference and verify submission CSV")
    p.add_argument("--models-dir", required=True, help="Directory with model3_best.pt, model2_best.pt, model5_r2l_best.pt, spm_bpe_16k.model")
    p.add_argument("--test-csv", required=True, help="Path to competition test.csv")
    p.add_argument("--output", default="./sample_submission.csv")
    p.add_argument("--work-dir", default="./.submission_shards")
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--w-m3", type=float, default=0.58)
    p.add_argument("--w-m2", type=float, default=0.42)
    p.add_argument("--w-r2l", type=float, default=0.08)
    args = p.parse_args()

    max_int = sys.maxsize
    while True:
        try:
            csv.field_size_limit(max_int)
            break
        except OverflowError:
            max_int //= 10

    models_dir = Path(args.models_dir).resolve()
    for req in ("model3_best.pt", "model2_best.pt", "model5_r2l_best.pt"):
        assert (models_dir / req).exists(), f"Missing checkpoint: {models_dir / req}"

    test_csv = Path(args.test_csv).resolve()
    output_csv = Path(args.output).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    worker_py = work_dir / "_shard_worker.py"
    worker_py.write_text(_WORKER_SRC, encoding="utf-8")

    with open(test_csv, "r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    n_rows = len(all_rows)
    n_gpus = max(1, torch.cuda.device_count())
    t0 = time.time()

    procs, shard_files = [], []
    step = (n_rows + n_gpus - 1) // n_gpus
    for g in range(n_gpus):
        s_i, e_i = g * step, min(n_rows, (g + 1) * step)
        if s_i >= e_i:
            continue
        sf = work_dir / f"shard_{g}.json"
        shard_files.append(sf)
        env = os.environ.copy()
        if torch.cuda.is_available():
            env["CUDA_VISIBLE_DEVICES"] = str(g)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONUNBUFFERED"] = "1"
        procs.append(
            subprocess.Popen(
                [
                    sys.executable, "-u", str(worker_py), str(_REPO), str(models_dir),
                    str(test_csv), str(s_i), str(e_i), str(sf), str(g),
                    str(args.beam_size), str(args.w_m3), str(args.w_m2), str(args.w_r2l),
                ],
                env=env,
            )
        )

    for proc in procs:
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"Shard worker exited with code {ret}")

    all_preds = []
    for sf in shard_files:
        all_preds.extend(json.loads(sf.read_text(encoding="utf-8")))
    assert len(all_preds) == n_rows

    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Egyptian"])
        for r, pr in zip(all_rows, all_preds):
            w.writerow([r["ID"], pr])

    assert not output_csv.read_bytes()[:16].startswith(b"\xef\xbb\xbf"), "Unexpected UTF-8 BOM"
    with open(output_csv, "r", encoding="utf-8", newline="") as f:
        rd = csv.reader(f)
        hdr = next(rd)
        chk = list(rd)
    assert hdr == ["ID", "Egyptian"] and len(chk) == n_rows
    assert all(r["ID"] == c[0] for r, c in zip(all_rows, chk))
    assert all(("\n" not in c[1] and "\r" not in c[1]) for c in chk)

    empty_n = sum(1 for c in chk if not c[1].strip())
    ratios = sorted(len(pr) / max(len(r["Franco"]), 1) for r, pr in zip(all_rows, all_preds))
    print(
        f"[VERIFIED] {output_csv} ({output_csv.stat().st_size / 1e6:.2f} MB) | "
        f"rows={len(chk):,} | empty={empty_n} | median EG/FR={ratios[len(ratios)//2]:.3f} | "
        f"wall={(time.time() - t0) / 60:.1f}m"
    )


if __name__ == "__main__":
    main()
