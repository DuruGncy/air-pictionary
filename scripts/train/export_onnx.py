"""Day 6: export the doodle CNN to ONNX (fp32) and make int8 versions with onnxruntime.quantization.

  models/X.pt -> models/X.onnx          fp32, legacy TorchScript exporter (dynamo=False, needs only `onnx`),
                                        opset 17, dynamic batch dim, input "x" (B, 1, H, W) in [0, 1]
              -> models/X.int8dyn.onnx  dynamic quantization (weights int8, activations quantized at run time)
              -> models/X.int8.onnx     static QDQ quantization, per-channel int8 weights, uint8 activations,
                                        reduce_range (7-bit weights, avoids AVX2 u8s8 saturation),
                                        MinMax calibration on N images from the Quick, Draw! TRAIN split only
                                        (cache_<size>.npz, split == 0, uint8 / 255 exactly like train_cnn.py)

The air drawings (data/air, frozen TEST set) are only used for report-only accuracy/agreement numbers,
never for calibration. data/air_rounds is not used at all.

Report: file sizes, max |logit| difference vs torch, top-1 accuracy and top-1 agreement with torch on
(a) the QD test split and (b) the air test set (preprocessed with airdraw.ml.classifier.preprocess, as eval_air.py).

Usage:
  .venv\\Scripts\\python.exe scripts/train/export_onnx.py [--model models/cnn_28_aug.pt] [--calib-n 500] [--seed 0]
Outputs: models/<stem>{.onnx,.int8dyn.onnx,.int8.onnx}, results/latency/onnx_export<tag>.{md,csv}
"""
from __future__ import annotations

import argparse
import collections
import csv
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/<stage>/<name>.py
sys.path.insert(0, str(ROOT))

from airdraw.ml.classifier import make_ort_session, onnx_path, preprocess  # noqa: E402
from airdraw.ml.dataset import load_air  # noqa: E402
from airdraw.ml.models import load_model  # noqa: E402
from airdraw.paths import AIR, MODELS, QUICKDRAW, RESULTS_LATENCY  # noqa: E402

RESULTS = RESULTS_LATENCY  # results/latency


class TrainCalib(CalibrationDataReader):
    """Feeds calibration images one by one (batch 1, like the live app)."""

    def __init__(self, images: np.ndarray, input_name: str):
        self.it = iter([{input_name: x[None, None]} for x in images])

    def get_next(self):
        return next(self.it, None)


def calib_images(cache: Path, n: int, seed: int) -> np.ndarray:
    """n TRAIN-split images, stratified (equal count per class), uint8 / 255 like train_cnn.py."""
    z = np.load(cache)
    split, labels = z["split"], z["labels"].astype(np.int64)
    assert str(z["split_names"][0]) == "train"
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per = int(np.ceil(n / len(classes)))
    idx = np.concatenate([rng.choice(np.where((split == 0) & (labels == c))[0], per, replace=False)
                          for c in classes])[:n]
    return z["images"][np.sort(idx)].astype(np.float32) / 255.0


def op_counts(path: Path) -> dict[str, int]:
    return dict(collections.Counter(n.op_type for n in onnx.load(str(path)).graph.node))


def ort_logits(sess, x: np.ndarray, bs: int = 1024) -> np.ndarray:
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: x[i:i + bs, None]})[0] for i in range(0, len(x), bs)])


@torch.inference_mode()
def torch_logits(model, x: np.ndarray, bs: int = 1024) -> np.ndarray:
    return np.concatenate([model(torch.from_numpy(x[i:i + bs, None])).numpy() for i in range(0, len(x), bs)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODELS / "cnn_28_aug.pt"))
    ap.add_argument("--cache", default=None, help="raster cache (default data/quickdraw/cache_<size>.npz)")
    ap.add_argument("--air", default=str(AIR), help="frozen air TEST set (report only)")
    ap.add_argument("--calib-n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tag", default="", help="appended to the report stem: onnx_export<tag>.md/.csv")
    args = ap.parse_args()

    pt = Path(args.model)
    model, names, ckpt = load_model(pt)
    if ckpt["arch"]["name"] != "DoodleCNN":
        raise SystemExit(f"{pt} is a {ckpt['arch']['name']}: only the CNN is exported")
    size = ckpt["size"]
    cache = Path(args.cache) if args.cache else QUICKDRAW / f"cache_{size}.npz"
    paths = {v: onnx_path(pt, v) for v in ("onnx", "onnx-int8dyn", "onnx-int8")}

    # 1. fp32 export
    torch.onnx.export(model, torch.rand(1, 1, size, size), str(paths["onnx"]), dynamo=False,
                      opset_version=args.opset, input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(paths["onnx"])))
    print(f"fp32 -> {paths['onnx']}")

    # 2. pre-process (symbolic shape inference + ORT graph optimizations: folds BN into Conv), as the
    #    onnxruntime quantization docs recommend; both int8 variants start from the same pre-processed model.
    with tempfile.TemporaryDirectory() as td:
        pre = Path(td) / "pre.onnx"
        quant_pre_process(str(paths["onnx"]), str(pre))
        print(f"pre-processed ops: {op_counts(pre)}")

        # 3. dynamic int8 (ORT default op types; we report what got quantized)
        quantize_dynamic(str(pre), str(paths["onnx-int8dyn"]), weight_type=QuantType.QInt8)
        print(f"int8 dynamic -> {paths['onnx-int8dyn']}")

        # 4. static QDQ int8, calibrated on TRAIN images only. reduce_range=True (7-bit weights): without it,
        #    U8S8 on x86 CPUs without VNNI (AVX2, e.g. Ryzen 7 5800H) saturates the int16 intermediate sums;
        #    measured: top-1 agreement with torch 96.6% -> 99.8%, max |logit diff| 9.8 -> 0.5 (6000 QD test images).
        cal = calib_images(cache, args.calib_n, args.seed)
        quantize_static(str(pre), str(paths["onnx-int8"]), TrainCalib(cal, "x"),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, per_channel=True, reduce_range=True,
                        calibrate_method=CalibrationMethod.MinMax)
        print(f"int8 static QDQ ({len(cal)} train calib images) -> {paths['onnx-int8']}")

    # 5. evaluation data
    z = np.load(cache)
    split = z["split"]
    x_qd = z["images"][split == 2].astype(np.float32) / 255.0
    y_qd = z["labels"][split == 2].astype(np.int64)
    air = load_air(Path(args.air), names)
    cidx = {c: i for i, c in enumerate(names)}
    x_air = np.stack([preprocess(r["drawing"], size) for r in air]).astype(np.float32)
    y_air = np.array([cidx[r["word"]] for r in air], np.int64)
    sets = {"qd_test": (x_qd, y_qd), "air_test": (x_air, y_air)}
    ref = {k: torch_logits(model, x) for k, (x, _) in sets.items()}

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    rows = [{"variant": "torch (.pt)", "file": pt.name, "size_kb": round(pt.stat().st_size / 1024, 1),
             "state_dict_kb": round(len(buf.getvalue()) / 1024, 1)}]
    for k, (x, y) in sets.items():
        rows[0].update({f"{k}_n": len(y), f"{k}_top1": float((ref[k].argmax(1) == y).mean()),
                        f"{k}_agree": 1.0, f"{k}_max_abs_logit_diff": 0.0})
    for v, label in (("onnx", "onnx fp32"), ("onnx-int8dyn", "onnx int8 dynamic"), ("onnx-int8", "onnx int8 static QDQ")):
        p = paths[v]
        sess = make_ort_session(p)
        row = {"variant": label, "file": p.name, "size_kb": round(p.stat().st_size / 1024, 1), "state_dict_kb": ""}
        for k, (x, y) in sets.items():
            lg = ort_logits(sess, x)
            row.update({f"{k}_n": len(y), f"{k}_top1": float((lg.argmax(1) == y).mean()),
                        f"{k}_agree": float((lg.argmax(1) == ref[k].argmax(1)).mean()),
                        f"{k}_max_abs_logit_diff": float(np.abs(lg - ref[k]).max())})
        row["ops"] = " ".join(f"{o}:{c}" for o, c in sorted(op_counts(p).items()))
        rows.append(row)
    rows[0]["ops"] = ""

    RESULTS.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS / f"onnx_export{args.tag}.csv"
    keys = list(rows[1].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    pc = lambda v: f"{100 * v:.2f}%"
    lines = [f"# Day 6: ONNX export + int8 quantization ({pt.name})", "",
             f"onnxruntime {ort.__version__}, onnx {onnx.__version__}, torch {torch.__version__}; opset {args.opset}, "
             f"legacy TorchScript exporter. Static int8: QDQ, per-channel int8 weights (reduce_range: 7-bit, avoids u8s8 "
             f"saturation on AVX2 CPUs without VNNI), uint8 activations, MinMax "
             f"calibration on {args.calib_n} stratified Quick, Draw! TRAIN images (seed {args.seed}). "
             f"Air set: report only, never used for calibration.", "",
             f"| variant | size (KB) | max abs logit diff vs torch (QD / air) | QD test top-1 (n={len(y_qd)}) "
             f"| QD agree w/ torch | air test top-1 (n={len(y_air)}) | air agree w/ torch |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        size_s = f"{r['size_kb']}" + (f" (state dict {r['state_dict_kb']})" if r["state_dict_kb"] else "")
        lines.append(f"| {r['variant']} | {size_s} | {r['qd_test_max_abs_logit_diff']:.2e} / "
                     f"{r['air_test_max_abs_logit_diff']:.2e} | {pc(r['qd_test_top1'])} | {pc(r['qd_test_agree'])} "
                     f"| {pc(r['air_test_top1'])} | {pc(r['air_test_agree'])} |")
    lines += ["", "Ops per graph (what got quantized):", ""]
    lines += [f"- {r['variant']}: {r['ops']}" for r in rows[1:]]
    md = "\n".join(lines) + "\n"
    out_md = RESULTS / f"onnx_export{args.tag}.md"
    out_md.write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {out_csv}, {out_md}")


if __name__ == "__main__":
    main()
