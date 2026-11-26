"""
export_pose_tflite.py
=====================
yolov8n-pose (pipeline/models/yolov8n-pose.pt) as a LiteRT / TFLite model for
the Android app, plus the same check export_pose_coreml.py runs: it must still
find the same people as Ultralytics.

WHAT IS EXPORTED
----------------
The same graph as the Core ML export (`raw_head_model()` is imported from
export_pose_coreml.py): fused, ending at the head's three RAW maps
cat(cv2, cv3, cv4) for strides 8, 16, 32. Per cell, 116 channels:
     0..63   box distribution (4 sides x 16 bins, "DFL")
       64    person score (logit)
    65..115  17 keypoints x (x offset, y offset, visibility logit)
No decode or NMS in the model. The app does that in Kotlin, with the same
arithmetic as `decode()` in export_pose_coreml.py and PoseModel.swift.

One change to the graph: the neck's two nn.Upsample(x2, nearest) become a
fixed 1x1 "copy each channel 4 times" conv followed by PixelShuffle(2)
(DEPTH_TO_SPACE in TFLite). Those are the same numbers, exactly. The reason is
that a plain Upsample converts to RESIZE_NEAREST_NEIGHBOR whose output size is
computed from SHAPE at run time when H and W are dynamic. The GPU delegate
can't run SHAPE, so it would split the graph. The replacement has no
shape-dependent ops at all.

The graph is converted at the STATIC near shape (dynamic ONNX axes made
onnx2tf emit SHAPE/GATHER/SCATTER_ND and Flex ops) and resized at run time.

TENSOR LAYOUT (TFLite is NHWC)
------------------------------
    input   "image"  float32 [1, H, W, 3], RGB, scaled 1/255 (no mean/std),
            the Ultralytics rect letterbox (pad 114/255).
            Stored as the near shape [1, 384, 640, 3]. For another shape call
            Interpreter.resizeInput(0, [1, H, W, 3]) then allocateTensors()
            (H, W multiples of 32). That works because every op in the graph
            (CONV_2D, PAD, MAX_POOL_2D, STRIDED_SLICE on channels only,
            CONCATENATION, DEPTH_TO_SPACE, ADD, MUL, LOGISTIC, DEQUANTIZE) derives
            its output shape from its input: nothing bakes in H or W.
    outputs float32 [1, H/8, W/8, 116], [1, H/16, W/16, 116], [1, H/32, W/32, 116]
            (channel last, so cell (y, x) channel c is at ((y * w) + x) * 116 + c).
            Output INDEX order is not guaranteed by the converter: identify each
            map by its height (H/8, H/16, H/32), not by index. The order this
            script measured is printed at export and recorded in the README.

Shapes the app uses: near 640 x 384 (W x H); far 960 x H, H = 96..960 step 32.
One model covers both: it is resizable in H and W. Use one Interpreter
per pass: near resized once at 384 x 640, far resized once per match to its
band's height. Resizing re-prepares the delegate, so don't alternate shapes on
one interpreter.

THE CHECK
---------
1. Raw maps, TFLite vs PyTorch, at the near shape and every far height
   (zeros + a fixed random image). Reported as the worst absolute difference.
2. On real frames (tools/make_pose_check_frames.py, or any dir of near*/far*
   .png), TFLite + decode() vs Ultralytics predict at perceive.py's settings:
   same count, box IoU >= 0.99, conf within 0.005, keypoints within 1 px.
   Gated for fp32. fp16 (fp16 weights; the GPU delegate also computes in
   fp16) is reported, not gated.

Needs an ISOLATED venv (Ultralytics auto-installs packages): python 3.12,
ultralytics 8.4.36, tensorflow 2.21, numpy 1.26.4, onnx2tf 1.28.8,
ai-edge-litert, onnx, onnx_graphsurgeon, sng4onnx, onnxsim, tf_keras, psutil.
See the README section "Android pose model (LiteRT)".

    python ios/AnyaTennis/tools/export_pose_tflite.py [--check-frames DIR] [--fp32-out PATH]
"""

import argparse
import glob
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_pose_coreml import (CONF, FAR_SHAPES, IOU, NEAR_SHAPE, REPO, STRIDES, WEIGHTS,  # noqa: E402
                                _iou, decode, letterbox, raw_head_model)

OUT = os.path.join(REPO, "android", "AnyaTennis", "perception", "src", "main", "assets", "pose.tflite")


# ── the graph ────────────────────────────────────────────────────────────

def static_upsample(module):
    """nearest x2 as concat([x] * 4) + DepthToSpace(2, mode DCR): same values, and
    TFLite runs it as CONCATENATION + DEPTH_TO_SPACE, neither of which bakes in H or W."""
    import torch

    class DepthToSpaceDCR(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            n, c4, h, w = x.shape
            c = c4 // 4
            return x.view(n, 2, 2, c, h, w).permute(0, 3, 4, 1, 5, 2).reshape(n, c, 2 * h, 2 * w)

        @staticmethod
        def symbolic(g, x):
            # onnx2tf maps DCR straight to tf.nn.depth_to_space; the CRD mode that
            # pixel_shuffle exports becomes RESHAPE/TRANSPOSE with the size baked in.
            return g.op("DepthToSpace", x, blocksize_i=2, mode_s="DCR")

    class CopyShuffle(torch.nn.Module):
        def forward(self, x):
            return DepthToSpaceDCR.apply(torch.cat((x, x, x, x), 1))

    replaced = 0
    for parent in module.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Upsample):
                assert child.mode == "nearest" and child.scale_factor in (2, 2.0), child
                new = CopyShuffle()
                for attr in ("f", "i", "type", "np"):     # Ultralytics' routing attributes
                    if hasattr(child, attr):
                        setattr(new, attr, getattr(child, attr))
                setattr(parent, name, new)
                replaced += 1
    return replaced


def tflite_graph():
    """raw_head_model() with the static upsample."""
    model = raw_head_model()
    replaced = static_upsample(model)
    assert replaced == 2, f"expected 2 Upsample layers in yolov8n-pose, found {replaced}"
    return model


def convert(workdir):
    """ONNX (static, near shape) -> onnx2tf -> fp32 and fp16 .tflite. Returns (fp32, fp16) paths."""
    import torch
    model = tflite_graph()
    reference = raw_head_model()
    x = torch.rand(1, 3, *FAR_SHAPES[5], generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        diff = max(float((a - b).abs().max()) for a, b in zip(model(x), reference(x)))
    print(f"static upsample vs nn.Upsample, PyTorch: max |diff| {diff:.2e}")
    assert diff < 1e-4

    onnx_path = os.path.join(workdir, "pose.onnx")
    torch.onnx.export(model, torch.zeros(1, 3, *NEAR_SHAPE), onnx_path, opset_version=17,
                      input_names=["image"], output_names=[f"p{s}" for s in STRIDES], dynamo=False)
    # The exporter writes C2f's chunk() as Shape -> Gather -> Div -> Slice, which
    # onnx2tf mis-shapes; constant-folding leaves plain Slices.
    import onnx
    import onnxsim
    simplified, ok = onnxsim.simplify(onnx.load(onnx_path))
    assert ok
    onnx.save(simplified, onnx_path)
    out_dir = os.path.join(workdir, "tf")
    import onnx2tf
    import onnx2tf.onnx2tf as onnx2tf_main
    # onnx2tf DOWNLOADS (and unpickles) a sample image for its internal checks on
    # any static 3-channel input, whatever the flags. Give it a local one instead.
    sample = np.random.default_rng(0).random((1, *NEAR_SHAPE, 3), dtype=np.float32)
    onnx2tf_main.download_test_image_data = lambda: sample
    onnx2tf.convert(input_onnx_file_path=onnx_path, output_folder_path=out_dir,
                    not_use_onnxsim=True, output_signaturedefs=True,   # as Ultralytics' own TFLite export
                    copy_onnx_input_output_names_to_tflite=True, verbosity="error")
    fp32 = os.path.join(out_dir, "pose_float32.tflite")
    fp16 = os.path.join(out_dir, "pose_float16.tflite")
    for path in (fp32, fp16):
        assert os.path.exists(path), path
    return fp32, fp16


# ── running it ───────────────────────────────────────────────────────────

class Runner:
    """A TFLite interpreter resized per input shape, returning maps as [1, 116, h, w]."""

    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.interpreter = Interpreter(model_path=path)
        self.shape = None

    def __call__(self, chw):
        """chw: float32 [1, 3, H, W] RGB/255. Returns [p8, p16, p32] each [1, 116, h, w]."""
        _, _, h, w = chw.shape
        it = self.interpreter
        if self.shape != (h, w):
            it.resize_tensor_input(it.get_input_details()[0]["index"], [1, h, w, 3])
            it.allocate_tensors()
            self.shape = (h, w)
        it.set_tensor(it.get_input_details()[0]["index"], np.ascontiguousarray(chw.transpose(0, 2, 3, 1)))
        it.invoke()
        maps = {}
        for d in it.get_output_details():
            m = it.get_tensor(d["index"])          # [1, h, w, 116]
            maps[h // m.shape[1]] = m.transpose(0, 3, 1, 2)
        return [maps[s] for s in STRIDES]

    def output_order(self):
        it = self.interpreter
        return [(d["name"], list(d["shape_signature"])) for d in it.get_output_details()]


def check_maps(runner, label):
    """Worst |TFLite - PyTorch| over the near shape and every far height."""
    import torch
    model = raw_head_model()
    rng = np.random.default_rng(0)
    worst = 0.0
    for h, w in [NEAR_SHAPE] + FAR_SHAPES:
        for x in (np.zeros((1, 3, h, w), np.float32), rng.random((1, 3, h, w), dtype=np.float32)):
            with torch.no_grad():
                want = [t.numpy() for t in model(torch.from_numpy(x))]
            got = runner(x)
            assert all(a.shape == b.shape for a, b in zip(want, got)), (h, w)
            worst = max(worst, max(float(np.abs(a - b).max()) for a, b in zip(want, got)))
    print(f"{label}: raw maps vs PyTorch over {1 + len(FAR_SHAPES)} shapes: max |diff| {worst:.4f}")
    return worst


def check_people(runner, frames_dir, label, gate):
    """TFLite + decode() vs Ultralytics predict, as export_pose_coreml.check()."""
    import cv2
    from ultralytics import YOLO
    ultralytics = YOLO(WEIGHTS)
    worst = {"conf": 0.0, "kp": 0.0, "iou": 1.0}
    people = mismatched = 0
    shapes = set()
    for path in sorted(glob.glob(os.path.join(frames_dir, "*.png"))):
        image = cv2.imread(path)
        imgsz = 640 if os.path.basename(path).startswith("near") else 960
        want = ultralytics.predict(image, imgsz=imgsz, conf=CONF, iou=IOU, classes=[0], verbose=False)[0]
        canvas, gain, pad = letterbox(image, imgsz)
        shapes.add(canvas.shape[:2])
        chw = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        boxes, scores, keypoints = decode(runner(chw), gain, pad, image.shape[:2])
        want_boxes = want.boxes.xyxy.cpu().numpy()
        want_scores = want.boxes.conf.cpu().numpy()
        want_kp = want.keypoints.data.cpu().numpy() if want.keypoints is not None else np.zeros((0, 17, 3))
        people += len(want_boxes)
        if len(boxes) != len(want_boxes):
            mismatched += 1
            print(f"  {os.path.basename(path)}: TFLite {len(boxes)} people, Ultralytics {len(want_boxes)}")
        for i, wb in enumerate(want_boxes):
            if not len(boxes):
                break
            j = int(np.argmax([_iou(wb, b) for b in boxes]))
            worst["iou"] = min(worst["iou"], _iou(wb, boxes[j]))
            worst["conf"] = max(worst["conf"], abs(want_scores[i] - scores[j]))
            seen = (want_kp[i, :, 2] > 0.5) & (keypoints[j, :, 2] > 0.5)
            if seen.any():
                worst["kp"] = max(worst["kp"], float(np.abs(want_kp[i, seen, :2] - keypoints[j, seen, :2]).max()))
    print(f"{label}: {people} reference people on {len(glob.glob(os.path.join(frames_dir, '*.png')))} frames, "
          f"input shapes (HxW) {sorted(shapes)}; frames with a count mismatch: {mismatched}; "
          f"worst box IoU {worst['iou']:.3f}, conf diff {worst['conf']:.4f}, keypoint diff {worst['kp']:.2f} px")
    ok = people > 0 and mismatched == 0 and worst["iou"] >= 0.99 and worst["conf"] <= 0.005 and worst["kp"] <= 1.0
    if gate:
        print("PASS" if ok else "FAIL")
    return ok or not gate


def gpu_report(path):
    """The op set, and TensorFlow's static GPU-delegate compatibility verdict (no GPU needed)."""
    import contextlib
    import io
    import re
    import tensorflow as tf
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tf.lite.experimental.Analyzer.analyze(model_path=path, gpu_compatibility=True)
    text = buf.getvalue()
    ops = sorted(set(re.findall(r"Op#\d+ (\w+)", text)))
    ok = "looks compatible with GPU delegate" in text and "GPU COMPATIBILITY WARNING" not in text
    print(f"{os.path.basename(path)} ops: {', '.join(ops)}")
    print("GPU delegate analyzer: " + ("whole graph compatible" if ok else "WARNINGS:\n" + text))
    for baked in ("SHAPE", "RESHAPE", "TRANSPOSE", "RESIZE_NEAREST_NEIGHBOR", "GATHER"):
        assert baked not in ops, f"{baked} would tie the graph to one input size"
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    parser.add_argument("--check-frames", default=None, help="directory of near*/far* .png frames to check on")
    parser.add_argument("--fp32-out", default=None, help="also save the fp32 model here (Kotlin parity tests)")
    parser.add_argument("--out", default=OUT, help=f"where the shipped fp16 model goes (default {os.path.relpath(OUT, REPO)})")
    args = parser.parse_args()

    workdir = tempfile.mkdtemp(prefix="pose_tflite_")
    try:
        fp32, fp16 = convert(workdir)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        shutil.copyfile(fp16, args.out)
        print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, fp16 weights)")
        if args.fp32_out:
            shutil.copyfile(fp32, args.fp32_out)
            print(f"wrote {args.fp32_out} ({os.path.getsize(args.fp32_out) / 1e6:.1f} MB)")
        print("outputs (name, shape_signature) in index order:", Runner(fp16).output_order())
        gpu_report(fp16)

        passed = True
        for path, label, gate in ((fp32, "fp32", True), (fp16, "fp16", False)):
            runner = Runner(path)
            check_maps(runner, label)
            if args.check_frames:
                passed &= check_people(runner, args.check_frames, label + (" (gated)" if gate else " (reported)"), gate)
        sys.exit(0 if passed else 1)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
