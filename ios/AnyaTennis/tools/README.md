# tools

## Android pose model (LiteRT)

`export_pose_tflite.py` exports `pipeline/models/yolov8n-pose.pt` to TFLite for the Android app. It is the sibling of `export_pose_coreml.py`, and it imports `raw_head_model()`, `letterbox()` and `decode()` from there, so the head cut and the decode are the same code.

**Output.** `android/AnyaTennis/perception/src/main/assets/pose.tflite` (git-ignored, 6.7 MB, fp16 weights). `--fp32-out PATH` also writes the 13.2 MB fp32 copy for parity tests.

**Layout (NHWC).**

- Input: `image` float32 `[1, H, W, 3]`, RGB, scaled by 1/255, Ultralytics rect letterbox (pad 114).
- Outputs, in index order: `Identity` = p8 `[1, H/8, W/8, 116]`, `Identity_1` = p16, `Identity_2` = p32. The converter doesn't promise this order, so pick each map by its height.
- Channels per cell: 0–63 box DFL (4 sides × 16 bins), 64 person logit, 65–115 17 keypoints × (dx, dy, visibility logit).
- No decode or NMS in the model. The Kotlin decode follows `PoseModel.swift`: score > 0.20, greedy NMS at IoU 0.70, max 300.

**Dynamic shape: one model, resized at run time.** The model is stored at the near shape `[1, 384, 640, 3]`. `Interpreter.resizeInput(0, [1, H, W, 3])` followed by `allocateTensors()` gives any H, W that is a multiple of 32. The gate ran all 29 shapes the app uses, near 640×384 and far 960×H for H = 96..960 step 32, against PyTorch: max |diff| 0.0002 (fp32). The far pass doesn't need a set of fixed-height models. Getting here took two changes:

1. **Convert at a static shape, not with dynamic ONNX axes.** With dynamic H/W, onnx2tf emitted SHAPE / GATHER / SCATTER_ND and a FlexConv2D (Flex ops need the select-TF-ops runtime).
2. **Upsample as `concat([x]*4)` + `DepthToSpace(2, mode=DCR)`.** These give exactly the same values as `nn.Upsample` (max |diff| 0). Nearest-resize and CRD DepthToSpace both convert with the output size baked in, as a constant RESIZE size or RESHAPE dims, so resizing the input breaks them. DCR becomes the native DEPTH_TO_SPACE.

The final op set has nothing tied to one input size: CONV_2D, PAD, MAX_POOL_2D, STRIDED_SLICE (channels only), CONCATENATION, DEPTH_TO_SPACE, ADD, MUL, LOGISTIC, DEQUANTIZE. TensorFlow's GPU analyzer calls the whole graph GPU-compatible.

**Not verified on a device: the GPU delegate after a resize.** TFLite re-applies delegates when you resize and then allocate tensors. That path ran here with XNNPACK on macOS, and it worked. It has not run with the GPU delegate on a phone. Each resize re-prepares the delegate, so:

- use one Interpreter for near, resized once;
- use a second Interpreter for far, resized once per match, since the far band is fixed per match;
- never alternate shapes on one Interpreter.

**Gate.** 20 frames, 32 reference people. Five letterbox shapes cover far heights 96, 256, 384, 512 and 960, plus near 640×384. The corpus drive was unmounted, so the frames come from the two GoPro matches in `~/AnyaGoPro/videos` (GH010992, GH010993) and are named like `make_pose_check_frames.py`'s, near* / far*. The reference is Ultralytics predict at conf 0.20, IoU 0.70. It was checked against both the export venv and anya-build's `reference.json`, with the same result.

| model (CPU, XNNPACK) | count mismatches | worst box IoU | worst conf diff | worst keypoint diff | raw maps vs PyTorch |
|---|---|---|---|---|---|
| fp32 (gated: IoU ≥ 0.99, conf ≤ 0.005, kp ≤ 1 px) | 0 | 1.000 | 0.0000 | 0.40 px | 0.0002 |
| fp16 weights (reported) | 0 | 1.000 | 0.0020 | 0.40 px | 0.096 |

The fp16 row covers weight rounding only, because XNNPACK computes in fp32. The GPU delegate also computes in fp16, so on-device drift will be larger, as it was on iOS's Neural Engine. Judge that end to end on the corpus, as the iOS app was.

**Environment.** Use an isolated venv, never anya-build, because Ultralytics auto-installs packages:

```bash
~/.pyenv/versions/3.12.6/bin/python -m venv /tmp/pose-tflite-venv
```

```bash
/tmp/pose-tflite-venv/bin/pip install "ultralytics==8.4.36" "tensorflow==2.21.*" "numpy==1.26.4" "onnx2tf==1.28.8" ai-edge-litert onnx onnx_graphsurgeon sng4onnx onnxsim tf_keras psutil
```

```bash
YOLO_OFFLINE=1 /tmp/pose-tflite-venv/bin/python ios/AnyaTennis/tools/export_pose_tflite.py --check-frames FRAMES_DIR
```

Measured with torch 2.15, onnx 1.23.2, onnxsim 0.8.1 and ai-edge-litert 2.4.1. The script calls onnx2tf's Python API with its sample-image downloader replaced, because otherwise onnx2tf downloads and unpickles a calibration file. It also constant-folds the ONNX with onnxsim first. Torch writes C2f's `chunk()` as Shape→Gather→Div→Slice, and onnx2tf mis-shapes that.
