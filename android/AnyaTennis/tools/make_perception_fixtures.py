"""
make_perception_fixtures.py
===========================
Bit-exact references for the Android app's pure-Kotlin perception steps,
taken from the tools Python itself uses:

    decode      cv2.VideoCapture's BGR frame (ffmpeg's swscale, BT.601)
                from the same frame's raw yuv420p planes
    grayscale   cv2.cvtColor(BGR2GRAY)
    letterbox   Ultralytics' LetterBox(auto=True), as predict runs it on a
                .pt model: 640 for the near proxy, 960 for the far band

For each video, OUT/<name>/ gets frames.bin plus meta.json describing the
byte layout. The Kotlin tests (`:perception:test`) read them through
ANYA2_PERCEPTION_FIXTURES.

    ~/.pyenv/versions/anya-build/bin/python android/AnyaTennis/tools/make_perception_fixtures.py OUT \
        near=/path/x_proxy540.mp4 far=/path/x_farband.mp4 [--frames 6]
"""

import argparse
import json
import os
import subprocess

import cv2
import numpy as np
from ultralytics.data.augment import LetterBox

IMAGE_SIZE = {"near": 640, "far": 960}


def raw_yuv420p(path, count):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-frames:v", str(count),
                           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                          capture_output=True, check=True).stdout


def color_range(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=color_range,pix_fmt", "-of", "json", path],
                         capture_output=True, check=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    full = stream.get("color_range") == "pc" or stream.get("pix_fmt", "").startswith("yuvj")
    return "full" if full else "limited"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("videos", nargs="+", help="name=path; name is near or far")
    parser.add_argument("--frames", type=int, default=6)
    args = parser.parse_args()
    for item in args.videos:
        name, path = item.split("=", 1)
        out_dir = os.path.join(args.out, name)
        os.makedirs(out_dir, exist_ok=True)
        cap = cv2.VideoCapture(path)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw = raw_yuv420p(path, args.frames)
        frame_bytes = width * height * 3 // 2
        letterbox = LetterBox(new_shape=(IMAGE_SIZE[name], IMAGE_SIZE[name]), auto=True, stride=32)
        layout, offset = [], 0
        with open(os.path.join(out_dir, "frames.bin"), "wb") as fh:
            for k in range(args.frames):
                ok, bgr = cap.read()
                assert ok, f"{path}: frame {k} unreadable"
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                boxed = letterbox(image=bgr)
                entry = {}
                for key, blob in (("yuv", raw[k * frame_bytes:(k + 1) * frame_bytes]),
                                  ("bgr", bgr.tobytes()), ("gray", gray.tobytes()), ("letterbox", boxed.tobytes())):
                    fh.write(blob)
                    entry[key] = {"offset": offset, "count": len(blob)}
                    offset += len(blob)
                entry["letterbox_shape"] = list(boxed.shape)
                layout.append(entry)
        json.dump({"video": os.path.basename(path), "width": width, "height": height,
                   "range": color_range(path), "image_size": IMAGE_SIZE[name], "frames": layout},
                  open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
        print(f"{name}: {width}x{height} {color_range(path)} range, {args.frames} frames, "
              f"letterbox {layout[0]['letterbox_shape']}")


if __name__ == "__main__":
    main()
