"""Checks that everything Conclave Vision needs is installed, and optionally
downloads the AI models so the first real run also works without internet.

    python check_install.py              # check packages, GPU, fonts
    python check_install.py --download   # also download yolo11s-seg.pt and InsightFace buffalo_l

Exits with code 1 if a required part is missing.
"""
import argparse
import importlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# import name -> pip package name, as pinned in requirements.txt
PACKAGES = [
    ("torch", "torch"), ("torchvision", "torchvision"), ("ultralytics", "ultralytics"), ("lap", "lap"),
    ("cv2", "opencv-python"), ("numpy", "numpy"), ("PIL", "pillow"), ("yaml", "PyYAML"),
    ("insightface", "insightface"), ("onnxruntime", "onnxruntime-gpu"), ("onnx", "onnx"),
]

ok = True


def report(good: bool, msg: str, fix: str = "") -> None:
    global ok
    print(f"  [{'OK' if good else 'FAIL'}] {msg}")
    if not good:
        ok = False
        if fix:
            print(f"         fix: {fix}")


def warn(msg: str) -> None:
    print(f"  [WARN] {msg}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--download", action="store_true", help="download the YOLO and InsightFace models")
    args = p.parse_args()

    print(f"Python {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info[:2] != (3, 11):
        warn("tested with Python 3.11; other versions may not have matching packages")

    print("\nPackages")
    for mod, pkg in PACKAGES:
        try:
            m = importlib.import_module(mod)
            report(True, f"{pkg} {getattr(m, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001 - report any import problem
            report(False, f"{pkg}: {exc}", "pip install -r requirements.txt")

    print("\nGPU")
    try:
        import torch
        if torch.cuda.is_available():
            report(True, f"PyTorch CUDA {torch.version.cuda}: {torch.cuda.get_device_name(0)}")
        else:
            warn("PyTorch cannot see a GPU: segmentation will run on the CPU (slow). "
                 "Check the NVIDIA driver and that torch is the +cu124 build.")
    except Exception:
        pass

    try:
        import torch  # noqa: F401  (loads the CUDA 12 / cuDNN DLLs that ONNX Runtime reuses)
        import onnxruntime as ort
        from importlib.metadata import PackageNotFoundError, version
        try:
            version("onnxruntime")
            report(False, "the CPU-only 'onnxruntime' package is installed next to onnxruntime-gpu",
                   "pip uninstall -y onnxruntime onnxruntime-gpu && pip install --no-deps onnxruntime-gpu==1.23.2")
        except PackageNotFoundError:
            pass
        if "CUDAExecutionProvider" in ort.get_available_providers():
            import numpy as np
            from onnx import TensorProto, helper
            x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
            y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
            model = helper.make_model(helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [x], [y]),
                                      opset_imports=[helper.make_opsetid("", 13)])
            model.ir_version = 8
            sess = ort.InferenceSession(model.SerializeToString(),
                                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            sess.run(None, {"x": np.zeros((1, 4), np.float32)})
            report("CUDAExecutionProvider" in sess.get_providers(),
                   f"ONNX Runtime {ort.__version__} runs on the GPU (face gender/age)",
                   "pip install --no-deps --force-reinstall onnxruntime-gpu==1.23.2")
        else:
            warn("ONNX Runtime has no CUDA support: face analysis will run on the CPU")
    except Exception as exc:  # noqa: BLE001
        report(False, f"ONNX Runtime GPU check failed: {exc}")

    print("\nFonts (counter panel)")
    sys.path.insert(0, str(HERE))
    try:
        from conclave_vision.renderer import FONT_DIRS, FONT_ROLES
        for role, candidates in FONT_ROLES.items():
            found = next((n for n, _ in candidates for d in FONT_DIRS if os.path.exists(os.path.join(d, n))), None)
            if found == candidates[0][0]:
                report(True, f"{role}: {found}")
            else:
                warn(f"{role}: {candidates[0][0]} not found, using {found or 'Pillow default font'}")
    except Exception as exc:  # noqa: BLE001
        report(False, f"renderer import failed: {exc}")

    if args.download:
        print("\nModels")
        try:
            from conclave_vision.config import load_config
            cfg = load_config(HERE / "config.yaml")
            os.chdir(HERE)  # Ultralytics saves the weights in the current folder
            from ultralytics import YOLO
            YOLO(cfg.detector.weights)
            report(True, f"YOLO weights {cfg.detector.weights}")
            from insightface.app import FaceAnalysis
            FaceAnalysis(name=cfg.attributes.model_name, allowed_modules=["detection", "genderage"],
                         providers=["CPUExecutionProvider"])
            report(True, f"InsightFace {cfg.attributes.model_name} (in {Path.home() / '.insightface' / 'models'})")
        except Exception as exc:  # noqa: BLE001
            report(False, f"model download failed: {exc}", "check the internet connection and run again")

    print("\nAll good." if ok else "\nSome checks FAILED, see above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
