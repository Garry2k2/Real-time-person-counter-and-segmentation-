"""Entry point WITHOUT age: head count + male / female separation only.

Same as main.py (camera, segmentation, numbered badges, counter panel, door
line, keyboard keys), except that the "~32 yrs" age label is never shown,
whatever config.yaml says.

    python main_no_age.py                           # uses config.yaml
    python main_no_age.py --list-cameras            # find the number of your USB camera
    python main_no_age.py --source 1                # external USB camera
    python main_no_age.py --source "rtsp://user:pass@192.168.1.50:554/stream1"
    python main_no_age.py --source samples/test.mp4 --save output.mp4
    python main_no_age.py --no-gender               # head count only (no male / female)
"""
import argparse
import logging

from conclave_vision.app import ConclaveApp
from conclave_vision.config import load_config


def parse_args():
    p = argparse.ArgumentParser(description="Real-time people counting with male / female separation (no age)")
    p.add_argument("--config", default="config.yaml", help="path to the YAML config file")
    p.add_argument("--source", help="override camera.source (webcam index, RTSP URL or video file)")
    p.add_argument("--weights", help="override detector.weights, e.g. yolo11n-seg.pt")
    p.add_argument("--device", help="override detector.device, e.g. 0 or cpu")
    p.add_argument("--no-gender", action="store_true", help="disable male / female estimation (head count only)")
    p.add_argument("--fullscreen", action="store_true", help="start fullscreen (big screen)")
    p.add_argument("--save", help="also record the annotated output to this .mp4 file")
    p.add_argument("--list-cameras", action="store_true",
                   help="show every connected camera with its number, then exit")
    return p.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    if args.list_cameras:
        from conclave_vision.camera import list_cameras
        print("Looking for cameras...")
        found = list_cameras()
        if found:
            print(f"Put the number you want in config.yaml (camera: source: N) or run: "
                  f"python main_no_age.py --source {found[-1]}")
        return
    cfg = load_config(args.config)

    # No age: never show the age label (gender and the head count are unaffected).
    cfg.attributes.estimate_age = False
    cfg.display.show_age = False

    if args.source is not None:
        cfg.camera.source = args.source
    if args.weights:
        cfg.detector.weights = args.weights
    if args.device:
        cfg.detector.device = args.device
        if args.device.lower() == "cpu":
            cfg.attributes.gpu_id = -1
    if args.no_gender:
        cfg.attributes.enabled = False
    if args.fullscreen:
        cfg.display.fullscreen = True

    ConclaveApp(cfg, save_path=args.save).run()


if __name__ == "__main__":
    main()
