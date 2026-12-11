from collections import deque
import json
import math
import os
from pathlib import Path
import socket
import threading
import time

from src.project_env import ensure_project_python

ensure_project_python()

import cv2
import numpy as np
import yaml

HOST = "localhost"
PORT = 6020
CONFIG = Path(__file__).resolve().parent / "src/config.yaml"
RESULT_MAX_AGE = 1.0
WINDOW = "YOLO"


def get_info(stop, host=HOST, port=PORT, log_enabled=True):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((host, port))
        server.listen()
        server.settimeout(0.2)
        if log_enabled:
            print(f"監聽 {host}:{port}", flush=True)

        while not stop.is_set():
            try:
                connection, address = server.accept()
            except socket.timeout:
                continue
            if log_enabled:
                print(f"已連線：{address}", flush=True)
            try:
                with connection:
                    connection.settimeout(0.2)
                    buffer = b""
                    while not stop.is_set():
                        try:
                            chunk = connection.recv(65536)
                        except socket.timeout:
                            continue
                        if not chunk:
                            break
                        buffer += chunk
                        # TCP 的讀取邊界與 JSON 邊界不同，依換行分出完整訊息。
                        while b"\n" in buffer:
                            line, buffer = buffer.split(b"\n", 1)
                            if not line.strip():
                                continue
                            try:
                                res = json.loads(line)
                                if not isinstance(res, dict) or not isinstance(
                                    res.get("detections"), list
                                ):
                                    raise ValueError("訊息須包含 detections 陣列")
                            except (ValueError, UnicodeError) as error:
                                if log_enabled:
                                    print(f"忽略無效 JSON：{error}", flush=True)
                                continue
                            yield res
                        if len(buffer) > 4 * 1024 * 1024:
                            raise ValueError("未結束的 JSON 超過 4 MiB，關閉此連線")
            except (OSError, ValueError) as error:
                if log_enabled:
                    print(f"連線錯誤：{error}", flush=True)
            yield None
            if log_enabled and not stop.is_set():
                print("連線已中斷，等待重新連線", flush=True)


def get_frames(source, transport, timeout_ms, stop, log_enabled):
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"
    while not stop.is_set():
        capture = None
        try:
            capture = cv2.VideoCapture(
                source,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    timeout_ms,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    timeout_ms,
                ],
            )
            if capture.isOpened():
                capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
                while not stop.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        break
                    yield frame
        except cv2.error as error:
            if log_enabled:
                print(f"影像讀取錯誤：{error}", flush=True)
        finally:
            if capture is not None:
                capture.release()
        yield None
        if not stop.is_set():
            if log_enabled:
                print("RTSP 無法讀取，5 秒後重試", flush=True)
            stop.wait(5)


def draw_detections(frame, res):
    height, width = frame.shape[:2]
    for detection in res.get("detections", []):
        try:
            x, y, w, h, conf = (
                float(detection[key]) for key in ("x", "y", "w", "h", "conf")
            )
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if (
            not all(math.isfinite(v) for v in (x, y, w, h, conf))
            or w <= 0
            or h <= 0
            or not 0 <= conf <= 1
        ):
            continue
        # TCP 傳送的是原圖中心座標及寬高，cv2.rectangle 使用兩個角點。
        left = max(0, math.floor(x - w / 2))
        top = max(0, math.floor(y - h / 2))
        right = min(width - 1, math.ceil(x + w / 2) - 1)
        bottom = min(height - 1, math.ceil(y + h / 2) - 1)
        if right < left or bottom < top:
            continue
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{conf:.2f}",
            (left, max(18, top - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )


def render():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    input_config = config["input"]
    if input_config["mode"] != "rtsp":
        raise ValueError("此 Python 預覽使用 RTSP，請將 input.mode 設為 rtsp。")
    source = input_config["source"]
    if not source.startswith(("rtsp://", "rtsps://")):
        raise ValueError("input.source 必須是完整 RTSP URL。")
    timeout_seconds = int(input_config.get("timeout_seconds", 10))
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds 必須大於 0。")
    transport = input_config.get("rtsp_transport", "tcp")
    if transport not in {"tcp", "udp"}:
        raise ValueError("rtsp_transport 只能為 tcp 或 udp。")
    log_enabled = config.get("log_enabled", True)
    stop = threading.Event()
    lock = threading.Lock()
    state = {
        "frame": None,
        "frame_at": 0.0,
        "res": None,
        "res_at": 0.0,
        "error": None,
    }

    def receive_results():
        try:
            for res in get_info(
                stop, config["tcp"]["host"], config["tcp"]["port"], log_enabled
            ):
                with lock:
                    state.update(res=res, res_at=time.monotonic())
        except Exception as error:
            with lock:
                state["error"] = error
            stop.set()

    def receive_frames():
        try:
            for frame in get_frames(
                source, transport, timeout_seconds * 1000, stop, log_enabled
            ):
                with lock:
                    state.update(frame=frame, frame_at=time.monotonic())
        except Exception as error:
            with lock:
                state["error"] = error
            stop.set()

    workers = [
        threading.Thread(target=fn, daemon=True)
        for fn in (receive_results, receive_frames)
    ]
    for worker in workers:
        worker.start()
    last_display = None
    displayed_frames = deque()
    last_frame_at = None
    try:
        # macOS 的視窗與鍵盤事件留在主執行緒，網路讀取不阻塞 GUI。
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 1280, 720)
        while not stop.is_set():
            with lock:
                frame, frame_at, res, res_at = (
                    state[key] for key in ("frame", "frame_at", "res", "res_at")
                )
            now = time.monotonic()
            # 只計算實際顯示的新影格，更新辨識框或 GUI 重繪不重複計數。
            if frame is None:
                displayed_frames.clear()
            elif frame_at != last_frame_at:
                displayed_frames.append(now)
            last_frame_at = frame_at
            while displayed_frames and now - displayed_frames[0] > 1.0:
                displayed_frames.popleft()
            fps = (
                (len(displayed_frames) - 1) / (now - displayed_frames[0])
                if len(displayed_frames) > 1
                else 0.0
            )
            fresh = res is not None and now - res_at <= RESULT_MAX_AGE
            display_key = (frame_at, res_at, fresh, round(fps, 1))
            if display_key != last_display:
                image = (
                    np.zeros((720, 1280, 3), dtype=np.uint8)
                    if frame is None
                    else frame.copy()
                )
                if frame is None:
                    status = "Waiting for RTSP..."
                elif fresh:
                    draw_detections(image, res)
                    status = f"frame={res.get('frame_id', '?')}  detections={len(res['detections'])}"
                else:
                    status = "Waiting for detections..."
                cv2.putText(
                    image,
                    f"FPS: {fps:.1f}",
                    (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
                cv2.putText(
                    image,
                    status,
                    (16, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow(WINDOW, image)
                last_display = display_key
            if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                break
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    finally:
        stop.set()
        cv2.destroyAllWindows()
        for worker in workers:
            worker.join(timeout=timeout_seconds + 1)
    if state["error"] is not None:
        raise state["error"]


if __name__ == "__main__":
    try:
        render()
    except KeyboardInterrupt:
        print("\n已停止預覽")
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        yaml.YAMLError,
        cv2.error,
    ) as error:
        raise SystemExit(f"錯誤：{error}")
