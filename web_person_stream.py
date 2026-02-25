import argparse
import threading
import time
import cv2
import numpy as np
from flask import Flask, Response

from modules.camera_config import CameraConfig
from modules.object_detector import ObjectDetector

def parse_args():
    parser = argparse.ArgumentParser(description="Person detection web stream")
    parser.add_argument("--model-path", required=True, type=str, help="Path to the detection model (.onnx or .rknn)")
    parser.add_argument("--anchors", type=str, default='./anchors_yolov5.txt', help='Path to the anchors file')
    parser.add_argument("--host", default="0.0.0.0", help="Host for the web server")
    parser.add_argument("--port", default=8080, type=int, help="Port for the web server")
    return parser.parse_args()

# Frame processing thread

def debugging():
    import debugpy
    debugpy.listen(("0.0.0.0", 5678))
    print("Waiting for debugger attach...")
    debugpy.wait_for_client()

class FPSCounter:
    def __init__(self):
        self.last = time.time()
        self.fps = 0.0

    def update(self):
        now = time.time()
        dt = now - self.last
        self.last = now
        if dt > 0:
            self.fps = 1.0 / dt
        return self.fps

class DetectionPipeline:
    def __init__(self, args):
        self.camera = CameraConfig()
        self.detector = ObjectDetector(args)
        self.lock = threading.Lock()
        self.latest_frame = None
        self.running = True
        self.fps = FPSCounter()

    def tile_frames(self, frames):
        if len(frames) == 1:
            return frames[0]

        h, w, _ = frames[0].shape
        cols = int(np.ceil(np.sqrt(len(frames))))
        rows = int(np.ceil(len(frames)/ cols))

        canvas = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)

        for idx, frame in enumerate(frames):
            r = idx // cols
            c = idx % cols
            canvas[r*h:(r+1)*h, c*w:(c+1)*w] = frame

        return canvas

    def shutdown(self):
        self.running = False
        if self.camera:
            self.camera.running = False
            self.camera.cleanup()
        print("Shutting down the system")
    
    def run(self):
        while self.running:
            if not self.camera.caps:
                self.camera.caps = self.camera.initialize_camera()
                time.sleep(0.5)
                continue

            frames = []
            for i, cap in enumerate(self.camera.caps):
                cam_idx = self.camera.detected_cameras[i]
                frame = self.camera.frame_processing(cap, cam_idx)
                if frame is not None:
                    frames.append(frame)

            if not frames:
                continue

            annotated_frame = self.detector.run(frames)
            if not annotated_frame:
                continue
            tiled = self.tile_frames(annotated_frame)

            fps = self.fps.update()
            cv2.putText(
                tiled,
                f"FPS: {fps:.2f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2
            )

            with self.lock:
                self.latest_frame = tiled


    def get_frame(self):
        with self.lock:
           return self.latest_frame 

def create_app(pipeline):
    app = Flask(__name__)

    def generate():
        while True:
            frame = pipeline.get_frame()
            if frame is None:
                time.sleep(0.1)
                continue

            ret, jpeg = cv2.imencode(".jpg", frame)
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jbeg\r\n\r\n" +
                jpeg.tobytes() +
                b"\r\n"
            )

    @app.route("/")
    def index():
        return """
        <html>
        <head><title>Object Detector Stream</title></head>
        <body>
            <h2>Object Detection - Radxa Rock 5C Lite</h2>
            <img src="/stream">
        </body>
        </html>
        """

    @app.route("/stream")
    def stream():
        return Response(
            generate(),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    return app

def benchmark(fn, iters=100):
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1000 / iters

def main():
    # debugging()
    try:
        args = parse_args()

        pipeline = DetectionPipeline(args)

        t = threading.Thread(target=pipeline.run, daemon=True)
        t.start()

        app = create_app(pipeline)
        app.run(host=args.host, port=args.port, threaded=True)

    except KeyboardInterrupt:
        pipeline.shutdown()

if __name__ == "__main__":
    main()