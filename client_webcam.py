#!/usr/bin/env python3
# Copyright (c) 2025 - Webcam Client for LongLive
# Licensed under the Apache License, Version 2.0

"""
Webcam client that captures frames locally and streams them to the server.
Prioritizes realtime performance by dropping frames when needed.
"""

import argparse
import base64
import time
import threading
import queue

import cv2
import numpy as np
import socketio


class WebcamClient:
    """Webcam client with aggressive frame dropping for realtime performance."""

    def __init__(self, server_url, camera_id=0, target_fps=16, resolution=(480, 832)):
        self.server_url = server_url
        self.camera_id = camera_id
        self.target_fps = target_fps
        self.resolution = resolution  # (H, W)

        # Socket.IO client
        self.sio = socketio.Client()
        self.connected = False

        # Frame queue with size 1 - only keep latest frame!
        self.frame_queue = queue.Queue(maxsize=1)

        # Stats
        self.frames_captured = 0
        self.frames_sent = 0
        self.frames_dropped = 0
        self.start_time = None

        # Setup socket.IO handlers
        self._setup_handlers()

    def _setup_handlers(self):
        """Setup socket.IO event handlers."""

        @self.sio.event
        def connect():
            self.connected = True
            print("✓ Connected to server")

        @self.sio.event
        def disconnect():
            self.connected = False
            print("✗ Disconnected from server")

        @self.sio.on('stats')
        def on_stats(data):
            if self.frames_sent % 30 == 0:
                print(f"Server stats - Frames: {data['frame_count']}, FPS: {data['fps']:.2f}")

        @self.sio.on('prompt_updated')
        def on_prompt_updated(data):
            print(f"\n>>> Prompt updated to: '{data['prompt']}'")

    def capture_frames(self):
        """Capture frames from webcam in a separate thread."""
        cap = cv2.VideoCapture(self.camera_id)

        if not cap.isOpened():
            raise RuntimeError(f"Failed to open webcam {self.camera_id}")

        # Set capture properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[1])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[0])
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        print(f"✓ Webcam opened: {self.resolution[1]}x{self.resolution[0]} @ {self.target_fps}fps")

        frame_interval = 1.0 / self.target_fps
        last_capture_time = time.time()

        try:
            while True:
                current_time = time.time()

                # Capture at target FPS
                if current_time - last_capture_time >= frame_interval:
                    ret, frame = cap.read()
                    if ret:
                        # Resize to target resolution
                        frame = cv2.resize(frame, (self.resolution[1], self.resolution[0]))

                        self.frames_captured += 1

                        # Drop frame if queue is full (aggressive dropping)
                        try:
                            self.frame_queue.put_nowait(frame)
                        except queue.Full:
                            # Drop oldest frame and add new one
                            try:
                                self.frame_queue.get_nowait()
                                self.frames_dropped += 1
                            except:
                                pass
                            try:
                                self.frame_queue.put_nowait(frame)
                            except:
                                pass

                        last_capture_time = current_time

                        # Show local preview
                        cv2.imshow('Local Webcam', frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                else:
                    time.sleep(0.001)

        finally:
            cap.release()
            cv2.destroyAllWindows()

    def send_frames(self):
        """Send frames to server (only the latest!)."""
        self.start_time = time.time()

        while True:
            try:
                # Get latest frame (non-blocking)
                frame = self.frame_queue.get(timeout=0.1)

                # Only send if connected
                if self.connected:
                    # Encode frame as JPEG
                    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    frame_b64 = base64.b64encode(buffer).decode('utf-8')

                    # Send via websocket
                    self.sio.emit('webcam_frame', {
                        'frame': frame_b64,
                        'timestamp': time.time()
                    })

                    self.frames_sent += 1

                    # Print stats
                    if self.frames_sent % 60 == 0:
                        elapsed = time.time() - self.start_time
                        capture_fps = self.frames_captured / elapsed if elapsed > 0 else 0
                        send_fps = self.frames_sent / elapsed if elapsed > 0 else 0
                        drop_rate = (self.frames_dropped / self.frames_captured * 100) if self.frames_captured > 0 else 0

                        print(f"\n📊 CLIENT STATS:")
                        print(f"   Captured: {self.frames_captured} frames ({capture_fps:.2f} fps)")
                        print(f"   Sent: {self.frames_sent} frames ({send_fps:.2f} fps)")
                        print(f"   Dropped: {self.frames_dropped} frames ({drop_rate:.1f}%)\n")

            except queue.Empty:
                time.sleep(0.001)
            except Exception as e:
                print(f"Error sending frame: {e}")
                time.sleep(0.1)

    def run(self):
        """Start the webcam client."""
        print("\n" + "="*80)
        print("LONGLIVE WEBCAM CLIENT")
        print("="*80)
        print(f"Server: {self.server_url}")
        print(f"Camera: {self.camera_id}")
        print(f"Target FPS: {self.target_fps}")
        print(f"Resolution: {self.resolution[1]}x{self.resolution[0]}")
        print("\nPress 'q' in the webcam window to quit")
        print("="*80 + "\n")

        # Connect to server
        print("Connecting to server...")
        try:
            self.sio.connect(self.server_url, wait_timeout=10)
        except Exception as e:
            print(f"Failed to connect: {e}")
            return

        # Start capture thread
        capture_thread = threading.Thread(target=self.capture_frames, daemon=True)
        capture_thread.start()

        # Start send thread (main thread)
        try:
            self.send_frames()
        except KeyboardInterrupt:
            print("\n\nStopping...")
        finally:
            self.sio.disconnect()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser("LongLive Webcam Client")
    parser.add_argument("--server", type=str, default="http://localhost:5000",
                        help="Server URL (use localhost if SSH tunneling)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Webcam device ID")
    parser.add_argument("--fps", type=int, default=16,
                        help="Target FPS")
    parser.add_argument("--width", type=int, default=832,
                        help="Frame width")
    parser.add_argument("--height", type=int, default=480,
                        help="Frame height")
    args = parser.parse_args()

    client = WebcamClient(
        server_url=args.server,
        camera_id=args.camera,
        target_fps=args.fps,
        resolution=(args.height, args.width)
    )

    client.run()


if __name__ == "__main__":
    main()
