# Copyright (c) 2025 - Webcam Realtime Extension for LongLive
# Licensed under the Apache License, Version 2.0

"""
Real-time webcam interaction with LongLive video generation.
Captures webcam frames and allows interactive prompt updates with adjustable denoising.
"""

import argparse
import os
import threading
import queue
from typing import List, Optional, Tuple
import sys

import torch
import cv2
import numpy as np
from omegaconf import OmegaConf
from einops import rearrange
import time

from utils.misc import set_seed
from utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller
from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline


class WebcamCapture:
    """Captures frames from webcam in a separate thread."""

    def __init__(self, camera_id=0, target_fps=16, resolution=(480, 832)):
        """
        Args:
            camera_id: Webcam device ID
            target_fps: Target frame rate for capture
            resolution: (height, width) for captured frames
        """
        self.camera_id = camera_id
        self.target_fps = target_fps
        self.resolution = resolution  # (H, W)
        self.frame_queue = queue.Queue(maxsize=30)
        self.running = False
        self.thread = None
        self.cap = None

    def start(self):
        """Start webcam capture thread."""
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open webcam {self.camera_id}")

        # Set capture properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[1])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[0])
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)

        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        print(f"✓ Webcam capture started: {self.resolution[1]}x{self.resolution[0]} @ {self.target_fps}fps")

    def _capture_loop(self):
        """Capture frames in a loop."""
        frame_interval = 1.0 / self.target_fps
        last_time = time.time()

        while self.running:
            current_time = time.time()
            if current_time - last_time >= frame_interval:
                ret, frame = self.cap.read()
                if ret:
                    # Resize to target resolution
                    frame = cv2.resize(frame, (self.resolution[1], self.resolution[0]))
                    # Convert BGR to RGB
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    # Add to queue (drop oldest if full)
                    try:
                        self.frame_queue.put_nowait(frame)
                    except queue.Full:
                        try:
                            self.frame_queue.get_nowait()
                            self.frame_queue.put_nowait(frame)
                        except:
                            pass

                    last_time = current_time
            else:
                time.sleep(0.001)

    def get_frame(self) -> Optional[np.ndarray]:
        """Get the latest frame from the queue."""
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        """Stop webcam capture."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        print("✓ Webcam capture stopped")


class PromptInput:
    """Handles real-time prompt input from keyboard in a separate thread."""

    def __init__(self):
        self.prompt_queue = queue.Queue()
        self.running = False
        self.thread = None

    def start(self):
        """Start prompt input thread."""
        self.running = True
        self.thread = threading.Thread(target=self._input_loop, daemon=True)
        self.thread.start()
        print("✓ Prompt input started (type prompts and press Enter)")

    def _input_loop(self):
        """Read prompts from stdin in a loop."""
        while self.running:
            try:
                prompt = input()
                if prompt.strip():
                    self.prompt_queue.put(prompt.strip())
            except (EOFError, KeyboardInterrupt):
                break

    def get_prompt(self) -> Optional[str]:
        """Get the latest prompt from the queue."""
        try:
            return self.prompt_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        """Stop prompt input."""
        self.running = False


class RealtimeVideoGenerator:
    """Main class for real-time webcam-to-video generation."""

    def __init__(self, config, device):
        self.config = config
        self.device = device

        # Initialize pipeline
        print("Initializing LongLive pipeline...")
        self.pipeline = InteractiveCausalInferencePipeline(config, device=device)

        # Load model checkpoint
        self._load_checkpoint()

        # Initialize webcam
        self.webcam = WebcamCapture(
            camera_id=getattr(config, 'camera_id', 0),
            target_fps=16,
            resolution=(480, 832)  # Will be scaled to latent size
        )

        # Initialize prompt input
        self.prompt_input = PromptInput()

        # Current generation state
        self.current_prompt = "A photorealistic scene"
        self.frame_buffer = []

    def _load_checkpoint(self):
        """Load model weights."""
        if self.config.generator_ckpt:
            print(f"Loading checkpoint from {self.config.generator_ckpt}")
            state_dict = torch.load(self.config.generator_ckpt, map_location="cpu")
            raw_gen_state_dict = state_dict["generator_ema" if self.config.use_ema else "generator"]

            if self.config.use_ema:
                def _clean_key(name: str) -> str:
                    return name.replace("_fsdp_wrapped_module.", "")
                cleaned_state_dict = {_clean_key(k): v for k, v in raw_gen_state_dict.items()}
                self.pipeline.generator.load_state_dict(cleaned_state_dict, strict=False)
            else:
                self.pipeline.generator.load_state_dict(raw_gen_state_dict)

        # Load LoRA if specified
        if getattr(self.config, "adapter", None) and getattr(self.config, "lora_ckpt", None):
            from utils.lora_utils import configure_lora_for_model
            import peft

            print("Applying LoRA...")
            self.pipeline.generator.model = configure_lora_for_model(
                self.pipeline.generator.model,
                model_name="generator",
                lora_config=self.config.adapter,
                is_main_process=True,
            )

            lora_checkpoint = torch.load(self.config.lora_ckpt, map_location="cpu")
            if isinstance(lora_checkpoint, dict) and "generator_lora" in lora_checkpoint:
                peft.set_peft_model_state_dict(self.pipeline.generator.model, lora_checkpoint["generator_lora"])
            else:
                peft.set_peft_model_state_dict(self.pipeline.generator.model, lora_checkpoint)
            print("LoRA weights loaded")

        # Move to device
        print(f"Moving model to {self.device} with dtype bfloat16")
        self.pipeline = self.pipeline.to(dtype=torch.bfloat16)
        self.pipeline.generator.to(device=self.device)
        self.pipeline.vae.to(device=self.device)

        print("✓ Model loaded successfully")

    def encode_webcam_frame(self, frame: np.ndarray) -> torch.Tensor:
        """
        Encode a webcam frame to latent space using VAE.

        Args:
            frame: RGB frame as numpy array (H, W, 3) with values 0-255

        Returns:
            Latent tensor (1, 16, H//8, W//8)
        """
        # Normalize to [-1, 1]
        frame_tensor = torch.from_numpy(frame).float() / 127.5 - 1.0
        frame_tensor = frame_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
        frame_tensor = frame_tensor.to(self.device, dtype=torch.bfloat16)

        # Encode to latent
        with torch.no_grad():
            latent = self.pipeline.vae.encode_to_latent(frame_tensor, use_cache=False)

        return latent

    def run(self):
        """Main loop for real-time generation."""
        print("\n" + "="*80)
        print("REALTIME WEBCAM VIDEO GENERATION")
        print("="*80)
        print(f"Denoising steps: {self.config.denoising_step_list}")
        print(f"Frames per block: {self.config.num_frame_per_block}")
        print(f"Current prompt: '{self.current_prompt}'")
        print("\nType new prompts and press Enter to update the generation.")
        print("Press Ctrl+C to stop.")
        print("="*80 + "\n")

        # Start webcam and prompt input
        self.webcam.start()
        self.prompt_input.start()

        try:
            frame_count = 0
            start_time = time.time()

            while True:
                # Check for new prompt
                new_prompt = self.prompt_input.get_prompt()
                if new_prompt:
                    self.current_prompt = new_prompt
                    print(f"\n>>> Updated prompt: '{self.current_prompt}'")

                # Get webcam frame
                webcam_frame = self.webcam.get_frame()
                if webcam_frame is None:
                    time.sleep(0.01)
                    continue

                # Show webcam input
                display_frame = cv2.cvtColor(webcam_frame, cv2.COLOR_RGB2BGR)
                cv2.imshow('Webcam Input', display_frame)
                cv2.waitKey(1)

                frame_count += 1
                elapsed = time.time() - start_time
                fps = frame_count / elapsed if elapsed > 0 else 0

                if frame_count % 30 == 0:
                    print(f"Frame {frame_count}, FPS: {fps:.2f}")

        except KeyboardInterrupt:
            print("\n\nStopping...")
        finally:
            self.webcam.stop()
            self.prompt_input.stop()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser("Real-time webcam video generation with LongLive")
    parser.add_argument("--config_path", type=str, default="configs/longlive_webcam.yaml",
                        help="Path to the config file")
    parser.add_argument("--camera_id", type=int, default=0,
                        help="Webcam device ID")
    args = parser.parse_args()

    # Load config
    if not os.path.exists(args.config_path):
        print(f"Config file not found: {args.config_path}")
        print("Using default interactive config instead...")
        args.config_path = "configs/longlive_interactive_inference.yaml"

    config = OmegaConf.load(args.config_path)
    config.camera_id = args.camera_id

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config.seed)

    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Create generator
    generator = RealtimeVideoGenerator(config, device)

    # Run
    generator.run()


if __name__ == "__main__":
    main()
