#!/usr/bin/env python3
# Copyright (c) 2025 - Webcam Streaming Server for LongLive
# Licensed under the Apache License, Version 2.0

"""
WebSocket server that receives webcam frames from a local client,
processes them with LongLive, and streams back generated video.
"""

import argparse
import os
import base64
from typing import Dict, List, Optional
import time

import torch
import numpy as np
import cv2
from flask import Flask, render_template_string
from flask_socketio import SocketIO, emit
from omegaconf import OmegaConf
from einops import rearrange

from utils.misc import set_seed
from utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller
from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline


app = Flask(__name__)
app.config['SECRET_KEY'] = 'longlive-realtime-secret'
socketio = SocketIO(app, cors_allowed_origins="*", max_http_buffer_size=10*1024*1024)


# Global state
class ServerState:
    def __init__(self):
        self.pipeline: Optional[InteractiveCausalInferencePipeline] = None
        self.device: Optional[torch.device] = None
        self.config = None
        self.current_prompt = "A photorealistic scene"
        self.frame_count = 0
        self.start_time = time.time()
        self.processing = False

state = ServerState()


HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>LongLive Realtime Server</title>
    <style>
        body {
            font-family: 'Courier New', monospace;
            background: #000;
            color: #0f0;
            padding: 20px;
            max-width: 1200px;
            margin: 0 auto;
        }
        h1 { color: #0f0; text-align: center; }
        .status { padding: 10px; border: 1px solid #0f0; margin: 10px 0; }
        .connected { color: #0f0; }
        .disconnected { color: #f00; }
        .info { margin: 5px 0; }
        #prompt-input {
            width: 100%;
            padding: 10px;
            background: #111;
            color: #0f0;
            border: 1px solid #0f0;
            font-family: 'Courier New', monospace;
        }
        button {
            padding: 10px 20px;
            background: #0f0;
            color: #000;
            border: none;
            cursor: pointer;
            font-family: 'Courier New', monospace;
            margin: 10px 0;
        }
        button:hover { background: #0a0; }
        #preview { border: 1px solid #0f0; max-width: 100%; }
    </style>
</head>
<body>
    <h1>🎬 LongLive Realtime Server</h1>

    <div class="status">
        <div class="info">Status: <span id="status" class="disconnected">Waiting for client...</span></div>
        <div class="info">Frames received: <span id="frame-count">0</span></div>
        <div class="info">FPS: <span id="fps">0.0</span></div>
        <div class="info">Current prompt: "<span id="current-prompt">{{ prompt }}</span>"</div>
    </div>

    <div>
        <input type="text" id="prompt-input" placeholder="Enter new prompt..." value="A photorealistic scene">
        <button onclick="updatePrompt()">Update Prompt</button>
    </div>

    <div style="margin-top: 20px;">
        <h3>Latest Frame:</h3>
        <img id="preview" src="" alt="No frame yet">
    </div>

    <script src="https://cdn.socket.io/4.5.4/socket.io.min.js"></script>
    <script>
        const socket = io();

        socket.on('connect', () => {
            document.getElementById('status').textContent = 'Connected';
            document.getElementById('status').className = 'connected';
        });

        socket.on('disconnect', () => {
            document.getElementById('status').textContent = 'Disconnected';
            document.getElementById('status').className = 'disconnected';
        });

        socket.on('stats', (data) => {
            document.getElementById('frame-count').textContent = data.frame_count;
            document.getElementById('fps').textContent = data.fps.toFixed(2);
        });

        socket.on('prompt_updated', (data) => {
            document.getElementById('current-prompt').textContent = data.prompt;
        });

        socket.on('frame_preview', (data) => {
            document.getElementById('preview').src = 'data:image/jpeg;base64,' + data.frame;
        });

        function updatePrompt() {
            const prompt = document.getElementById('prompt-input').value;
            socket.emit('update_prompt', {prompt: prompt});
        }
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE, prompt=state.current_prompt)


@socketio.on('connect')
def handle_connect():
    print(f"✓ Client connected")
    emit('prompt_updated', {'prompt': state.current_prompt})


@socketio.on('disconnect')
def handle_disconnect():
    print(f"✗ Client disconnected")


@socketio.on('webcam_frame')
def handle_webcam_frame(data):
    """Receive and process a webcam frame from the client."""
    if state.processing:
        return  # Skip if still processing previous frame

    state.processing = True
    try:
        # Decode base64 image
        img_data = base64.b64decode(data['frame'])
        nparr = np.frombuffer(img_data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        state.frame_count += 1

        # Calculate FPS
        elapsed = time.time() - state.start_time
        fps = state.frame_count / elapsed if elapsed > 0 else 0

        # Send stats back
        socketio.emit('stats', {
            'frame_count': state.frame_count,
            'fps': fps
        })

        # Send frame preview
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        preview_b64 = base64.b64encode(buffer).decode('utf-8')
        socketio.emit('frame_preview', {'frame': preview_b64})

        # TODO: Process with LongLive pipeline
        # latent = encode_frame(frame_rgb)
        # generated = generate_with_prompt(latent, state.current_prompt)
        # Send generated frames back to client

        if state.frame_count % 30 == 0:
            print(f"Received {state.frame_count} frames, FPS: {fps:.2f}")

    except Exception as e:
        print(f"Error processing frame: {e}")
    finally:
        state.processing = False


@socketio.on('update_prompt')
def handle_update_prompt(data):
    """Update the generation prompt."""
    state.current_prompt = data['prompt']
    print(f"\n>>> Updated prompt: '{state.current_prompt}'")
    socketio.emit('prompt_updated', {'prompt': state.current_prompt})


def load_model(config):
    """Load the LongLive model."""
    print("\n" + "="*80)
    print("LOADING LONGLIVE MODEL")
    print("="*80)

    # Setup device
    state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config.seed)

    print(f"Device: {state.device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Initialize pipeline
    print("Initializing pipeline...")
    state.pipeline = InteractiveCausalInferencePipeline(config, device=state.device)

    # Load checkpoint
    if config.generator_ckpt:
        print(f"Loading checkpoint from {config.generator_ckpt}")
        checkpoint_state = torch.load(config.generator_ckpt, map_location="cpu")
        raw_gen_state_dict = checkpoint_state["generator_ema" if config.use_ema else "generator"]

        if config.use_ema:
            def _clean_key(name: str) -> str:
                return name.replace("_fsdp_wrapped_module.", "")
            cleaned_state_dict = {_clean_key(k): v for k, v in raw_gen_state_dict.items()}
            state.pipeline.generator.load_state_dict(cleaned_state_dict, strict=False)
        else:
            state.pipeline.generator.load_state_dict(raw_gen_state_dict)

    # Load LoRA if specified
    if getattr(config, "adapter", None) and getattr(config, "lora_ckpt", None):
        from utils.lora_utils import configure_lora_for_model
        import peft

        print("Applying LoRA...")
        state.pipeline.generator.model = configure_lora_for_model(
            state.pipeline.generator.model,
            model_name="generator",
            lora_config=config.adapter,
            is_main_process=True,
        )

        lora_checkpoint = torch.load(config.lora_ckpt, map_location="cpu")
        if isinstance(lora_checkpoint, dict) and "generator_lora" in lora_checkpoint:
            peft.set_peft_model_state_dict(state.pipeline.generator.model, lora_checkpoint["generator_lora"])
        else:
            peft.set_peft_model_state_dict(state.pipeline.generator.model, lora_checkpoint)
        print("LoRA weights loaded")

    # Move to device
    print(f"Moving model to {state.device} with dtype bfloat16")
    state.pipeline = state.pipeline.to(dtype=torch.bfloat16)
    state.pipeline.generator.to(device=state.device)
    state.pipeline.vae.to(device=state.device)

    print("="*80)
    print("✓ MODEL LOADED SUCCESSFULLY")
    print(f"Denoising steps: {config.denoising_step_list}")
    print(f"Frames per block: {config.num_frame_per_block}")
    print("="*80 + "\n")

    state.config = config


def main():
    parser = argparse.ArgumentParser("LongLive Realtime WebSocket Server")
    parser.add_argument("--config_path", type=str, default="configs/longlive_webcam.yaml",
                        help="Path to the config file")
    parser.add_argument("--host", type=str, default="0.0.0.0",
                        help="Server host")
    parser.add_argument("--port", type=int, default=5000,
                        help="Server port")
    parser.add_argument("--skip_model_load", action="store_true",
                        help="Skip model loading for testing")
    args = parser.parse_args()

    # Load config
    if not os.path.exists(args.config_path):
        print(f"Config file not found: {args.config_path}")
        print("Using default interactive config instead...")
        args.config_path = "configs/longlive_interactive_inference.yaml"

    config = OmegaConf.load(args.config_path)

    # Load model
    if not args.skip_model_load:
        try:
            load_model(config)
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print("Starting server without model (frame receiving only)")

    # Start server
    print("\n" + "="*80)
    print("STARTING WEBSOCKET SERVER")
    print("="*80)
    print(f"Server URL: http://{args.host}:{args.port}")
    print(f"WebSocket endpoint: ws://{args.host}:{args.port}")
    print("\nTo connect from your local machine via SSH tunnel:")
    print(f"  ssh -L {args.port}:localhost:{args.port} user@server")
    print(f"  Then open: http://localhost:{args.port}")
    print("="*80 + "\n")

    socketio.run(app, host=args.host, port=args.port, debug=False, allow_unsafe_werkzeug=True)


if __name__ == "__main__":
    main()
