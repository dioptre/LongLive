"""
LongLive Real-time Webcam Backend
FastAPI + WebSocket server with persistent model loading
"""

import asyncio
import base64
import io
import logging
import sys
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from queue import Queue, Full
import threading

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from omegaconf import OmegaConf
import cv2

from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
@dataclass
class GenerationConfig:
    """Configuration for video generation"""
    num_frames: int = 6  # Frames per generation batch
    denoising_steps: list = None  # [1000, 500] for 2-step, [1000] for 1-step
    resolution: tuple = (480, 832)  # (H, W)
    fps: int = 16
    use_latent_conditioning: bool = False
    latent_mix_ratio: float = 0.7  # Weight for previous latent vs new frame
    max_queue_size: int = 2  # Drop frames if queue exceeds this

    def __post_init__(self):
        if self.denoising_steps is None:
            self.denoising_steps = [1000, 500]


class ModelManager:
    """Singleton model manager - loads model once and keeps in memory"""
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        self.pipeline = None
        self.device = None
        self.config = None
        self.last_latent = None
        self._initialized = True
        logger.info("ModelManager initialized")

    def load_model(self, config_path: str = "configs/longlive_webcam.yaml"):
        """Load model into memory (only called once at startup)"""
        if self.pipeline is not None:
            logger.info("Model already loaded, skipping")
            return

        logger.info(f"Loading model from {config_path}...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = OmegaConf.load(config_path)

        # Initialize pipeline
        self.pipeline = InteractiveCausalInferencePipeline(
            self.config, device=self.device
        )

        # Load checkpoint
        if self.config.generator_ckpt:
            checkpoint_state = torch.load(
                self.config.generator_ckpt, map_location="cpu"
            )
            raw_gen_state_dict = checkpoint_state[
                "generator_ema" if self.config.use_ema else "generator"
            ]

            if self.config.use_ema:
                def _clean_key(name: str) -> str:
                    return name.replace("_fsdp_wrapped_module.", "")
                cleaned_state_dict = {
                    _clean_key(k): v for k, v in raw_gen_state_dict.items()
                }
                self.pipeline.generator.load_state_dict(
                    cleaned_state_dict, strict=False
                )
            else:
                self.pipeline.generator.load_state_dict(raw_gen_state_dict)

        # Load LoRA if specified
        if getattr(self.config, "adapter", None) and getattr(
            self.config, "lora_ckpt", None
        ):
            from utils.lora_utils import configure_lora_for_model
            import peft

            self.pipeline.generator.model = configure_lora_for_model(
                self.pipeline.generator.model,
                model_name="generator",
                lora_config=self.config.adapter,
                is_main_process=True,
            )

            lora_checkpoint = torch.load(
                self.config.lora_ckpt, map_location="cpu"
            )
            if isinstance(lora_checkpoint, dict) and "generator_lora" in lora_checkpoint:
                peft.set_peft_model_state_dict(
                    self.pipeline.generator.model,
                    lora_checkpoint["generator_lora"]
                )
            else:
                peft.set_peft_model_state_dict(
                    self.pipeline.generator.model, lora_checkpoint
                )

        # Move to device and optimize
        self.pipeline = self.pipeline.to(dtype=torch.bfloat16)
        self.pipeline.generator.to(device=self.device).eval()
        self.pipeline.vae.to(device=self.device).eval()
        self.pipeline.generator.requires_grad_(False)
        self.pipeline.vae.requires_grad_(False)

        # Clear CUDA cache
        torch.cuda.empty_cache()

        logger.info(f"✓ Model loaded successfully on {self.device}")
        logger.info(f"✓ GPU Memory: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    def generate(
        self,
        prompt: str,
        gen_config: GenerationConfig,
        webcam_frame: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Generate video frames"""
        if self.pipeline is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Prepare noise/latent
        latent_channels = 16
        vae_scale_factor = 8
        noise_shape = (
            1,  # batch size
            gen_config.num_frames,
            latent_channels,
            gen_config.resolution[0] // vae_scale_factor,
            gen_config.resolution[1] // vae_scale_factor,
        )

        with torch.no_grad():
            # Latent conditioning logic
            if gen_config.use_latent_conditioning and self.last_latent is not None:
                if webcam_frame is not None:
                    # Encode webcam frame
                    webcam_tensor = self._preprocess_frame(
                        webcam_frame, gen_config.resolution
                    )
                    webcam_latent = self.pipeline.vae.encode_to_latent(
                        webcam_tensor
                    )

                    # Mix with previous latent
                    init_noise = (
                        gen_config.latent_mix_ratio * self.last_latent +
                        (1 - gen_config.latent_mix_ratio) * webcam_latent
                    )
                else:
                    # Use previous latent only
                    init_noise = self.last_latent
            else:
                # Random noise
                init_noise = torch.randn(
                    noise_shape, device=self.device, dtype=torch.bfloat16
                )

            # Update denoising steps if changed
            self._update_denoising_steps(gen_config.denoising_steps)

            # Generate
            video = self.pipeline.inference(
                noise=init_noise,
                text_prompts_list=[[prompt]],
                switch_frame_indices=[],
            )

            # Save last frame latent for next iteration
            if gen_config.use_latent_conditioning:
                self.last_latent = video[:, -1:, :, :, :]  # Keep last frame

        # Convert to numpy (B, F, C, H, W) -> (F, H, W, C)
        video_np = video[0].cpu().numpy()  # (F, C, H, W)
        video_np = video_np.transpose(0, 2, 3, 1)  # (F, H, W, C)
        video_np = (video_np * 127.5 + 127.5).clip(0, 255).astype(np.uint8)

        return video_np

    def _preprocess_frame(
        self, frame: np.ndarray, target_resolution: tuple
    ) -> torch.Tensor:
        """Preprocess webcam frame for VAE encoding"""
        # Resize
        frame = cv2.resize(frame, (target_resolution[1], target_resolution[0]))

        # Normalize to [-1, 1]
        frame = frame.astype(np.float32) / 127.5 - 1.0

        # Convert to tensor (H, W, C) -> (1, C, 1, H, W) for VAE
        frame = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        frame = frame.to(device=self.device, dtype=torch.bfloat16)

        return frame

    def _update_denoising_steps(self, steps: list):
        """Update denoising steps if changed"""
        current_steps = self.pipeline.denoising_step_list.tolist()
        if current_steps != steps:
            logger.info(f"Updating denoising steps: {current_steps} -> {steps}")
            self.pipeline.denoising_step_list = torch.tensor(
                steps, dtype=torch.long
            )
            if self.config.warp_denoising_step:
                timesteps = torch.cat((
                    self.pipeline.scheduler.timesteps.cpu(),
                    torch.tensor([0], dtype=torch.float32)
                ))
                self.pipeline.denoising_step_list = timesteps[
                    1000 - self.pipeline.denoising_step_list
                ]

    def reset_latent_cache(self):
        """Reset latent conditioning cache"""
        self.last_latent = None
        logger.info("Latent cache reset")


# FastAPI app
app = FastAPI(title="LongLive Webcam Backend")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model manager
model_manager = ModelManager()

# Active connection tracking (only 1 allowed)
active_websocket: Optional[WebSocket] = None
active_lock = threading.Lock()


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    logger.info("Starting server...")
    model_manager.load_model()
    logger.info("Server ready!")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model_manager.pipeline is not None,
        "device": str(model_manager.device) if model_manager.device else None,
        "gpu_memory_gb": (
            torch.cuda.memory_allocated() / 1024**3
            if torch.cuda.is_available()
            else 0
        ),
    }


@app.get("/model/info")
async def model_info():
    """Get model information"""
    if model_manager.pipeline is None:
        return {"error": "Model not loaded"}

    return {
        "model_name": model_manager.config.model_name,
        "num_frame_per_block": model_manager.config.num_frame_per_block,
        "denoising_steps": model_manager.config.denoising_step_list.tolist(),
        "resolution": [
            model_manager.config.webcam_resolution[0],
            model_manager.config.webcam_resolution[1],
        ],
        "device": str(model_manager.device),
    }


class FrameQueue:
    """Thread-safe frame queue with backend dropping"""
    def __init__(self, maxsize: int = 2):
        self.queue = Queue(maxsize=maxsize)
        self.dropped_count = 0
        self.processed_count = 0

    def put(self, item, timeout: float = 0.001):
        """Put item in queue, drop if full"""
        try:
            self.queue.put_nowait(item)
        except Full:
            self.dropped_count += 1
            # Drop oldest, add new
            try:
                self.queue.get_nowait()
                self.queue.put_nowait(item)
            except:
                pass

    def get(self, block=True, timeout=None):
        """Get item from queue"""
        item = self.queue.get(block=block, timeout=timeout)
        self.processed_count += 1
        return item

    def get_stats(self):
        """Get queue statistics"""
        return {
            "queue_size": self.queue.qsize(),
            "dropped_frames": self.dropped_count,
            "processed_frames": self.processed_count,
            "drop_rate": (
                self.dropped_count / (self.dropped_count + self.processed_count)
                if (self.dropped_count + self.processed_count) > 0
                else 0
            ),
        }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time streaming"""
    global active_websocket

    # Check if connection already active
    with active_lock:
        if active_websocket is not None:
            await websocket.close(code=1008, reason="Only one connection allowed")
            return
        active_websocket = websocket

    await websocket.accept()
    logger.info("WebSocket connected")

    # Initialize state
    gen_config = GenerationConfig()
    frame_queue = FrameQueue(maxsize=gen_config.max_queue_size)
    current_prompt = "A person in front of camera, photorealistic"

    try:
        # Send initial config
        await websocket.send_json({
            "type": "config",
            "data": {
                "num_frames": gen_config.num_frames,
                "denoising_steps": gen_config.denoising_steps,
                "resolution": gen_config.resolution,
                "fps": gen_config.fps,
                "use_latent_conditioning": gen_config.use_latent_conditioning,
                "max_queue_size": gen_config.max_queue_size,
            }
        })

        while True:
            # Receive message
            message = await websocket.receive_json()
            msg_type = message.get("type")

            if msg_type == "frame":
                # Decode frame
                frame_data = base64.b64decode(message["data"])
                nparr = np.frombuffer(frame_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Add to queue (backend dropping)
                frame_queue.put(frame_rgb)

                # Try to get frame and process
                if not frame_queue.queue.empty():
                    process_frame = frame_queue.get(block=False)

                    # Generate video
                    video_frames = model_manager.generate(
                        prompt=current_prompt,
                        gen_config=gen_config,
                        webcam_frame=process_frame if gen_config.use_latent_conditioning else None,
                    )

                    # Send each frame back
                    for i, frame in enumerate(video_frames):
                        # Encode frame as JPEG
                        _, buffer = cv2.imencode(
                            '.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 85]
                        )
                        frame_b64 = base64.b64encode(buffer).decode('utf-8')

                        await websocket.send_json({
                            "type": "generated_frame",
                            "data": frame_b64,
                            "frame_index": i,
                            "total_frames": len(video_frames),
                        })

                    # Send stats
                    stats = frame_queue.get_stats()
                    await websocket.send_json({
                        "type": "stats",
                        "data": stats
                    })

            elif msg_type == "config":
                # Update configuration
                data = message["data"]
                if "num_frames" in data:
                    gen_config.num_frames = data["num_frames"]
                if "denoising_steps" in data:
                    gen_config.denoising_steps = data["denoising_steps"]
                if "resolution" in data:
                    gen_config.resolution = tuple(data["resolution"])
                if "use_latent_conditioning" in data:
                    gen_config.use_latent_conditioning = data["use_latent_conditioning"]
                    if not gen_config.use_latent_conditioning:
                        model_manager.reset_latent_cache()
                if "latent_mix_ratio" in data:
                    gen_config.latent_mix_ratio = data["latent_mix_ratio"]
                if "max_queue_size" in data:
                    old_size = gen_config.max_queue_size
                    gen_config.max_queue_size = data["max_queue_size"]
                    frame_queue = FrameQueue(maxsize=gen_config.max_queue_size)

                logger.info(f"Config updated: {data}")
                await websocket.send_json({
                    "type": "config_updated",
                    "data": data
                })

            elif msg_type == "prompt":
                # Update prompt
                current_prompt = message["data"]
                logger.info(f"Prompt updated: {current_prompt}")
                await websocket.send_json({
                    "type": "prompt_updated",
                    "data": current_prompt
                })

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
    finally:
        with active_lock:
            active_websocket = None
        # Reset latent cache on disconnect
        model_manager.reset_latent_cache()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8005, log_level="info")
