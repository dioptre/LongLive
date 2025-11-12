# 🎬 LongLive Realtime Webcam Interaction

Real-time webcam video generation with LongLive using client-server architecture over SSH tunnels.

## 🏗️ Architecture

```
Local Machine (Webcam)  →  SSH Tunnel  →  RunPod Server (A40 GPU)
     [Client]            WebSocket         [LongLive Model]
```

**Key Features:**
- ✅ Aggressive frame dropping for realtime performance
- ✅ WebSocket streaming over SSH tunnel
- ✅ Interactive prompt updates
- ✅ Adjustable denoising steps (2-step for speed)
- ✅ Web UI for monitoring

## 📋 Prerequisites

### On RunPod Server (Already Set Up)
- Python 3.12 with `.venv` virtual environment
- NVIDIA A40 GPU (46GB VRAM)
- PyTorch 2.8.0 + CUDA 12.8
- All dependencies installed

### On Local Machine
- Python 3.8+
- Webcam
- `pip install opencv-python python-socketio[client]`

## 🚀 Quick Start

### Step 1: Download Model Checkpoints (Server)

```bash
cd /workspace/realtime/LongLive
source .venv/bin/activate

# Download Wan2.1-T2V-1.3B base model
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B

# Download LongLive fine-tuned weights
huggingface-cli download Efficient-Large-Model/LongLive --local-dir longlive_models
```

### Step 2: Start Server (RunPod)

```bash
cd /workspace/realtime/LongLive
source .venv/bin/activate

# Start the WebSocket server
python server_realtime.py --host 0.0.0.0 --port 5000

# Or skip model loading for testing connectivity:
python server_realtime.py --skip_model_load
```

The server will print:
```
================================================================================
STARTING WEBSOCKET SERVER
================================================================================
Server URL: http://0.0.0.0:5000
WebSocket endpoint: ws://0.0.0.0:5000

To connect from your local machine via SSH tunnel:
  ssh -L 5000:localhost:5000 user@server
  Then open: http://localhost:5000
================================================================================
```

### Step 3: Create SSH Tunnel (Local Machine)

Open a terminal and create an SSH tunnel to the RunPod server:

```bash
ssh -L 5000:localhost:5000 -L 5001:localhost:5001 user@runpod-server-ip
```

Keep this terminal open while using the system.

### Step 4: Start Webcam Client (Local Machine)

In a **new** terminal on your local machine:

```bash
# Install dependencies (one-time)
pip install opencv-python python-socketio[client]

# Copy client_webcam.py from server to local machine
# Then run:
python client_webcam.py --server http://localhost:5000

# Options:
python client_webcam.py \
    --server http://localhost:5000 \
    --camera 0 \
    --fps 16 \
    --width 832 \
    --height 480
```

### Step 5: Monitor & Update Prompts

Open your browser to `http://localhost:5000` to see:
- Connection status
- Frames received
- FPS stats
- Prompt input field

Type a new prompt and click "Update Prompt" to change the generation in realtime!

## 🎛️ Configuration

### Server Config (`configs/longlive_webcam.yaml`)

```yaml
# Fast denoising for realtime (2 steps instead of 4)
denoising_step_list:
- 1000
- 500

# Generation settings
num_frame_per_block: 3
num_output_frames: 48  # 3 seconds at 16 FPS

# Model paths
generator_ckpt: longlive_models/models/longlive_base.pt
lora_ckpt: longlive_models/models/lora.pt
```

### Client Options

```bash
--server URL        # Server URL (default: http://localhost:5000)
--camera ID         # Webcam device ID (default: 0)
--fps FPS           # Target FPS (default: 16)
--width WIDTH       # Frame width (default: 832)
--height HEIGHT     # Frame height (default: 480)
```

## 📊 Performance Tips

### Realtime Frame Dropping
The client automatically drops frames to maintain realtime performance:
- **Queue size = 1**: Only the latest frame is kept
- Dropped frames are tracked and logged every 60 frames
- Server skips processing if previous frame not done

### Expected Performance (A40 GPU)
- **Capture FPS**: ~16 FPS
- **Send FPS**: ~12-15 FPS (with drops)
- **Generation FPS**: ~10-12 FPS (2-step denoising)
- **Drop Rate**: ~10-20% (acceptable for realtime)

### Optimization Ideas
1. **Reduce denoising steps**: 1 step = `[1000]` (fastest, lower quality)
2. **Reduce resolution**: 640x360 instead of 832x480
3. **Lower FPS**: 8-12 FPS instead of 16
4. **Batch processing**: Process every Nth frame only

## 🐛 Troubleshooting

### "Failed to connect" Error
```bash
# Check SSH tunnel is running
ps aux | grep ssh

# Verify server is listening
curl http://localhost:5000
```

### "Failed to open webcam" Error
```bash
# List available webcams
ls /dev/video*

# Try different camera IDs
python client_webcam.py --camera 1
```

### Low FPS / High Latency
1. Reduce resolution: `--width 640 --height 360`
2. Lower FPS: `--fps 12`
3. Check network: `ping runpod-server-ip`
4. Monitor GPU: `nvidia-smi -l 1`

### Model Not Found
```bash
# Verify checkpoint paths
ls -lh longlive_models/models/
ls -lh wan_models/Wan2.1-T2V-1.3B/

# Re-download if needed
huggingface-cli download Efficient-Large-Model/LongLive --local-dir longlive_models
```

## 📁 File Structure

```
LongLive/
├── server_realtime.py          # WebSocket server (runs on RunPod)
├── client_webcam.py            # Webcam client (runs locally)
├── configs/
│   └── longlive_webcam.yaml    # Server configuration
├── longlive_models/            # Downloaded model weights
│   └── models/
│       ├── longlive_base.pt
│       └── lora.pt
├── wan_models/                 # Base Wan model
│   └── Wan2.1-T2V-1.3B/
└── .venv/                      # Python virtual environment
```

## 🎯 Example Prompts

Try these prompts for best results:

```
A person walking through a futuristic city at sunset, photorealistic style

A cat playing with a ball of yarn on a wooden floor, natural lighting

Ocean waves crashing on a beach at dawn, cinematic wide shot

A robot arm assembling electronic components, industrial setting

Cherry blossoms falling in a Japanese garden, serene atmosphere
```

**Pro tip**: Include subject + action + environment + style for best coherence!

## 🔧 Advanced: Custom Denoising Steps

Edit `configs/longlive_webcam.yaml`:

```yaml
# Ultra-fast (1 step) - lowest quality
denoising_step_list: [1000]

# Fast (2 steps) - balanced - DEFAULT
denoising_step_list: [1000, 500]

# Medium (3 steps) - better quality
denoising_step_list: [1000, 750, 500]

# Slow (4 steps) - best quality
denoising_step_list: [1000, 750, 500, 250]
```

## 📝 Notes

- Model loading takes ~30 seconds on first start
- Generation quality improves with more denoising steps (but slower)
- Frame dropping is **intentional** for realtime performance
- SSH tunnel must stay open during operation
- Press 'q' in webcam window to quit client

## 🆘 Support

For issues with:
- **LongLive model**: https://github.com/NVlabs/LongLive/issues
- **This setup**: Check logs in terminal output

---

**Happy real-time video generation! 🎬**
