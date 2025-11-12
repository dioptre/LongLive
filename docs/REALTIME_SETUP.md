# LongLive Real-time Webcam Setup

Complete setup for real-time webcam interaction with FastAPI backend + React frontend.

## Architecture

```
┌─────────────────┐      WebSocket      ┌──────────────────┐
│  React Frontend │ ◄─────────────────► │  FastAPI Backend │
│  (Port 3000)    │                     │   (Port 8000)    │
└─────────────────┘                     └──────────────────┘
        │                                        │
    Webcam Input                          Model in Memory
                                          (Persistent, No Reload)
```

## Features

### Frontend Controls
✅ **Aspect Ratio Presets**:
- Landscape 16:9 (832x468)
- Portrait 9:16 (468x832)
- Square 1:1 (512x512)
- Standard 4:3 (640x480)
- Ultrawide 21:9 (896x384)
- Custom resolution

✅ **Denoising Quality**:
- Ultra Fast (1 step) - ~2x faster
- Fast (2 steps) - balanced ⭐
- Balanced (3 steps)
- Quality (4 steps)

✅ **Advanced Settings**:
- Latent conditioning (on/off + mix ratio)
- Frames per batch (3-24)
- Webcam FPS (8-30)
- Backend queue size (1-5)
- Target output FPS
- Real-time prompt updates

✅ **Statistics Dashboard**:
- Connection status
- Queue size
- Processed/dropped frames
- Drop rate %
- Generation FPS

### Backend Features
✅ **Model Persistence**: Loads once at startup, stays in memory
✅ **Single Connection**: Only 1 WebSocket allowed (prevents conflicts)
✅ **Backend Frame Dropping**: Configurable queue size with intelligent dropping
✅ **OOM Prevention**: Proper memory management with `.eval()`, `requires_grad_(False)`, `torch.no_grad()`
✅ **Dynamic Configuration**: All settings adjustable in real-time
✅ **Latent Conditioning**: Optional temporal consistency across batches

## Installation

### 1. Backend Setup

```bash
cd /workspace/realtime/LongLive

# Install FastAPI dependencies
pip install fastapi uvicorn python-multipart opencv-python-headless

# Verify model files exist
ls -lh longlive_models/models/
# Should see: longlive_base.pt, lora.pt

# Test backend
python backend/app.py
# Should see: "Model loaded successfully" after ~5 minutes
```

### 2. Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm start
# Opens http://localhost:3000
```

### 3. Production Build

```bash
# Frontend
cd frontend
npm run build

# Serve with backend
cd ../backend
# Frontend will be served from FastAPI static files
```

## Usage

### Starting the System

**Terminal 1 - Backend**:
```bash
cd /workspace/realtime/LongLive
source .venv/bin/activate
python backend/app.py
```

**Terminal 2 - Frontend**:
```bash
cd /workspace/realtime/LongLive/frontend
npm start
```

### Using the Interface

1. **Open** http://localhost:3000
2. **Click** "Start Streaming" button
3. **Allow** webcam access when prompted
4. **Adjust** settings in real-time:
   - Change aspect ratio
   - Adjust quality (denoising steps)
   - Modify frames per batch
   - Enable latent conditioning
   - Update prompt
5. **Monitor** statistics for performance
6. **Click** "Stop Streaming" when done

## Configuration Guide

### For Best Performance on A40

**Recommended Settings**:
- Frames per batch: **6**
- Denoising: **Ultra Fast (1 step)**
- Resolution: **640x480 (4:3)**
- Latent conditioning: **OFF**
- Queue size: **2**
- Expected: **~5-7 FPS**

### For Quality (Slower)

**Recommended Settings**:
- Frames per batch: **12**
- Denoising: **Fast (2 steps)**
- Resolution: **832x468 (16:9)**
- Latent conditioning: **ON** (ratio: 0.7)
- Queue size: **1**
- Expected: **~1-2 FPS**

### For B200 GPU

**Recommended Settings**:
- Frames per batch: **6**
- Denoising: **Fast (2 steps)**
- Resolution: **832x468 (16:9)**
- Latent conditioning: **ON** (ratio: 0.7)
- Queue size: **3**
- Expected: **~15-20 FPS** ✨

## API Endpoints

### Health Check
```bash
curl http://localhost:8000/health
```

### Model Info
```bash
curl http://localhost:8000/model/info
```

### WebSocket
```javascript
ws://localhost:8000/ws
```

## Troubleshooting

### "Model not loaded" Error
- Wait 5 minutes for model to load on startup
- Check logs for CUDA OOM errors
- Verify checkpoint files exist

### WebSocket Connection Failed
- Ensure backend is running on port 8000
- Check firewall settings
- Only 1 connection allowed at a time

### Low FPS / High Latency
1. Reduce frames per batch (6 → 3)
2. Use Ultra Fast denoising (1 step)
3. Lower resolution (640x480)
4. Disable latent conditioning
5. Increase queue size (allow more drops)

### CUDA OOM
- Reduce frames per batch
- Lower resolution
- Check GPU memory: `nvidia-smi`
- Restart backend to clear memory

### Dropped Frames
- **This is normal and expected!**
- Backend intelligently drops frames to maintain realtime feel
- High drop rate (>50%) means generation is too slow
- Solutions:
  - Reduce quality settings
  - Lower FPS
  - Increase queue size

## File Structure

```
LongLive/
├── backend/
│   └── app.py                 # FastAPI server (persistent model)
├── frontend/
│   ├── package.json
│   ├── public/
│   │   └── index.html
│   └── src/
│       ├── App.js             # Main React component
│       ├── App.css            # Styling
│       └── index.js
├── configs/
│   └── longlive_webcam.yaml   # Model configuration
└── REALTIME_SETUP.md          # This file
```

## Performance Tips

### 1. Queue Management
- **Small queue (1-2)**: Lower latency, more drops
- **Large queue (3-5)**: Higher latency, fewer drops
- **Sweet spot**: 2 for A40, 3 for B200

### 2. Frame Batching
- **Fewer frames (3-6)**: More responsive, lower throughput
- **More frames (12-24)**: Less responsive, higher throughput
- **Trade-off**: Responsiveness vs efficiency

### 3. Latent Conditioning
- **OFF**: Faster but less consistent
- **ON**: Slower but much better temporal coherence
- **Ratio 0.7**: Good balance (70% previous, 30% new)
- **Only enable on B200** with headroom

### 4. Resolution vs Quality
- **Lower res**: Faster but less detailed
- **Higher quality**: Slower but better results
- **For demos**: Use 640x480 with 1 step
- **For production**: Use 832x468 with 2 steps on B200

## Known Issues & Workarounds

### Issue: First generation is slow
**Cause**: torch.compile overhead
**Workaround**: Warmup happens automatically, subsequent gens are faster

### Issue: Frame order scrambled
**Cause**: WebSocket async nature
**Workaround**: Use `frame_index` in message to reorder

### Issue: Memory leak over time
**Cause**: KV cache accumulation
**Workaround**: Implemented auto-reset on config change

## Next Steps

- [ ] Add recording functionality
- [ ] Implement frame interpolation for smoother output
- [ ] Add multiple prompt scheduling
- [ ] Implement camera switching
- [ ] Add style transfer modes
- [ ] Export generated videos

---

**Status**: ✅ Ready to test
**Last Updated**: 2025-11-12
