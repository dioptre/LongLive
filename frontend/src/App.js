import React, { useState, useRef, useEffect, useCallback } from 'react';
import './App.css';

// Aspect ratio presets
const ASPECT_RATIOS = {
  '16:9': { width: 832, height: 468, label: 'Landscape (16:9)' },
  '9:16': { width: 468, height: 832, label: 'Portrait (9:16)' },
  '1:1': { width: 512, height: 512, label: 'Square (1:1)' },
  '4:3': { width: 640, height: 480, label: 'Standard (4:3)' },
  '21:9': { width: 896, height: 384, label: 'Ultrawide (21:9)' },
  'custom': { width: 640, height: 480, label: 'Custom' }
};

// Denoising presets
const DENOISING_PRESETS = {
  'ultra_fast': { steps: [1000], label: 'Ultra Fast (1 step)' },
  'fast': { steps: [1000, 500], label: 'Fast (2 steps)' },
  'balanced': { steps: [1000, 750, 500], label: 'Balanced (3 steps)' },
  'quality': { steps: [1000, 750, 500, 250], label: 'Quality (4 steps)' }
};

function App() {
  // WebSocket
  const [ws, setWs] = useState(null);
  const [connected, setConnected] = useState(false);

  // Video refs
  const webcamVideoRef = useRef(null);
  const generatedCanvasRef = useRef(null);
  const webcamStreamRef = useRef(null);

  // Config state
  const [config, setConfig] = useState({
    numFrames: 6,
    denoisingPreset: 'fast',
    denoisingSteps: [1000, 500],
    aspectRatio: '16:9',
    resolution: { width: 832, height: 468 },
    customWidth: 640,
    customHeight: 480,
    fps: 16,
    webcamFps: 16,
    useLatentConditioning: false,
    latentMixRatio: 0.7,
    maxQueueSize: 2,
    prompt: 'A person in front of camera, photorealistic'
  });

  // Stats
  const [stats, setStats] = useState({
    queueSize: 0,
    droppedFrames: 0,
    processedFrames: 0,
    dropRate: 0,
    generationFps: 0,
    lastFrameTime: Date.now()
  });

  // UI state
  const [isStreaming, setIsStreaming] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  // Initialize webcam
  const startWebcam = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: config.resolution.width },
          height: { ideal: config.resolution.height },
          frameRate: { ideal: config.webcamFps }
        }
      });

      if (webcamVideoRef.current) {
        webcamVideoRef.current.srcObject = stream;
        webcamStreamRef.current = stream;
      }
    } catch (err) {
      console.error('Error accessing webcam:', err);
      alert('Could not access webcam: ' + err.message);
    }
  }, [config.resolution, config.webcamFps]);

  // Stop webcam
  const stopWebcam = useCallback(() => {
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach(track => track.stop());
      webcamStreamRef.current = null;
    }
  }, []);

  // Connect WebSocket
  const connectWebSocket = useCallback(() => {
    const wsUrl = `ws://${window.location.hostname}:8000/ws`;
    const socket = new WebSocket(wsUrl);

    socket.onopen = () => {
      console.log('WebSocket connected');
      setConnected(true);

      // Send initial config
      socket.send(JSON.stringify({
        type: 'config',
        data: {
          num_frames: config.numFrames,
          denoising_steps: config.denoisingSteps,
          resolution: [config.resolution.height, config.resolution.width],
          fps: config.fps,
          use_latent_conditioning: config.useLatentConditioning,
          latent_mix_ratio: config.latentMixRatio,
          max_queue_size: config.maxQueueSize
        }
      }));

      // Send prompt
      socket.send(JSON.stringify({
        type: 'prompt',
        data: config.prompt
      }));
    };

    socket.onmessage = (event) => {
      const message = JSON.parse(event.data);

      if (message.type === 'generated_frame') {
        // Draw frame on canvas
        const canvas = generatedCanvasRef.current;
        if (canvas) {
          const ctx = canvas.getContext('2d');
          const img = new Image();
          img.onload = () => {
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

            // Update FPS
            const now = Date.now();
            const elapsed = (now - stats.lastFrameTime) / 1000;
            const fps = 1 / elapsed;
            setStats(prev => ({
              ...prev,
              generationFps: fps,
              lastFrameTime: now
            }));
          };
          img.src = 'data:image/jpeg;base64,' + message.data;
        }
      } else if (message.type === 'stats') {
        setStats(prev => ({
          ...prev,
          ...message.data
        }));
      } else if (message.type === 'config') {
        console.log('Received config:', message.data);
      }
    };

    socket.onerror = (error) => {
      console.error('WebSocket error:', error);
    };

    socket.onclose = () => {
      console.log('WebSocket disconnected');
      setConnected(false);
      setIsStreaming(false);
    };

    setWs(socket);
  }, [config]);

  // Disconnect WebSocket
  const disconnectWebSocket = useCallback(() => {
    if (ws) {
      ws.close();
      setWs(null);
    }
  }, [ws]);

  // Capture and send frame
  const captureFrame = useCallback(() => {
    if (!ws || !connected || !webcamVideoRef.current) return;

    const video = webcamVideoRef.current;
    const canvas = document.createElement('canvas');
    canvas.width = config.resolution.width;
    canvas.height = config.resolution.height;

    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob((blob) => {
      const reader = new FileReader();
      reader.onloadend = () => {
        const base64 = reader.result.split(',')[1];
        ws.send(JSON.stringify({
          type: 'frame',
          data: base64
        }));
      };
      reader.readAsDataURL(blob);
    }, 'image/jpeg', 0.9);
  }, [ws, connected, config.resolution]);

  // Streaming loop
  useEffect(() => {
    if (!isStreaming) return;

    const interval = setInterval(() => {
      captureFrame();
    }, 1000 / config.webcamFps);

    return () => clearInterval(interval);
  }, [isStreaming, captureFrame, config.webcamFps]);

  // Start/stop streaming
  const toggleStreaming = () => {
    if (!isStreaming) {
      startWebcam();
      connectWebSocket();
      setIsStreaming(true);
    } else {
      stopWebcam();
      disconnectWebSocket();
      setIsStreaming(false);
    }
  };

  // Update config
  const updateConfig = (updates) => {
    setConfig(prev => ({ ...prev, ...updates }));

    // Send to backend if connected
    if (ws && connected) {
      ws.send(JSON.stringify({
        type: 'config',
        data: updates
      }));
    }
  };

  // Update prompt
  const updatePrompt = () => {
    if (ws && connected) {
      ws.send(JSON.stringify({
        type: 'prompt',
        data: config.prompt
      }));
    }
  };

  // Handle aspect ratio change
  const handleAspectRatioChange = (ratio) => {
    const resolution = ASPECT_RATIOS[ratio];
    updateConfig({
      aspectRatio: ratio,
      resolution: { width: resolution.width, height: resolution.height }
    });
  };

  // Handle denoising preset change
  const handleDenoisingPresetChange = (preset) => {
    const steps = DENOISING_PRESETS[preset].steps;
    updateConfig({
      denoisingPreset: preset,
      denoising_steps: steps
    });
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>🎬 LongLive Real-time Webcam</h1>
      </header>

      <div className="main-container">
        {/* Video Displays */}
        <div className="video-container">
          <div className="video-panel">
            <h3>Webcam Input</h3>
            <video
              ref={webcamVideoRef}
              autoPlay
              playsInline
              muted
              width={config.resolution.width}
              height={config.resolution.height}
            />
            <div className="video-stats">
              {config.resolution.width}x{config.resolution.height} @ {config.webcamFps} FPS
            </div>
          </div>

          <div className="video-panel">
            <h3>Generated Output</h3>
            <canvas
              ref={generatedCanvasRef}
              width={config.resolution.width}
              height={config.resolution.height}
            />
            <div className="video-stats">
              Gen FPS: {stats.generationFps.toFixed(2)}
            </div>
          </div>
        </div>

        {/* Controls */}
        <div className="controls-container">
          {/* Main Controls */}
          <div className="control-section">
            <h3>Main Controls</h3>

            <button
              className={`stream-button ${isStreaming ? 'stop' : 'start'}`}
              onClick={toggleStreaming}
            >
              {isStreaming ? '⏹ Stop Streaming' : '▶ Start Streaming'}
            </button>

            <div className="control-group">
              <label>Prompt:</label>
              <input
                type="text"
                value={config.prompt}
                onChange={(e) => setConfig(prev => ({ ...prev, prompt: e.target.value }))}
                onBlur={updatePrompt}
                disabled={!connected}
              />
            </div>

            <div className="control-group">
              <label>Aspect Ratio:</label>
              <select
                value={config.aspectRatio}
                onChange={(e) => handleAspectRatioChange(e.target.value)}
                disabled={!connected}
              >
                {Object.entries(ASPECT_RATIOS).map(([key, value]) => (
                  <option key={key} value={key}>{value.label}</option>
                ))}
              </select>
            </div>

            {config.aspectRatio === 'custom' && (
              <div className="control-group custom-resolution">
                <div>
                  <label>Width:</label>
                  <input
                    type="number"
                    value={config.customWidth}
                    onChange={(e) => setConfig(prev => ({ ...prev, customWidth: parseInt(e.target.value) }))}
                    min="256"
                    max="1920"
                    step="32"
                  />
                </div>
                <div>
                  <label>Height:</label>
                  <input
                    type="number"
                    value={config.customHeight}
                    onChange={(e) => setConfig(prev => ({ ...prev, customHeight: parseInt(e.target.value) }))}
                    min="256"
                    max="1920"
                    step="32"
                  />
                </div>
                <button onClick={() => updateConfig({
                  resolution: { width: config.customWidth, height: config.customHeight }
                })}>Apply</button>
              </div>
            )}

            <div className="control-group">
              <label>Denoising Quality:</label>
              <select
                value={config.denoisingPreset}
                onChange={(e) => handleDenoisingPresetChange(e.target.value)}
                disabled={!connected}
              >
                {Object.entries(DENOISING_PRESETS).map(([key, value]) => (
                  <option key={key} value={key}>{value.label}</option>
                ))}
              </select>
            </div>

            <div className="control-group">
              <label>Frames per Batch: {config.numFrames}</label>
              <input
                type="range"
                min="3"
                max="24"
                step="3"
                value={config.numFrames}
                onChange={(e) => updateConfig({ num_frames: parseInt(e.target.value), numFrames: parseInt(e.target.value) })}
                disabled={!connected}
              />
            </div>
          </div>

          {/* Advanced Controls */}
          <div className="control-section">
            <h3 onClick={() => setShowAdvanced(!showAdvanced)} style={{cursor: 'pointer'}}>
              Advanced Settings {showAdvanced ? '▼' : '▶'}
            </h3>

            {showAdvanced && (
              <>
                <div className="control-group">
                  <label>
                    <input
                      type="checkbox"
                      checked={config.useLatentConditioning}
                      onChange={(e) => updateConfig({ use_latent_conditioning: e.target.checked, useLatentConditioning: e.target.checked })}
                      disabled={!connected}
                    />
                    Use Latent Conditioning
                  </label>
                </div>

                {config.useLatentConditioning && (
                  <div className="control-group">
                    <label>Latent Mix Ratio: {config.latentMixRatio.toFixed(2)}</label>
                    <input
                      type="range"
                      min="0"
                      max="1"
                      step="0.1"
                      value={config.latentMixRatio}
                      onChange={(e) => updateConfig({ latent_mix_ratio: parseFloat(e.target.value), latentMixRatio: parseFloat(e.target.value) })}
                      disabled={!connected}
                    />
                  </div>
                )}

                <div className="control-group">
                  <label>Webcam FPS: {config.webcamFps}</label>
                  <input
                    type="range"
                    min="8"
                    max="30"
                    step="2"
                    value={config.webcamFps}
                    onChange={(e) => setConfig(prev => ({ ...prev, webcamFps: parseInt(e.target.value) }))}
                    disabled={isStreaming}
                  />
                </div>

                <div className="control-group">
                  <label>Backend Queue Size: {config.maxQueueSize}</label>
                  <input
                    type="range"
                    min="1"
                    max="5"
                    step="1"
                    value={config.maxQueueSize}
                    onChange={(e) => updateConfig({ max_queue_size: parseInt(e.target.value), maxQueueSize: parseInt(e.target.value) })}
                    disabled={!connected}
                  />
                </div>

                <div className="control-group">
                  <label>Target FPS: {config.fps}</label>
                  <input
                    type="range"
                    min="8"
                    max="30"
                    step="2"
                    value={config.fps}
                    onChange={(e) => updateConfig({ fps: parseInt(e.target.value) })}
                    disabled={!connected}
                  />
                </div>
              </>
            )}
          </div>

          {/* Stats */}
          <div className="control-section stats-section">
            <h3>Statistics</h3>
            <div className="stats-grid">
              <div className="stat">
                <span className="stat-label">Connection:</span>
                <span className={`stat-value ${connected ? 'connected' : 'disconnected'}`}>
                  {connected ? '🟢 Connected' : '🔴 Disconnected'}
                </span>
              </div>
              <div className="stat">
                <span className="stat-label">Queue Size:</span>
                <span className="stat-value">{stats.queueSize}</span>
              </div>
              <div className="stat">
                <span className="stat-label">Processed Frames:</span>
                <span className="stat-value">{stats.processedFrames}</span>
              </div>
              <div className="stat">
                <span className="stat-label">Dropped Frames:</span>
                <span className="stat-value">{stats.droppedFrames}</span>
              </div>
              <div className="stat">
                <span className="stat-label">Drop Rate:</span>
                <span className="stat-value">{(stats.dropRate * 100).toFixed(1)}%</span>
              </div>
              <div className="stat">
                <span className="stat-label">Gen FPS:</span>
                <span className="stat-value">{stats.generationFps.toFixed(2)}</span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
