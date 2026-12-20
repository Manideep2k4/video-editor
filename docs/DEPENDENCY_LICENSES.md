# Dependency licenses

Check a dependency's license here before building on it. "Seen" means read on the project's own page or model card; "verify" means it still needs checking against the original repository.

| Dependency | Use | License note | Status |
| --- | --- | --- | --- |
| ffmpeg | Cuts, crops, silence detection, encoding | Depends on the build (LGPL or GPL, with libx264 making it GPL); confirm for how you ship it | verify |
| Whisper large-v3-turbo / faster-whisper | ASR | faster-whisper is MIT (per the CrisperWhisper repo's vendoring note); confirm the model weights' terms | verify |
| CrisperWhisper 2.0 | ASR with fillers and tight word timing | Standard weights are non-commercial; Pro models are commercial-only | seen |
| TransNetV2 (PyTorch port) | Shot detection | Port's model page lists MIT; the original repository's license still needs checking | verify |
| PySceneDetect | CPU shot detection fallback | not yet checked | verify |
| Qwen3-VL | Shot captions | Reported as Apache 2.0 for models released since September 2025 | verify on the model card |
| OpenCV Haar cascade | Default face detection | OpenCV is Apache-2.0 (4.x); the cascade is bundled with the wheel, no model download | seen |
| MediaPipe Python | Optional face detection (`.[face-mediapipe]`) | Apache-2.0 on the project repository; legacy `solutions` graph files ship with the wheel | seen |
| BlazeFace short-range (`blaze_face_short_range.tflite`) | Optional MediaPipe Tasks face detection | Apache-2.0 on the official model card; supply a local file with `--face-model`, no runtime download | seen |
| YOLOv8 (Ultralytics) | Not used; considered for subject tracking | Commercial use has terms; check before shipping | verify |
| Remotion | Animated captions and graphics | Commercial terms apply to some companies; check before shipping | verify |
| pydantic, FastAPI, uvicorn | Core | not yet checked | verify |
| CutClaw | Reference only | CC BY-NC-SA 4.0 (non-commercial): study, do not copy code | seen |
