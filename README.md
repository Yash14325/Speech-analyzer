# Vocal Persona

Practice a Just a Minute (JAM) speech with a webcam or upload an existing recording. Compare the time you spoke with the time you recorded, inspect moments in the video, and practice a revision. Audio Analysis keeps the original speech metrics, agents and report. Video / JAM Analysis uses observable delivery and language evidence. Its scores are practice heuristics, with no validated relationship to ability or personality.

## Architecture

```text
React 19 + TypeScript + Tailwind + Recharts
  |-- audio recorder -> POST /analyze -> record_audio -> link.run_pipeline
  |                       |-- shared Faster-Whisper + Silero, openSMILE
  |                       '-- agent.run_agents -> communication, confidence, personality -> RAG report
  '-- local preview or MediaRecorder -> POST /analyze-video -> worker thread
                          |-- temporary request directory -> FFprobe -> FFmpeg
                          |   |-- mono WAV -> Silero, Whisper once, Librosa
                          |   '-- timestamped RGB samples -> OpenCV + MediaPipe Tasks VIDEO
                          |-- delete files -> agent.run_agents (JAM)
                          |   |-- visual and body summaries -> content evaluation
                          |   |   '-- ChromaDB / keyword retrieval -> NIM -> Ollama -> rules
                          |   '-- JAM evaluation -> weighted rubric + evidence
                          '-- validated JSON -> charts, transcript, seekable events, print and JSON
```

The backend entry point is `backend/api.py` (`api:app`). The new modules are in `backend/video_analysis` and `backend/agents/jam.py`. Video does not call the legacy personality agents. The audio schema package moved from `types` to `analysis_types` to prevent shadowing Python's standard library. Optional legacy Guardrails and LangChain evaluation hooks remain available.

### Implementation map

| Change | Files |
| --- | --- |
| New media and reporting package | `backend/video_analysis/` contains `__init__.py`, `config.py`, `schemas.py`, `pipeline.py`, `media.py`, `audio.py`, `vision.py`, `visual_features.py`, `timeline.py`, `scoring.py` |
| New coaching and setup code | `backend/agents/jam.py`, `backend/scripts/download_models.py` |
| New tests | `backend/tests/test_video_api.py`, `test_measurements.py`, `test_local_coach.py` |
| New frontend | `frontend/src/components/jam/JamStudio.tsx`, `Dashboard.tsx`, `types.ts` |
| Updated API and audio path | In `backend/` see `api.py`, `agent.py`, `link.py`, `record_audio.py`, `speech_features.py`, `speech_to_text.py`, `validators/file_validator.py` |
| Updated inference and retrieval | In `backend/` see `llm/local_llm.py`, `llm1/llm_config.py`, `llm1/local_llm.py`, `llm1/nvidia_llm.py`, `guardrails_config.py`, `rag/knowledge_base.py`, `rag/retriever.py`, `test_llm_step5.py` |
| Updated app and configuration | `.gitignore`, `README.md`, `backend/.env.example`, `backend/requirements.txt`, and in `frontend/` see `index.html`, `package.json`, `package-lock.json`, `tsconfig.app.json`, `src/App.tsx`, `src/api/backend.ts`, `src/index.css` |

## Windows setup

Use 64-bit Python 3.11 and Node 22.12 or newer on the 22.x line. Install the prerequisites you need from PowerShell, then reopen the terminal.

```powershell
winget install --id Python.Python.3.11 -e
winget install --id OpenJS.NodeJS.LTS -e
winget install --id Gyan.FFmpeg -e
ffmpeg -version
ffprobe -version
node --version
```

From the repository root, create a dedicated environment. Keep one OpenCV distribution (`opencv-contrib-python`). Torch and Torchaudio are matched at 2.8.0. The video path runs on CPU. PyArrow is constrained for NumPy 1.26 compatibility with openSMILE.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe backend\scripts\download_models.py
if (!(Test-Path backend\.env)) { Copy-Item backend\.env.example backend\.env }
Set-Location backend
..\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal from the repository root, run the frontend.

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1
```

Open [the app](http://127.0.0.1:5173), [OpenAPI](http://127.0.0.1:8000/docs) or [the health check](http://127.0.0.1:8000/health). Use localhost or HTTPS for recording. Allow camera and microphone access, wait for the countdown, then stop manually or let the selected timer expire. Preview or retake before analysis. Select a timeline entry to seek. Use **Save PDF** and select the browser's PDF destination, or download the full JSON. Browser decoding varies, especially for AVI, MKV and HEVC. An H.264/AAC MP4 is a useful interchange format.

### Models and providers

The setup script verifies SHA-256 and ZIP integrity, skips valid bundles and atomically installs the official float16 v1 [face](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker), [pose lite](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) and [hand](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) tasks in `backend/models/mediapipe`. It contacts Google model storage. Faster-Whisper downloads the English-capable multilingual `small` weights from Hugging Face on first speech use. Set `WHISPER_MODEL=base` to reduce CPU and memory use, or provide a local CTranslate2 model directory. Silero VAD is bundled. Chroma may download its embedding model. The existing retriever uses keyword matching if initialization fails. Allow time and disk space for dependencies and first use.

Configure `backend/.env` locally and restart the backend after changes. Process variables take priority over backend and repository .env files. Never place credentials in Vite variables.

* Set `NVIDIA_API_KEY` to enable the existing NVIDIA NIM primary model. The example leaves it blank. Check your endpoint's terms and quota before enabling it.
* For the local fallback, install Ollama, run `ollama pull llama3:8b`, then `ollama serve` if the Windows application is not already running. The default is `http://localhost:11434`. No key is required for local inference.
* Set `LOCAL_ONLY=true` to skip NVIDIA, disable legacy remote validators and LangChain tracing, and fix Ollama to loopback port 11434. Run both servers on the speaker's machine and use a local model. A remote backend necessarily receives recordings. Local-only concerns inference data and does not prevent initial package or model downloads.
* The JAM path sends the transcript, topic, text guidance, timing, pace, clear filler count and brief visual/body summaries to the selected provider. Raw samples, frames and landmark coordinates stay in the backend. Audio mode may send transcript excerpts and legacy agent outputs. Review hosted-provider retention policies. The application does not archive submissions. Temporary uploads may use disk and an abrupt process termination can leave temporary data. Downloaded reports contain sensitive text.
* With neither provider, measured metrics and rule-based coaching remain available. JAM uses one structured call, retries malformed content once per provider, and moves on immediately after transport errors. The default NIM and Ollama timeouts are 45 and 240 seconds. CPU inference can take several minutes. Review AI revisions for factual fidelity. JSON validation, quoted-source checks and filtering new numerical claims cannot guarantee factual accuracy or resistance to all prompt injection.

## API

```powershell
curl.exe -F "file=@voice.wav" http://127.0.0.1:8000/analyze
curl.exe -F "file=@practice.mp4" -F "topic=Why I read" -F "session_type=jam" -F "target_duration=60" http://127.0.0.1:8000/analyze-video -o report.json
curl.exe http://127.0.0.1:8000/video-settings
```

`/analyze` returns transcript, speech_metrics, confidence_score, confidence_label, agent_results and final_report. Video requires only a multipart file. The optional topic is limited to 300 characters. Blank topics disable relevance assessment. Only `jam` sessions are supported. The target is an integer in seconds (1–3600, default 60). Actual media defaults to 5–300 seconds and 200 MiB. Accepted families are MP4/MOV, AVI and WebM/MKV. FFprobe checks streams regardless of filename. Common H.264, HEVC, VP8/9, MPEG-4, MJPEG and AV1 video are supported subject to the FFmpeg build. No audio returns a visual-only report.

The response schema in [schemas.py](backend/video_analysis/schemas.py) is published in OpenAPI. It includes session fields, source media metadata, transcript, segments, word timestamps, audio/visual/posture/gesture metrics, optional content analysis, provider, category scores, weighted evidence, timeline, agent summaries, strengths, improvements, exercises, revised speech, warnings and processing time. All times are seconds from recording start. Timeline entries include start_time, end_time, category, observation, severity, evidence and suggestion. Null means insufficient evidence. Missing transcript or revision text is an empty string.

Errors use FastAPI's `detail`. Expect 400 for empty files, 408 for timeout, 413 for size, 415 for unsupported video codec, 422 for invalid fields or media, 429 for a busy analyzer and 503 for missing media tools. The client waits with an indeterminate activity indicator. One concurrent video job per process is the default. Keep one Uvicorn process to share Whisper and avoid duplicating large models. The API is for local use. Add authentication, transport security, upload limits and process isolation before exposing it publicly.

## Measurement and scoring

All category scores are clamped to 0–100. The table order matches `JAM_WEIGHTS`, seven nonnegative integers summing to 100. Weights are configurable. See [scoring.py](backend/video_analysis/scoring.py) for the calculation.

| Category | Weight | Calculation |
| --- | ---: | --- |
| Content | 25 | Mean of validated language model ratings for introduction, structure, coherence, avoidance of redundant ideas, examples, conclusion, completeness and, only when supplied, relevance. |
| Fluency | 20 | 100 − 600 × (clear fillers + immediately repeated words) / word count. Contextual candidates are excluded. |
| Vocal delivery | 15 | 80 − WPM distance outside 105–170 + 20 × min(1, max(pitch SD / 15 Hz, level SD / 4 dB)). |
| Camera facing | 10 | Percent of usable samples with absolute yaw ≤22° and pitch ≤18°. Head direction is only an approximation. Eye contact is unknown. |
| Body language | 10 | min(100, stable percentage + 10). Stability excludes sustained shoulder-center movement above 0.35 shoulder widths/s for at least 1s. Shoulder asymmetry and hand visibility do not affect scores. |
| Clarity | 10 | Mean of sentence clarity, grammar and vocabulary ratings. Transcription errors can affect these ratings. |
| Time management | 10 | 100 − 100 × max(0, absolute recording/target error fraction − 0.05) − 100 × max(0, 0.65 − speaking/recording fraction). |

Model ratings range from 0 (absent or obstructive) to 100 (effective and complete). Models cannot assign measured scores or the total. Coverage is the sum of available base weights. Effective weight is 100 × base weight / coverage for available categories, zero otherwise. The total is the weighted sum divided by coverage, rounded to one decimal. It is withheld below 50% coverage, ten transcribed words or three seconds of detected speech. Content, clarity, vocal delivery and fluency require the latter two thresholds. Timing requires three seconds of speech. Vocal delivery also requires usable pitch and loudness measurements.

### Evidence and limitations

* FFmpeg extracts mono signed 16-bit PCM at 16 kHz. Silero uses 250 ms minimum speech, 300 ms separation and 30 ms padding. Silence means non-speech, including leading and trailing gaps. Counted pauses last at least 0.3s, long pauses at least 2s. WPM uses recording duration. Five-second windows use actual word starts, omitting rate for tails shorter than two seconds. Whisper can omit fillers or misrecognize repeated words. Clear hesitation sounds include um, uh and ah. Lexical candidates need separating punctuation or a following 350 ms gap. Untimed candidates cannot create events.
* Voice level uses speech RMS in dBFS. Window energy includes silence. Level variation uses 20 ms steps. Pitch approximates the strongest spectral peak at 70–400 Hz in speech frames with RMS above 0.0001, requiring ten frames. Harmonics and noise can distort it. Samples at ≥99.9% of full scale count toward clipping, with a warning above 0.1%. No pronunciation score is inferred.
* FFprobe checks dimensions (minimum 32 px, maximum edge 8192 px, ≤17 megapixels), right-angle rotations and rates up to 240 fps. FFmpeg applies rotation and samples by presentation time, including variable frame rates. Defaults are 4 samples/s and 640 px maximum output edge. The frame watchdog allows VIDEO_TIMEOUT plus clip duration. OpenCV processes one sample at a time. Fewer than 85% of expected samples disables visual scoring.
* Left and right refer to the displayed image after optional unmirroring. Set VIDEO_MIRRORED=true only for already mirrored files. Positive yaw is right, positive pitch down. The facial transformation matrix rotates the canonical face normal. Exponential smoothing uses 55% new observations and resets across tracking gaps. Tracking rejects dark frames (mean gray below 40), cropped boundary landmarks within 1% of an edge and face widths below 36 px. Low light above 20% triggers a warning. No detection cannot establish absence. Out-of-frame seconds measure observed cropping only. Centering uses the central 40% width and 60% height. Rapid motion exceeds 80°/s. No identity or emotion analysis is performed.
* Single-face orientation and shoulder tracking each need 50% usable coverage. Multiple faces disable individual visual scoring. Shoulders require visibility and presence ≥0.65, a 2% frame margin and width ≥12% of frame width. Lean is nose offset beyond 0.2 shoulder widths and may reflect head rotation. Stability needs at least one second of tracked speeds. Camera motion, physical differences and framing affect these estimates.
* Hand movement needs two seconds of tracked speeds. Palm motion above 0.55 shoulder widths/s forms bouts lasting at least 0.5s, bridging gaps up to 0.3s. Three bouts starting within five seconds count as a repeated cluster. This proxy cannot recognize gesture meaning. Events include turns lasting 1.5s, long pauses, two clear fillers within five seconds, windows above 180 WPM and hand movement. Adjacent events of one type are merged.
* All environment defaults are in [backend/.env.example](backend/.env.example). Lower VIDEO_SAMPLE_FPS to 3 on slower machines. Recording length, size, timeout, workers, sampling, resizing, visibility, head thresholds, smoothing and weights are configurable. Delete a damaged model and rerun the installer. Check `where.exe ffmpeg`, `where.exe ffprobe`, API health and CORS origins if uploads fail. For another backend URL set VITE_API_BASE_URL before starting Vite.

## Tests

Run from the repository root after installing dependencies and model bundles. The opt-in test uses an FFmpeg build with the flite filter and a cached Whisper model. Omit TEST_WHISPER to skip that test. Generated media tests run actual decoding and Tasks. Provider tests mock external calls and the speech integration test isolates coaching. Legacy evaluation and RAG scripts also run under pytest and may warn about returning booleans.

```powershell
Set-Location backend
$env:LOCAL_ONLY = "true"
$env:TEST_WHISPER = "1"
# Optional live test using synthetic text with local llama3:8b
# $env:TEST_OLLAMA = "1"
..\.venv\Scripts\python.exe -m pip check
..\.venv\Scripts\python.exe -m pytest
Set-Location ..\frontend
npm.cmd run build
npm.cmd run lint
```
