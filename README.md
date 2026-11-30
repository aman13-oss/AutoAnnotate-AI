<div align="center">

# 🧠 AutoAnnotate AI

### Turn Teacher Narration into Visual Learning

An AI-powered system that transforms static question images and teacher
narration into synchronized annotated educational videos.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Gemini](https://img.shields.io/badge/Google_Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

[![Live Demo](https://img.shields.io/badge/🚀_Launch-Live_Demo-2EA44F?style=for-the-badge)](https://autoannotate-ai.streamlit.app)

**Upload → Generate → Watch → Download**

</div>

---

## 💡 What is AutoAnnotate AI?

Creating educational videos often requires teachers to manually write,
highlight, and explain concepts on screen.

AutoAnnotate AI automates this workflow by combining speech recognition,
computer vision, and multimodal AI to generate annotations synchronized
with the teacher's narration.

> **One question image. One audio file. One annotated educational video.**

## ✨ Key Features

| Feature | Capability |
|---|---|
| 🎙️ Speech Recognition | Word-level timestamped transcription |
| 🎵 Extended Audio Support | Accepts 20 audio file extensions with FFmpeg conversion |
| 👁️ Computer Vision | Question and coordinate extraction |
| 🧠 AI Reasoning | Annotation planning and dual-pass review |
| ✍️ Smart Annotations | Equations, underlines, highlights and circles |
| 📍 Coordinate Underlining | Semantic recognition of numerical coordinate pairs |
| 🎯 Adaptive Answer Circles | OCR-based ellipse sizing to reduce overlap with nearby options |
| 📐 Adaptive Layout | Font sizing, column switching and page overflow |
| 🎬 Video Generation | Progressive rendering with synchronized audio |
| 🛡️ Reliability | API fallback, retries and independent pipeline workers |
| ⚡ Memory Optimization | Lightweight Tesseract OCR without PyTorch dependencies |
| 🛑 Generation Control | Cancel active processing and restart safely |
| 🧹 Resource Management | Isolated subprocesses and temporary file cleanup |
| 🌐 Web Interface | Live progress, video preview and download |
| 🔄 Session Management | Complete, reset and start a fresh session |

## 🎬 Project Demonstration

Watch AutoAnnotate AI transform a static question image and teacher narration into a synchronized educational video.

https://github.com/user-attachments/assets/43b223a4-abda-460b-970b-c9efff0c5142

---

## 📈 Automatic Graph Generation (Experimental)

An experimental extension of AutoAnnotate AI that automatically
generates mathematical graphs based on the question and teacher narration.

### Key Features

- AI-powered graph requirement detection.
- Conditional graph generation only when required.
- Voice-synchronized progressive graph animation.
- Automatic axes, scales, labels and coordinate plotting.
- Adaptive graph placement to minimize annotation overlap.
- Graph specification validation and AI-based verification.

### Supported Graph Types

| Graph Type | Tested Example | Status |
|---|---|---|
| Linear Graph | y = 2x + 1 | Passed |
| Quadratic Graph | y = x² - 4 | Passed |
| Coordinate Plotting | (1, 2) and (4, 6) | Passed |
| Standard Questions Without Graphs | Physics and Mathematics | Passed |

### 🎬 Graph Generation Demo

https://github.com/user-attachments/assets/1dc3d5e2-45c0-48bb-bf32-a2d2dff321d5

### Development Status

- Implemented and tested locally.
- Existing annotation functionality preserved in regression tests.
- Currently supports linear, quadratic and coordinate graphs.
- Developed separately from the stable application.
- Not yet integrated into the public source code or live deployment.

---

## ⚙️ How It Works

```mermaid
flowchart TD
    A[Question Image] --> C[Tesseract OCR]
    B[Teacher Narration] --> D[Faster Whisper]
    C --> E[Gemini AI Planning]
    D --> E
    A --> E
    E --> F[Dual-Pass Review]
    F --> G[Layout Validation & Optimization]
    G --> H[Animation Rendering]
    H --> I[FFmpeg Audio-Video Integration]
    B --> I
    I --> J[Annotated Video]
```

## 📊 Performance Benchmarks

<div align="center">

| Environment | Test Case | Video Duration | Processing Time |
|:---|:---|:---:|:---:|
| 💻 Local | Physics | 1m 39s | 76.75s |
| 💻 Local | Mathematics | 1m 10s | 55.66s |
| ☁️ Streamlit Cloud | Physics | 1m 39s | 127.75s |
| ☁️ Streamlit Cloud | Mathematics | 1m 10s | 137.23s |
| 🔥 Earlier Local Stress Test | Repeated Narration | 5m | 176.22s |

</div>

All listed runs successfully generated video outputs at 30 FPS.

Processing times represent pipeline execution.
The five-minute stress test was conducted before the latest optimization.

Performance may vary depending on hardware, input complexity,
network conditions and API availability.

## ⚡ Memory Optimization

The OCR backend was migrated from EasyOCR to Tesseract
to reduce memory consumption and eliminate PyTorch dependencies.

### Local OCR Worker Memory Comparison

| Metric | Before Optimization | After Optimization |
|---|---:|---:|
| OCR Backend | EasyOCR | Tesseract |
| Physics Worker Peak RAM | 4466.05 MiB | 62.98 MiB |
| Mathematics Worker Peak RAM | 4530.58 MiB | 66.02 MiB |
| PyTorch Dependency | Required | Not Required |
| TorchVision Dependency | Required | Not Required |

**Approximately 98.6% reduction in measured Python OCR worker peak memory.**

These measurements exclude the external Tesseract subprocess
and do not represent total application memory consumption.

### Reliability Improvements

- Independent background pipeline execution.
- Sequential and isolated speech recognition and OCR workers.
- Cancellable video generation.
- Session restart without restarting the application.
- Automatic temporary file cleanup.
- Gemini API retries and model fallback.
- Lightweight dependency configuration.

### Validation Results

| Test | Status |
|---|---|
| Clean environment installation | ✅ Passed |
| Dependency compatibility | ✅ Passed |
| Generation without PyTorch and EasyOCR | ✅ Passed |
| Local consecutive video generation | ✅ Passed |
| Cloud consecutive video generation | ✅ Passed |
| Cloud Stop Generation | ✅ Passed |
| Cloud Restart | ✅ Passed |
| Generation after cancellation | ✅ Passed |

Cloud validation covers the tested physics and mathematics inputs.
Long-running workloads and concurrent user scalability require further testing.

## 🧪 Multi-Question Testing

The system has been tested with different subjects,
teacher narrations and audio formats.

| Test Case | Physics | Mathematics |
|---|---|---|
| Topic | Displacement and Velocity | Coordinate Geometry |
| Teacher Narration | Male | Female |
| Audio Format | WAV | MPEG |
| Smart Underlining | Initial conditions and equations | Coordinate pairs |
| Correct Answer | Option B — 4 seconds | Option C — 5 units |
| Video Generation | ✅ Successful | ✅ Successful |
| Adaptive Answer Circle | ✅ Working | ✅ Working |

### Supported Audio Formats

`WAV` `MP3` `MPEG` `MPGA` `M4A`
`AAC` `OGG` `OGA` `FLAC` `WMA`
`OPUS` `AIFF` `AIF` `AMR` `WEBM`
`M4B` `AC3` `MKA` `AU` `MP2`

Audio inputs are automatically converted using FFmpeg.
WAV and MPEG have been tested end-to-end.
Other formats depend on FFmpeg decoding compatibility.

## 🛠️ Built With

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-007808?logo=ffmpeg&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Whisper](https://img.shields.io/badge/Faster_Whisper-ASR-blue)
![Tesseract](https://img.shields.io/badge/Tesseract-OCR-orange)
![Gemini](https://img.shields.io/badge/Gemini-Multimodal_AI-4285F4)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Math_Rendering-yellow)

</div>

## 🚀 Getting Started

Try the [Live Application](https://autoannotate-ai.streamlit.app)
without installing anything.

<details>
<summary><b>💻 Run Locally</b></summary>

### Clone the repository

```bash
git clone https://github.com/aman13-oss/AutoAnnotate-AI.git
cd AutoAnnotate-AI
```

### Set up the environment

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Install System Dependencies

```bash
# macOS
brew install ffmpeg tesseract

# Ubuntu
sudo apt update
sudo apt install ffmpeg tesseract-ocr tesseract-ocr-eng
```

Tesseract is automatically detected from the system PATH.

For custom installations, set `TESSERACT_CMD` to the executable path.

### Configure API key

Create a `.env` file:

```env
GEMINI_API_KEY=your_api_key
```

Get your API key from [Google AI Studio](https://aistudio.google.com/api-keys).

Never commit your API key to GitHub.

### Launch

```bash
python -m streamlit run app.py
```

</details>

<details>
<summary><b>⌨️ Command-Line Usage</b></summary>

```bash
python main.py \
  --image inputs/question.png \
  --audio inputs/narration.wav \
  --output outputs/demo \
  --fps 30
```

Provide your own question image and narration at the specified paths.

</details>

<details>
<summary><b>📂 Project Structure</b></summary>

```text
AutoAnnotate-AI/
├── src/
│   ├── audio_processor.py
│   ├── tesseract_processor.py
│   ├── annotation_planner.py
│   ├── annotation_reviewer.py
│   ├── plan_validator.py
│   ├── annotation_optimizer.py
│   ├── math_renderer.py
│   ├── advanced_animation_engine.py
│   ├── video_generator.py
│   ├── gemini_retry.py
│   ├── model_worker.py
│   ├── pipeline_worker.py
│   ├── background_job.py
│   └── pipeline.py
├── app.py
├── main.py
├── requirements.txt
├── packages.txt
└── README.md
```

</details>

## 🔮 What's Next?

- [ ] Natural handwriting animation
- [ ] Advanced diagram generation
- [ ] Custom React + FastAPI architecture
- [ ] Broader educational dataset testing
- [ ] Scalable cloud deployment

Current rendering uses progressive digital mathematical writing.
Annotation accuracy depends on input quality and AI reasoning.
Cloud reliability depends on available resources and API quota.

---

<div align="center">

### Built for Smarter Education 🎓

Developed by **Aman Kumar**

[![GitHub](https://img.shields.io/badge/GitHub-aman13--oss-181717?style=for-the-badge&logo=github)](https://github.com/aman13-oss)


⭐ Star this repository if you find the project useful.

</div>
