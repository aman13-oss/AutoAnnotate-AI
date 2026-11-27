# AutoAnnotate AI

An AI-powered automated educational annotation system that transforms static question images and teacher narration into synchronized annotated videos.

## Features

- Automatic speech transcription with Faster Whisper
- Question extraction using EasyOCR
- AI-powered annotation planning using Google Gemini
- Dual-pass annotation review
- Selective numerical underlining
- Mathematical equation rendering
- Adaptive layout and automatic column switching
- Progressive pen animation
- Audio-video synchronization
- Streamlit web interface
- Live processing progress
- Video preview and download

## System Architecture

Question Image + Teacher Audio
        ↓
Audio Transcription + OCR
        ↓
AI Annotation Planning
        ↓
Annotation Review
        ↓
Adaptive Layout Validation
        ↓
Annotation Optimization
        ↓
Animation Rendering
        ↓
Final Annotated Video

## Tech Stack

- Python
- Faster Whisper
- EasyOCR
- Google Gemini
- OpenCV
- Matplotlib
- FFmpeg
- Streamlit

## Installation

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install FFmpeg separately on your system.

Create a `.env` file and configure:

```env
GEMINI_API_KEY=your_api_key
```

## Run Application

```bash
python -m streamlit run app.py
```

Upload a question image and teacher narration, then click Generate Annotation Video.

## Current Limitations

- Mathematical writing uses progressive digital rendering.
- OCR accuracy depends on input image quality.
- Processing time depends on hardware and audio duration.
- Broader input testing is ongoing.

## Project Objective

To automate teacher-like educational annotations and reduce manual video annotation effort using AI.


## Live Demo

Try AutoAnnotate AI directly in your browser:

[Launch AutoAnnotate AI](https://autoannotate-ai.streamlit.app)
