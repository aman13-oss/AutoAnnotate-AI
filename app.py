import streamlit as st
import time
import uuid
from pathlib import Path
from PIL import Image

from src.pipeline import AutoAnnotationPipeline


st.set_page_config(
    page_title="AutoAnnotate AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 AutoAnnotate AI")

st.markdown(
    "Transform static questions and teacher narration "
    "into synchronized annotated educational videos."
)

st.divider()

st.sidebar.title("Settings")

fps = st.sidebar.selectbox(
    "Video Frame Rate",
    [24, 30, 60],
    index=1
)

st.sidebar.markdown("### Powered By")
st.sidebar.markdown("""
- Faster Whisper
- EasyOCR
- Google Gemini
- OpenCV
- Matplotlib
- FFmpeg
""")

left, right = st.columns(2)

with left:

    st.subheader("1. Upload Question Image")

    question = st.file_uploader(
        "Choose a question image",
        type=["png", "jpg", "jpeg"]
    )

    if question:
        st.image(
            question,
            caption="Question Preview",
            use_container_width=True
        )

with right:

    st.subheader("2. Upload Teacher Narration")

    narration = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "m4a", "aac"]
    )

    if narration:
        st.audio(narration)

st.divider()

generate = st.button(
    "🚀 Generate Annotation Video",
    type="primary",
    use_container_width=True,
    disabled=not (question and narration)
)

if generate:

    run_id = uuid.uuid4().hex[:10]

    input_dir = Path("inputs/web") / run_id
    output_dir = Path("outputs/web") / run_id

    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_path = input_dir / "question.png"

    audio_path = input_dir / (
        "narration" + Path(narration.name).suffix
    )

    start_time = time.time()

    st.session_state.pop("final_video", None)

    with st.status(
        "Generating annotated video...",
        expanded=True
    ) as status:

        try:

            st.write("Preparing uploaded files...")

            image = Image.open(question).convert("RGB")

            width, height = image.size

            image = image.crop((
                0, 0,
                width - width % 2,
                height - height % 2
            ))

            image.save(image_path)

            audio_path.write_bytes(
                narration.getvalue()
            )

            st.write("Running AI annotation pipeline...")

            stages = [
                "Audio Preparation",
                "Audio Transcription",
                "Question Extraction",
                "AI Annotation Planning",
                "Annotation Review",
                "Adaptive Layout Validation",
                "Annotation Optimization",
                "Animation Rendering",
                "Final Video Generation"
            ]

            progress_bar = st.progress(
                0,
                text="Initializing pipeline..."
            )

            stage_display = st.empty()

            def update_progress(number, title):

                completed = min(number - 1, 9)
                percentage = int(completed / 9 * 100)

                if number == 10:
                    message = "All stages completed!"
                else:
                    message = (
                        f"Stage {number}/9: {title}"
                    )

                progress_bar.progress(
                    percentage,
                    text=f"{percentage}% | {message}"
                )

                rows = []

                for index, stage in enumerate(stages, 1):

                    if index < number:
                        state = "Completed"
                        symbol = "✅"

                    elif index == number:
                        state = "Processing..."
                        symbol = "🔄"

                    else:
                        state = "Waiting"
                        symbol = "⏳"

                    rows.append(
                        f"{symbol} **{stage}** — {state}"
                    )

                stage_display.markdown(
                    "\n\n".join(rows)
                )

            pipeline = AutoAnnotationPipeline(
                output_dir=str(output_dir),
                fps=fps,
                progress_callback=update_progress
            )

            pipeline.run(
                image_path=str(image_path),
                audio_path=str(audio_path)
            )

            final_video = output_dir / "final_video.mp4"

            if not final_video.exists():
                raise FileNotFoundError(
                    "Final video was not generated."
                )

            st.session_state["final_video"] = str(
                final_video
            )

            st.session_state["processing_time"] = (
                time.time() - start_time
            )

            status.update(
                label="Video generated successfully!",
                state="complete",
                expanded=False
            )

        except Exception as error:

            status.update(
                label="Video generation failed",
                state="error"
            )

            st.error(str(error))


if "final_video" in st.session_state:

    final_video = Path(
        st.session_state["final_video"]
    )

    if final_video.exists():

        st.divider()

        st.subheader("3. Generated Annotation Video")

        st.success("Your annotated video is ready!")

        st.video(str(final_video))

        col1, col2 = st.columns(2)

        col1.metric(
            "Processing Time",
            f"{st.session_state['processing_time']:.2f}s"
        )

        col2.metric(
            "Video Size",
            f"{final_video.stat().st_size / 1024**2:.2f} MB"
        )

        st.download_button(
            label="⬇️ Download Annotated Video",
            data=final_video.read_bytes(),
            file_name="annotated_video.mp4",
            mime="video/mp4",
            use_container_width=True
        )

st.divider()

st.caption(
    "AutoAnnotate AI | Automated Educational Annotation System"
)
