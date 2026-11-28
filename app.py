import streamlit as st
import time
import uuid
import threading
import shutil
import gc
from pathlib import Path
from PIL import Image

import os
import sys
import json
import subprocess
import signal
from collections import deque



def run_pipeline_worker(
    image_path,
    audio_path,
    output_dir,
    fps,
    progress_callback
):

    command = [
        sys.executable,
        "-u",
        "-m",
        "src.pipeline_worker",
        "--image", str(Path(image_path).resolve()),
        "--audio", str(Path(audio_path).resolve()),
        "--output", str(Path(output_dir).resolve()),
        "--fps", str(fps)
    ]

    env = os.environ.copy()

    for key in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS"
    ]:
        env[key] = "2"

    recent_logs = deque(maxlen=20)

    print("Starting independent pipeline worker...", flush=True)

    with subprocess.Popen(
        command,
        cwd=str(Path(__file__).resolve().parent),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=True
    ) as process:

        try:

            for line in process.stdout:

                line = line.rstrip()

                if line.startswith("PIPELINE_PROGRESS:"):

                    event = json.loads(
                        line.split(":", 1)[1]
                    )

                    progress_callback(
                        event["number"],
                        event["title"]
                    )

                else:

                    recent_logs.append(line)
                    print(line, flush=True)

            return_code = process.wait()

            print(
                f"Pipeline worker exit code: {return_code}",
                flush=True
            )

            if return_code != 0:

                raise RuntimeError(
                    f"Pipeline worker failed "
                    f"(exit code {return_code}). "
                    "Check application logs for details."
                )

        finally:

            if process.poll() is None:

                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)

                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()

                except ProcessLookupError:
                    process.wait()

    print("Independent pipeline worker exited.", flush=True)


@st.cache_resource
def get_generation_lock():
    return threading.Lock()


generation_lock = get_generation_lock()


st.set_page_config(
    page_title="AutoAnnotate AI",
    page_icon="🧠",
    layout="wide"
)

if "session_completed" not in st.session_state:
    st.session_state["session_completed"] = False

if "upload_version" not in st.session_state:
    st.session_state["upload_version"] = 0

if "is_generating" not in st.session_state:
    st.session_state["is_generating"] = False

if "generation_requested" not in st.session_state:
    st.session_state["generation_requested"] = False


def request_generation():
    if not st.session_state["is_generating"]:
        st.session_state["is_generating"] = True
        st.session_state["generation_requested"] = True


def finish_session():
    previous_video = st.session_state.pop("final_video", None)

    if previous_video:
        previous_path = Path(previous_video)

        if (
            previous_path.parent.parent.resolve()
            == Path("outputs/web").resolve()
        ):
            shutil.rmtree(
                previous_path.parent,
                ignore_errors=True
            )

    st.session_state.pop("processing_time", None)
    st.session_state["session_completed"] = True
    st.session_state["upload_version"] += 1

    gc.collect()


def start_new_session():
    st.session_state["session_completed"] = False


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
    index=1,
    disabled=st.session_state["is_generating"]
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

if st.session_state["session_completed"]:

    st.success("Session completed successfully!")

    st.info(
        "You can start a new session to generate "
        "another annotated video."
    )

    st.button(
        "🔄 Start New Session",
        type="primary",
        width="stretch",
        on_click=start_new_session
    )

    st.divider()

    st.caption(
        "AutoAnnotate AI | Automated Educational Annotation System"
    )

    st.stop()


left, right = st.columns(2)

with left:

    st.subheader("1. Upload Question Image")

    question = st.file_uploader(
        "Choose a question image",
        type=["png", "jpg", "jpeg"],
        disabled=st.session_state["is_generating"],
        key=f"question_{st.session_state['upload_version']}"
    )

    if question:
        st.image(
            question,
            caption="Question Preview",
            width="stretch"
        )

with right:

    st.subheader("2. Upload Teacher Narration")

    narration = st.file_uploader(
        "Choose an audio file",
        type=[
            "wav", "mp3", "mpeg", "mpga",
            "m4a", "aac", "ogg", "oga",
            "flac", "wma", "opus", "aiff",
            "aif", "amr", "webm", "m4b",
            "ac3", "mka", "au", "mp2"
        ],
        disabled=st.session_state["is_generating"],
        key=f"narration_{st.session_state['upload_version']}"
    )

    if narration:
        st.audio(narration)

st.divider()

st.button(
    "⏳ Generating Video... Please Wait"
    if st.session_state["is_generating"]
    else "🚀 Generate Annotation Video",
    type="primary",
    width="stretch",
    key="generate_video_button",
    disabled=(
        st.session_state["is_generating"]
        or not (question and narration)
    ),
    on_click=request_generation
)

if st.session_state["is_generating"]:
    st.info(
        "Generation in progress. "
        "Please wait and do not refresh the page."
    )

if st.session_state.pop("generation_requested", False):

    try:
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

        previous_video = st.session_state.pop("final_video", None)

        if previous_video:
            previous_path = Path(previous_video)
            if previous_path.parent.parent.resolve() == Path("outputs/web").resolve():
                shutil.rmtree(
                    previous_path.parent,
                    ignore_errors=True
                )

        gc.collect()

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

                if not generation_lock.acquire(blocking=False):
                    raise RuntimeError(
                        "Server is processing another video. "
                        "Please try again shortly."
                    )

                try:
                    run_pipeline_worker(
                        image_path=image_path,
                        audio_path=audio_path,
                        output_dir=output_dir,
                        fps=fps,
                        progress_callback=update_progress
                    )
                finally:
                    generation_lock.release()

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

                st.session_state["generation_error"] = str(error)

            finally:

                shutil.rmtree(input_dir, ignore_errors=True)

                if st.session_state.get("final_video") == str(
                    output_dir / "final_video.mp4"
                ):
                    for item in output_dir.iterdir():
                        if item.name != "final_video.mp4":
                            if item.is_file():
                                item.unlink(missing_ok=True)
                            elif item.is_dir():
                                shutil.rmtree(item, ignore_errors=True)
                else:
                    shutil.rmtree(output_dir, ignore_errors=True)

                gc.collect()

                print("Temporary files cleaned.", flush=True)

    except Exception as error:
        st.session_state["generation_error"] = str(error)

    finally:
        st.session_state["is_generating"] = False

    st.rerun()


if "generation_error" in st.session_state:
    st.error(st.session_state.pop("generation_error"))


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
            width="stretch"
        )

        st.caption(
            "Download your video before completing the session."
        )

        st.button(
            "✅ Done",
            width="stretch",
            on_click=finish_session
        )

st.divider()

st.caption(
    "AutoAnnotate AI | Automated Educational Annotation System"
)
