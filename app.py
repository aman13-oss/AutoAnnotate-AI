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
from src.background_job import BackgroundJob



def run_pipeline_worker(
    image_path,
    audio_path,
    output_dir,
    fps,
    progress_callback,
    job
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

        job.attach_process(process)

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


if "background_job" not in st.session_state:
    st.session_state["background_job"] = None

if "generation_cancelled" not in st.session_state:
    st.session_state["generation_cancelled"] = False


def restart_generation():
    st.session_state["background_job"] = None
    st.session_state["generation_cancelled"] = False
    st.session_state["generation_requested"] = False
    st.session_state["is_generating"] = False
    st.session_state["upload_version"] += 1
    gc.collect()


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
- Tesseract OCR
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


if st.session_state["generation_cancelled"]:

    st.warning("Video generation cancelled.")

    st.info(
        "Processing has been stopped. "
        "Restart to upload new files."
    )

    st.button(
        "🔄 Restart",
        type="primary",
        width="stretch",
        on_click=restart_generation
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

    input_dir = None
    output_dir = None
    lock_acquired = False

    try:

        if not generation_lock.acquire(blocking=False):
            raise RuntimeError(
                "Server is processing another video. "
                "Please try again shortly."
            )

        lock_acquired = True

        run_id = uuid.uuid4().hex[:10]

        input_dir = Path("inputs/web") / run_id
        output_dir = Path("outputs/web") / run_id

        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_path = input_dir / "question.png"

        audio_path = input_dir / (
            "narration" + Path(narration.name).suffix
        )

        with Image.open(question) as uploaded_image:

            image = uploaded_image.convert("RGB")
            width, height = image.size

            image = image.crop((
                0, 0,
                width - width % 2,
                height - height % 2
            ))

            image.save(image_path)
            image.close()

        audio_path.write_bytes(narration.getvalue())

        previous_video = st.session_state.pop(
            "final_video", None
        )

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

        gc.collect()

        job = BackgroundJob(input_dir, output_dir)

        thread = threading.Thread(
            target=job.run,
            args=(run_pipeline_worker, generation_lock),
            kwargs={
                "image_path": image_path,
                "audio_path": audio_path,
                "output_dir": output_dir,
                "fps": fps
            },
            daemon=True
        )

        st.session_state["background_job"] = job

        thread.start()
        lock_acquired = False

    except Exception as error:

        if lock_acquired:
            generation_lock.release()

        if input_dir is not None:
            shutil.rmtree(input_dir, ignore_errors=True)

        if output_dir is not None:
            shutil.rmtree(output_dir, ignore_errors=True)

        st.session_state["background_job"] = None
        st.session_state["is_generating"] = False
        st.session_state["generation_error"] = str(error)

        st.rerun()


@st.fragment(run_every=1.0)
def monitor_generation():

    job = st.session_state.get("background_job")

    if job is None:
        return

    snapshot = job.snapshot()
    state = snapshot["state"]

    if state == "completed":

        st.session_state["final_video"] = str(
            job.output_dir / "final_video.mp4"
        )

        st.session_state["processing_time"] = (
            snapshot["processing_time"]
        )

        st.session_state["background_job"] = None
        st.session_state["is_generating"] = False

        gc.collect()
        st.rerun()

    elif state == "cancelled":

        st.session_state["background_job"] = None
        st.session_state["is_generating"] = False
        st.session_state["generation_cancelled"] = True

        gc.collect()
        st.rerun()

    elif state == "failed":

        st.session_state["generation_error"] = (
            snapshot["error"] or "Video generation failed."
        )

        st.session_state["background_job"] = None
        st.session_state["is_generating"] = False

        st.rerun()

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

    number = snapshot["number"]
    title = snapshot["title"]

    percentage = int(
        min(number - 1, 9) / 9 * 100
    )

    with st.container(border=True):

        st.subheader("Generating annotated video...")

        message = (
            "Finalizing video..."
            if number == 10
            else f"Stage {number}/9: {title}"
        )

        st.progress(
            percentage,
            text=f"{percentage}% | {message}"
        )

        rows = []

        for index, stage in enumerate(stages, 1):

            if index < number:
                symbol, status = "✅", "Completed"

            elif index == number:
                symbol, status = "🔄", "Processing..."

            else:
                symbol, status = "⏳", "Waiting"

            rows.append(
                f"{symbol} **{stage}** — {status}"
            )

        st.markdown("\n\n".join(rows))

        if snapshot["cancel_requested"]:
            st.warning("Stopping generation...")

        if st.button(
            "⏹ Stop Generation",
            type="primary",
            width="stretch",
            key="stop_generation_button",
            disabled=snapshot["cancel_requested"]
        ):
            job.cancel()
            st.rerun()


if st.session_state.get("background_job") is not None:
    monitor_generation()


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
