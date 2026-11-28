import os
import signal
import threading
import time
import shutil
from pathlib import Path


class GenerationCancelled(Exception):
    pass


class BackgroundJob:

    def __init__(self, input_dir, output_dir):

        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)

        self.lock = threading.Lock()
        self.cancel_event = threading.Event()

        self.process = None
        self.number = 1
        self.title = "Audio Preparation"
        self.state = "running"
        self.error = None
        self.started_at = time.time()
        self.processing_time = 0

    def update_progress(self, number, title):

        with self.lock:
            self.number = number
            self.title = title

    def attach_process(self, process):

        with self.lock:
            self.process = process

        if self.cancel_event.is_set():
            self.terminate_process()

    def terminate_process(self):

        with self.lock:
            process = self.process

        if process is None:
            return

        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return

        try:
            process.wait(timeout=3)
        except Exception:
            pass

        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    def cancel(self):

        with self.lock:
            if self.state != "running":
                return

            self.cancel_event.set()

        self.terminate_process()

    def run(self, worker, generation_lock, **kwargs):

        result = "failed"
        error = None

        try:

            if self.cancel_event.is_set():
                raise GenerationCancelled()

            worker(
                **kwargs,
                progress_callback=self.update_progress,
                job=self
            )

            if self.cancel_event.is_set():
                raise GenerationCancelled()

            final_video = self.output_dir / "final_video.mp4"

            if not final_video.exists():
                raise FileNotFoundError(
                    "Final video was not generated."
                )

            result = "completed"

        except GenerationCancelled:

            result = "cancelled"

        except Exception as exc:

            error = str(exc)

        finally:

            shutil.rmtree(
                self.input_dir,
                ignore_errors=True
            )

            with self.lock:

                if self.cancel_event.is_set():
                    result = "cancelled"

                if result == "completed":

                    for item in self.output_dir.iterdir():

                        if item.name == "final_video.mp4":
                            continue

                        if item.is_dir():
                            shutil.rmtree(
                                item,
                                ignore_errors=True
                            )
                        else:
                            try:
                                item.unlink(missing_ok=True)
                            except OSError:
                                pass

                else:

                    shutil.rmtree(
                        self.output_dir,
                        ignore_errors=True
                    )

                self.processing_time = (
                    time.time() - self.started_at
                )

                self.error = error
                self.process = None
                self.state = result

                generation_lock.release()

            print(
                f"Background job finished: {result}",
                flush=True
            )

            print(
                "Temporary file cleanup finished.",
                flush=True
            )

    def snapshot(self):

        with self.lock:

            return {
                "number": self.number,
                "title": self.title,
                "state": self.state,
                "error": self.error,
                "processing_time": self.processing_time,
                "cancel_requested": self.cancel_event.is_set()
            }
