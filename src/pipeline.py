import wave
import os
import sys
import json
import subprocess
import shutil
import time

from pathlib import Path



class AutoAnnotationPipeline:

    def __init__(
        self,
        output_dir="outputs",
        fps=30,
        progress_callback=None
    ):

        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.fps = fps
        self.progress_callback = progress_callback

    def show_stage(self, number, title):

        if self.progress_callback is not None:
            self.progress_callback(number, title)

        print("\n" + "=" * 60)
        print(f"STAGE {number}/9: {title}")
        print("=" * 60)

    def run_worker(self, stage, input_path, output_path):

        command = [
            sys.executable,
            "-u",
            "-m",
            "src.model_worker",
            stage,
            str(input_path),
            str(output_path)
        ]

        print(f"Starting {stage} worker...", flush=True)

        env = os.environ.copy()
        for key in [
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS"
        ]:
            env[key] = "2"

        try:
            result = subprocess.run(
                command,
                cwd=str(Path(__file__).resolve().parents[1]),
                env=env,
                timeout=900
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(
                f"{stage} worker timed out."
            ) from error

        print(f"Worker exit code: {result.returncode}", flush=True)

        if result.returncode != 0:
            raise RuntimeError(
                f"{stage} worker failed. "
                f"Exit code: {result.returncode}"
            )

        print(f"{stage} worker exited.", flush=True)

    def prepare_audio(self, audio_path):

        output_path = self.output_dir / "processed_audio.wav"

        if Path(audio_path).resolve() == output_path.resolve():
            raise ValueError("Input and processed audio paths must differ.")

        command = [
            "ffmpeg",
            "-y",
            "-i", str(audio_path),
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(output_path)
        ]

        subprocess.run(command, check=True)

        return str(output_path)

    def run(self, image_path, audio_path):

        start_time = time.time()

        image_path = str(Path(image_path).resolve())
        audio_path = str(Path(audio_path).resolve())

        if not Path(image_path).is_file():
            raise FileNotFoundError(image_path)

        if not Path(audio_path).is_file():
            raise FileNotFoundError(audio_path)

        if shutil.which("ffmpeg") is None:
            raise RuntimeError("FFmpeg is not installed.")

        transcript_path = str(
            self.output_dir / "transcript.json"
        )

        ocr_path = str(
            self.output_dir / "ocr_results.json"
        )

        plan_path = str(
            self.output_dir / "annotation_plan.json"
        )

        reviewed_path = str(
            self.output_dir / "reviewed_plan.json"
        )

        validated_path = str(
            self.output_dir / "validated_plan.json"
        )

        optimized_path = str(
            self.output_dir / "optimized_plan.json"
        )

        animation_path = str(
            self.output_dir / "animation.mp4"
        )

        final_path = str(
            self.output_dir / "final_video.mp4"
        )

        # STAGE 1: Audio preparation

        self.show_stage(1, "Audio Preparation")

        processed_audio = self.prepare_audio(audio_path)

        with wave.open(processed_audio, "rb") as audio:

            duration = (
                audio.getnframes()
                / audio.getframerate()
            )

        print(f"Audio duration: {duration:.2f}s")

        # STAGE 2: Audio transcription

        self.show_stage(2, "Audio Transcription")

        self.run_worker(
            "audio",
            processed_audio,
            transcript_path
        )

        with open(transcript_path, encoding="utf-8") as file:
            transcript = json.load(file)

        # STAGE 3: Question understanding

        self.show_stage(3, "Question Extraction")

        self.run_worker(
            "ocr",
            image_path,
            ocr_path
        )

        with open(ocr_path, encoding="utf-8") as file:
            ocr_results = json.load(file)

        # STAGE 4: AI annotation planning

        self.show_stage(4, "AI Annotation Planning")

        from src.annotation_planner import AnnotationPlanner

        planner = AnnotationPlanner()

        plan = planner.generate_plan(
            image_path=image_path,
            transcript_path=transcript_path,
            ocr_path=ocr_path
        )

        planner.save_plan(
            plan,
            plan_path
        )

        # STAGE 5: Annotation review

        self.show_stage(5, "Annotation Review")

        from src.annotation_reviewer import AnnotationReviewer

        reviewer = AnnotationReviewer()

        reviewed_plan = reviewer.review_plan(
            image_path=image_path,
            transcript_path=transcript_path,
            ocr_path=ocr_path,
            plan_path=plan_path
        )

        reviewer.save_plan(
            reviewed_plan,
            reviewed_path
        )

        # STAGE 6: Layout validation

        self.show_stage(6, "Adaptive Layout Validation")

        from src.plan_validator import PlanValidator

        validator = PlanValidator()

        validated_plan = validator.validate_plan(
            reviewed_plan,
            ocr_results,
            transcript
        )

        validator.save_plan(
            validated_plan,
            validated_path
        )

        # STAGE 7: Annotation optimization

        self.show_stage(7, "Annotation Optimization")

        from src.annotation_optimizer import AnnotationOptimizer

        optimizer = AnnotationOptimizer()

        optimized_plan = optimizer.optimize_plan(
            validated_plan,
            ocr_results,
            transcript
        )

        optimizer.save_plan(
            optimized_plan,
            optimized_path
        )

        if not optimized_plan.get("annotations"):
            raise ValueError("No valid annotations generated.")

        # STAGE 8: Animation generation

        self.show_stage(8, "Animation Rendering")

        from src.advanced_animation_engine import AdvancedAnimationEngine

        engine = AdvancedAnimationEngine(
            image_path=image_path,
            fps=self.fps
        )

        engine.generate_video(
            plan=optimized_plan,
            output_path=animation_path,
            duration=duration
        )

        # STAGE 9: Audio and video merging

        self.show_stage(9, "Final Video Generation")

        from src.video_generator import VideoGenerator

        generator = VideoGenerator()

        generator.merge_audio(
            animation_path,
            processed_audio,
            final_path
        )

        if not Path(final_path).is_file():
            raise RuntimeError("Final video was not created.")

        elapsed = time.time() - start_time

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)

        print(f"Video duration: {duration:.2f}s")

        print(
            "Total annotations:",
            len(optimized_plan["annotations"])
        )

        print(
            "Solution pages:",
            optimized_plan.get("total_pages", 1)
        )

        print(f"Processing time: {elapsed:.2f}s")
        print(f"Final video: {final_path}")

        if self.progress_callback is not None:
            self.progress_callback(10, "Completed")

        return final_path
