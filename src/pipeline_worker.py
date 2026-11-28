import os
import sys
import json
import argparse
import resource

for key in [
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS"
]:
    os.environ[key] = "2"


def report_progress(number, title):

    event = {
        "number": number,
        "title": title
    }

    print(
        "PIPELINE_PROGRESS:" + json.dumps(event),
        flush=True
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--image", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fps", type=int, default=30)

    args = parser.parse_args()

    from src.pipeline import AutoAnnotationPipeline

    pipeline = AutoAnnotationPipeline(
        output_dir=args.output,
        fps=args.fps,
        progress_callback=report_progress
    )

    try:

        final_video = pipeline.run(
            image_path=args.image,
            audio_path=args.audio
        )

        print(f"Final video: {final_video}", flush=True)

    finally:

        peak = resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss

        divisor = (
            1024 * 1024
            if sys.platform == "darwin"
            else 1024
        )

        print(
            f"Pipeline worker peak RAM: "
            f"{peak / divisor:.2f} MiB",
            flush=True
        )


if __name__ == "__main__":
    main()
