import argparse

from src.pipeline import AutoAnnotationPipeline


def main():

    parser = argparse.ArgumentParser(
        description="AutoAnnotate-AI"
    )

    parser.add_argument("--image", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--fps", type=int, default=30)

    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be positive")

    pipeline = AutoAnnotationPipeline(
        output_dir=args.output,
        fps=args.fps
    )

    pipeline.run(
        image_path=args.image,
        audio_path=args.audio
    )


if __name__ == "__main__":
    main()
