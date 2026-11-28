import sys
from pathlib import Path


def main():

    stage = sys.argv[1]
    input_path = sys.argv[2]
    output_path = sys.argv[3]

    if stage == "audio":

        from src.audio_processor import AudioProcessor

        processor = AudioProcessor()
        transcript = processor.transcribe(input_path)

        if not transcript:
            raise ValueError("No speech detected.")

        processor.save_transcript(
            transcript,
            output_path
        )

    elif stage == "ocr":

        from src.image_processor import ImageProcessor

        processor = ImageProcessor()

        results = processor.extract_text(input_path)

        processor.save_results(
            results,
            output_path
        )

        processor.visualize(
            input_path,
            results,
            str(
                Path(output_path).parent
                / "ocr_visualization.png"
            )
        )

    else:
        raise ValueError(f"Unknown stage: {stage}")

    print(f"{stage} worker completed.", flush=True)


if __name__ == "__main__":
    main()
