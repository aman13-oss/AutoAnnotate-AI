import sys
import os
import resource

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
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

        from src.tesseract_processor import TesseractProcessor

        print("OCR backend: tesseract", flush=True)

        processor = TesseractProcessor()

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

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    print(f"Worker peak RAM: {peak / divisor:.2f} MB", flush=True)
    print(f"{stage} worker completed.", flush=True)


if __name__ == "__main__":
    main()
