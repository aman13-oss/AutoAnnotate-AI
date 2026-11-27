
from src.image_processor import ImageProcessor


processor = ImageProcessor()

results = processor.extract_text(
    "inputs/question.png"
)

processor.save_results(
    results,
    "outputs/ocr_results.json"
)

processor.visualize(
    "inputs/question.png",
    results,
    "outputs/ocr_visualization.png"
)
