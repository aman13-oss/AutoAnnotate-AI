
from src.annotation_reviewer import AnnotationReviewer


reviewer = AnnotationReviewer()

reviewed_plan = reviewer.review_plan(

    image_path="inputs/question.png",

    transcript_path="outputs/transcript.json",

    ocr_path="outputs/ocr_results.json",

    plan_path="outputs/annotation_plan.json"
)

reviewer.save_plan(
    reviewed_plan,
    "outputs/reviewed_plan.json"
)

print("\nReviewed Annotations:")

for annotation in reviewed_plan["annotations"]:

    print(
        f"[{annotation['start_time']:.2f}s"
        f" - {annotation['end_time']:.2f}s]"
        f" | {annotation['action']}"
        f" | {annotation.get('text', annotation.get('target_text', ''))}"
    )
