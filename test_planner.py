
from src.annotation_planner import AnnotationPlanner


planner = AnnotationPlanner()

plan = planner.generate_plan(
    image_path="inputs/question.png",
    transcript_path="outputs/transcript.json",
    ocr_path="outputs/ocr_results.json"
)

planner.save_plan(
    plan,
    "outputs/annotation_plan.json"
)

print("\nGenerated Annotations:\n")

for annotation in plan["annotations"]:

    print(
        f"[{annotation['start_time']}s - "
        f"{annotation['end_time']}s] "
        f"{annotation['action']} : "
        f"{annotation.get('text', '')}"
    )
