
import json

from src.annotation_optimizer import AnnotationOptimizer


with open("outputs/validated_plan.json") as file:
    plan = json.load(file)


with open("outputs/ocr_results.json") as file:
    ocr_results = json.load(file)


with open("outputs/transcript.json") as file:
    transcript = json.load(file)


optimizer = AnnotationOptimizer()

optimized_plan = optimizer.optimize_plan(
    plan,
    ocr_results,
    transcript
)

optimizer.save_plan(
    optimized_plan,
    "outputs/optimized_plan.json"
)


print("\nOptimized Annotations:\n")

for annotation in optimized_plan["annotations"]:

    start = annotation["start_time"]
    end = annotation["end_time"]

    duration = end - start

    print(
        f"[{start:.2f}s - {end:.2f}s] "
        f"{annotation['action']} | "
        f"{annotation.get('text', '')} | "
        f"Duration: {duration:.2f}s"
    )

    if annotation["action"] == "underline":

        print(
            "Coordinates:",
            annotation["start_point"],
            annotation["end_point"]
        )
