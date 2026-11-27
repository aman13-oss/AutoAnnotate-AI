
import json

from src.plan_validator import PlanValidator


with open("outputs/reviewed_plan.json") as file:
    plan = json.load(file)


with open("outputs/ocr_results.json") as file:
    ocr_results = json.load(file)


with open("outputs/transcript.json") as file:
    transcript = json.load(file)


validator = PlanValidator()

validated_plan = validator.validate_plan(
    plan,
    ocr_results,
    transcript
)

validator.save_plan(
    validated_plan,
    "outputs/validated_plan.json"
)


print("\nValidated Annotations:\n")

for annotation in validated_plan["annotations"]:

    print(
        annotation["action"],
        "|",
        annotation.get("text", ""),
        "|",
        annotation.get(
            "position",
            annotation.get("center", "")
        )
    )
