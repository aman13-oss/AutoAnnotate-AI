from src.gemini_retry import generate_with_retry
import os
import json
import copy
import math

from google import genai
from google.genai import types
from dotenv import load_dotenv


class AnnotationReviewer:

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:

            raise ValueError(
                "Gemini API key not found!"
            )

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=60000
            )
        )

        self.model = "gemini-3.5-flash-lite"

    def review_plan(
        self,
        image_path,
        transcript_path,
        ocr_path,
        plan_path
    ):

        with open(
            transcript_path, "r", encoding="utf-8"
        ) as file:

            transcript = json.load(file)

        with open(
            ocr_path, "r", encoding="utf-8"
        ) as file:

            ocr_results = json.load(file)

        with open(
            plan_path, "r", encoding="utf-8"
        ) as file:

            original_plan = json.load(file)

        with open(image_path, "rb") as file:

            image_bytes = file.read()

        indexed_ocr = []

        for index, item in enumerate(ocr_results):

            indexed_ocr.append({
                "ocr_id": index,
                "text": item["text"],
                "confidence": item["confidence"],
                "bbox": item["bbox"]
            })

        width = original_plan["image_width"]
        height = original_plan["image_height"]

        audio_duration = max(
            segment["end"]
            for segment in transcript
        )

        prompt = f"""
You are an expert educational annotation reviewer.

An AI system has already generated annotations
for a teacher's educational video.

Your responsibility is to identify missing
annotations and improve annotation completeness.

Do not regenerate the existing plan.
Return only necessary missing annotations.


IMAGE INFORMATION:

Width: {width}
Height: {height}

Audio duration: {audio_duration} seconds


ORIGINAL QUESTION:

Inspect the attached question image carefully.


AUDIO TRANSCRIPT WITH WORD TIMESTAMPS:

{json.dumps(transcript, ensure_ascii=False)}


INDEXED OCR REGIONS:

{json.dumps(indexed_ocr, ensure_ascii=False)}


EXISTING ANNOTATION PLAN:

{json.dumps(original_plan, ensure_ascii=False)}



REVIEW SECTION 1: MANDATORY UNDERLINE AUDIT

Perform an independent audit of each category:

A. GIVEN VALUES
B. GIVEN EQUATIONS
C. INITIAL CONDITIONS
D. PHYSICAL CONDITIONS
E. CONSTRAINTS
F. REQUIRED QUANTITIES

For every category:

1. Identify relevant information in the image.
2. Find when the teacher discusses it.
3. Check whether an existing annotation covers it.
4. If relevant information is missing,
   generate a new underline annotation.

Do not stop after identifying one missing target.

Complete all six categories independently.

MULTI-LINE UNDERLINE RULES:

- Never combine different text lines into
  a single underline annotation.

- If a condition spans multiple lines,
  create one underline action per line.

- Each underline must have its own target_text,
  coordinates and timestamps.

- If the target occupies only part of an OCR
  region, use precise visual coordinates
  and an empty target_ocr_ids list.

- Use OCR IDs only when the entire OCR region
  corresponds to the intended target.

- Do not include unrelated surrounding words.

- Place underlines immediately below the text.

- Ignore logos and watermarks.

- Audit every given coordinate pair separately.
If a spoken coordinate pair is missing an underline,
add an annotation with target_type "coordinate"
and target_scope "partial".

Underline only the exact coordinate pair,
not the surrounding question sentence.

Synchronize it with the teacher's spoken reference.

Do not duplicate existing underlines.

- Only annotate information relevant to
  the teacher's explanation.


REVIEW SECTION 2: MATHEMATICAL STEP AUDIT

Review every transcript segment chronologically.

For each segment:

1. Identify mathematical operations explained
   by the teacher.

2. Extract the mathematical expressions
   corresponding to those operations.

3. Compare each expression with the
   existing annotation plan.

4. Add missing mathematical expressions
   at their corresponding narration timestamps.

Independently check for:

- Formula introduction
- Substitution of given expressions
- Individual derivative calculations
- Intermediate arithmetic calculations
- Expansion of expressions
- Simplification
- Applying mathematical conditions
- Factorization
- Solving individual factors
- Individual results
- Final answer

IMPORTANT:

A final simplified expression does not mean
that intermediate calculations are covered.

If the teacher explicitly explains an
intermediate calculation, it must appear
as a separate write annotation.

Do not skip an intermediate step simply
because the next equation is mathematically
equivalent.

Use valid LaTeX compatible with
Matplotlib MathText.

Never invent calculations that are not
supported by the narration.

Before returning the JSON, complete both
the underline audit and mathematical audit.


REVIEW SECTION 3: SYNCHRONIZATION

Use word-level timestamps to determine
when each missing annotation should appear.

Never reveal mathematical results before
the teacher explains them.

Avoid overlapping existing annotation
time intervals whenever possible.

Use realistic annotation durations.

Keep timestamps within the audio duration.


REVIEW SECTION 4: COORDINATES

All coordinates must be inside the image.

For underline annotations, use coordinates
immediately below the relevant text.

For write annotations, provide a reasonable
position in the available writing area.

A separate layout validator will correct
writing positions later.


OUTPUT FORMAT:

Return only a valid JSON object.

{{
    "review_summary": {{
        "missing_underlines": 0,
        "missing_writing_steps": 0
    }},

    "missing_annotations": [

        {{
            "action": "underline",
            "target_text": "important condition",
            "target_type": "initial_condition",
            "target_ocr_ids": [],
            "start_time": 5.0,
            "end_time": 6.0,
            "start_point": [100, 200],
            "end_point": [300, 200],
            "color": "blue"
        }},

        {{
            "action": "write",
            "text": "missing mathematical step",
            "start_time": 30.0,
            "end_time": 33.0,
            "position": [500, 500],
            "color": "blue"
        }}
    ]
}}

The example values are illustrative only.

Generate actual annotations using the
question image, OCR and narration.

If nothing is missing, return an empty
missing_annotations list.

Return JSON only.
"""

        print("\nStarting dual-pass annotation review...")
        print(f"Original annotations: {len(original_plan['annotations'])}")

        missing_annotations = self.review_underlines(prompt, image_bytes)
        missing_annotations += self.review_mathematics(prompt, image_bytes)

        reviewed_plan = copy.deepcopy(
            original_plan
        )

        added_annotations = []

        for annotation in missing_annotations:

            if not isinstance(annotation, dict):
                continue

            action = annotation.get("action")

            if action not in {
                "underline",
                "write"
            }:

                continue

            required_keys = {
                "start_time",
                "end_time"
            }

            if action == "underline":

                required_keys.update({
                    "target_text",
                    "start_point",
                    "end_point"
                })

            elif action == "write":

                required_keys.update({
                    "text",
                    "position"
                })

            if not required_keys.issubset(annotation):

                continue

            try:

                start = max(
                    0.0,
                    float(annotation["start_time"])
                )

                end = min(
                    audio_duration,
                    float(annotation["end_time"])
                )

            except (ValueError, TypeError):

                continue

            if not (math.isfinite(start) and math.isfinite(end)) or end <= start:

                continue

            annotation["start_time"] = start
            annotation["end_time"] = end

            if self.is_duplicate(
                annotation,
                reviewed_plan["annotations"]
            ):

                continue

            reviewed_plan["annotations"].append(
                annotation
            )

            added_annotations.append(annotation)

        reviewed_plan["annotations"].sort(
            key=lambda item: item["start_time"]
        )

        # Refresh sequential writing step numbers

        step_index = 1

        for annotation in reviewed_plan["annotations"]:

            if annotation["action"] == "write":

                annotation["step_index"] = step_index

                step_index += 1

        print("\nDual-pass review completed!")

        print(
            f"New annotations added: "
            f"{len(added_annotations)}"
        )

        print(
            f"Total reviewed annotations: "
            f"{len(reviewed_plan['annotations'])}"
        )

        print("\nMissing annotations recovered:")

        for annotation in added_annotations:

            print(
                f"[{annotation['start_time']:.2f}s"
                f" - {annotation['end_time']:.2f}s]"
            )

            print(
                f"Action: {annotation['action']}"
            )

            if annotation["action"] == "underline":

                print(
                    f"Target: "
                    f"{annotation.get('target_text')}"
                )

                print(
                    f"OCR IDs: "
                    f"{annotation.get('target_ocr_ids')}"
                )

            elif annotation["action"] == "write":

                print(
                    f"Equation: "
                    f"{annotation.get('text')}"
                )

            print()

        reviewed_plan["review_summary"] = {
            "original_annotations": len(original_plan["annotations"]),
            "added_underlines": sum(a["action"] == "underline" for a in added_annotations),
            "added_writing_steps": sum(a["action"] == "write" for a in added_annotations),
            "total_annotations": len(reviewed_plan["annotations"])
        }
        return reviewed_plan

    def request_review(self, prompt, image_bytes, action):
        response = generate_with_retry(
            self.client,
            model=self.model,
            contents=[prompt, types.Part.from_bytes(
                data=image_bytes, mime_type="image/png")],
            config=types.GenerateContentConfig(
                response_mime_type="application/json", temperature=0.0)
        )
        if not response.text:
            raise ValueError("Gemini returned an empty review!")
        result = json.loads(response.text)
        items = result.get("missing_annotations", [])
        if not isinstance(items, list):
            raise ValueError("Invalid review response!")
        items = [item for item in items if isinstance(item, dict)
                 and item.get("action") == action]
        print(f"{action} candidates: {len(items)}")
        return items

    def review_underlines(self, prompt, image_bytes):

        print("\nPASS 1: Reviewing selective underlines...")

        start = prompt.index("REVIEW SECTION 2:")
        end = prompt.index("REVIEW SECTION 3:")

        prompt = prompt[:start] + prompt[end:]

        prompt += """
Return ONLY missing underline annotations.

Underline exclusively:
- Given numerical values with or without units
- Coordinate pairs and ordered pairs
- Numerical coordinates of mathematical points
- Given mathematical equations
- Numerical initial conditions
- Given numerical constants
- Numerical constraints

Never underline descriptive sentences,
required quantities, verbal conditions,
general keywords or answer options.

Underline only exact numerical values
and mathematical expressions.

Do not duplicate existing underlines.

If all eligible targets are already covered,
return an empty missing_annotations list.
"""

        candidates = self.request_review(
            prompt, image_bytes, "underline"
        )

        filtered = [
            item for item in candidates
            if self.is_valid_underline(item)
        ]

        print(f"Accepted selective underlines: {len(filtered)}")

        return filtered

    def is_valid_underline(self, annotation):

        target_type = annotation.get("target_type", "")
        target = annotation.get("target_text", "").strip()

        allowed_types = {
            "equation",
            "given_value",
            "initial_condition",
            "constant",
            "numerical_constraint",
            "coordinate"
        }

        if target_type not in allowed_types or not target:
            return False

        if target_type == "equation":
            return any(c in target for c in "=+-*/^")

        return any(c.isdigit() for c in target)

    def review_mathematics(self, prompt, image_bytes):
        print("\nPASS 2: Reviewing mathematical steps...")
        start = prompt.index("REVIEW SECTION 1:")
        end = prompt.index("REVIEW SECTION 2:")
        prompt = prompt[:start] + prompt[end:]
        prompt += """

FORMULA HEADING RULES:

- When the teacher explicitly introduces a named
  formula, write its name as a separate heading
  before writing the corresponding equation.

- Examples:
  Distance Formula:
  Quadratic Formula:
  Pythagoras Theorem:
  Newton's Second Law:

- Use a separate write annotation for the heading.
- Preserve visible spaces between words.
- Use MathText-compatible formatting.
- Use consistent blue writing color.
- Synchronize the heading with the narration.
- Do not duplicate existing headings.
- Do not invent formula names.
- Preserve all mathematical solution steps.
- Keep each heading before its corresponding equation.


SPECIALIST OVERRIDE: Return ONLY write actions.
Inspect narration between existing equations for explicitly explained
intermediate operations, especially unsimplified calculations.
Include source_segment_ids (zero-based transcript indices) for evidence.
Do not add unsupported or duplicate steps. Use MathText-compatible LaTeX.
"""
        return self.request_review(prompt, image_bytes, "write")

    def normalize_text(self, text):

        return "".join(
            str(text).lower().split()
        )

    def is_duplicate(
        self,
        annotation,
        existing_annotations
    ):

        action = annotation["action"]

        for existing in existing_annotations:

            if existing["action"] != action:

                continue

            if action == "write":

                new_text = self.normalize_text(
                    annotation.get("text", "")
                )

                old_text = self.normalize_text(
                    existing.get("text", "")
                )

                if new_text == old_text:

                    return True

            elif action == "underline":

                new_target = self.normalize_text(
                    annotation.get("target_text", "")
                )

                old_target = self.normalize_text(
                    existing.get("target_text", "")
                )

                new_ids = set(
                    annotation.get(
                        "target_ocr_ids", []
                    ) or []
                )

                old_ids = set(
                    existing.get(
                        "target_ocr_ids", []
                    ) or []
                )

                if new_ids and new_ids == old_ids and new_target == old_target:

                    return True

                if new_target and new_target == old_target:

                    if (
                        annotation.get("start_point")
                        == existing.get("start_point")
                        and annotation.get("end_point")
                        == existing.get("end_point")
                    ):

                        return True

        return False

    def save_plan(self, plan, output_path):

        with open(
            output_path, "w", encoding="utf-8"
        ) as file:

            json.dump(
                plan,
                file,
                indent=4,
                ensure_ascii=False
            )

        print(
            "Reviewed annotation plan saved successfully!"
        )

        print(f"Saved to: {output_path}")
