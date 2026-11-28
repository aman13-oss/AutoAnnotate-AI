from src.gemini_retry import generate_with_retry

import os
import json
import cv2

from google import genai
from google.genai import types
from dotenv import load_dotenv


class AnnotationPlanner:

    def __init__(self):

        load_dotenv()

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("Gemini API key not found!")

        self.client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=60000
            )
        )

        self.model = "gemini-3.5-flash-lite"

    def generate_plan(
        self,
        image_path,
        transcript_path,
        ocr_path
    ):

        with open(
            transcript_path, "r", encoding="utf-8"
        ) as file:

            transcript = json.load(file)

        with open(
            ocr_path, "r", encoding="utf-8"
        ) as file:

            ocr_results = json.load(file)

        with open(image_path, "rb") as file:

            image_bytes = file.read()

        image = cv2.imread(image_path)

        if image is None:

            raise ValueError(
                "Question image not found!"
            )

        height, width = image.shape[:2]

        # Assign unique IDs to OCR text regions
        indexed_ocr = []

        for index, item in enumerate(ocr_results):

            indexed_ocr.append({
                "ocr_id": index,
                "text": item["text"],
                "confidence": item["confidence"],
                "bbox": item["bbox"]
            })

        audio_duration = max(
            segment["end"]
            for segment in transcript
        )

        prompt = f"""
You are an expert educational video annotation planner.

Your task is to generate natural, intelligent,
teacher-like annotations synchronized with narration.

Behave like an experienced teacher explaining
a question on a digital whiteboard.

IMAGE DIMENSIONS:

Width: {width}
Height: {height}

AUDIO DURATION:

{audio_duration} seconds

AUDIO TRANSCRIPT WITH WORD TIMESTAMPS:

{json.dumps(transcript, ensure_ascii=False)}

INDEXED OCR RESULTS WITH COORDINATES:

{json.dumps(indexed_ocr, ensure_ascii=False)}


SECTION 1: QUESTION UNDERSTANDING

1. Understand the original question image.

2. Understand the teacher's explanation.

3. Identify all important information:

   - Given numerical values
   - Mathematical expressions
   - Equations and formulas
   - Initial conditions
   - Constraints
   - Important keywords
   - Required unknown quantities
   - Correct answer options

4. Correct mathematical transcription and OCR
   errors using the original image.

5. Mathematical OCR can have low confidence.
   Do not ignore mathematical expressions
   only because OCR confidence is low.

6. Ignore logos, decorative elements and
   background watermarks.



SECTION 2: SELECTIVE SEMANTIC UNDERLINING

7. Underline ONLY information explicitly given
   in the original question.

8. Eligible targets are:

   - Given numerical values with or without units
   - Coordinate pairs and ordered pairs
   - Numerical coordinates of mathematical points
   - Given mathematical equations
   - Numerical initial conditions
   - Given numerical constants
   - Numerical constraints

9. Every underline must contain:

   - target_text
   - target_type
   - target_scope
   - target_ocr_ids
   - start_point
   - end_point
   - start_time
   - end_time

10. Allowed target types:

    - equation
    - given_value
    - initial_condition
    - constant
    - numerical_constraint
    - coordinate

11. Underline only the exact numerical value
    or mathematical expression.

12. NEVER underline:

    - Entire question statements
    - Required unknown quantities
    - Descriptive sentences
    - General keywords
    - Verbal initial conditions
    - Answer options
    - Introductory words
    - Logos or watermarks

13. For numerical initial conditions,
    underline only the mathematical expression,
    not the surrounding descriptive sentence.

14. For partial OCR matches, set target_scope
    to "partial".

15. For complete mathematical expressions,
    set target_scope to "full".

16. Include all relevant OCR IDs when a given
    equation is split across multiple OCR regions.

17. Correct mathematical OCR errors using
    the original question image.

18. If reliable OCR coordinates are unavailable,
    use visual coordinates and return an empty
    target_ocr_ids list.

19. Underline coordinates must be immediately
    below the exact target without crossing
    other question text.

20. Synchronize each underline with the teacher's
    spoken reference to that numerical value
    or equation.

21. Review all given numerical information
    before returning the annotation plan.

22. Do not duplicate underlines.

23. If the question contains no eligible
    numerical information, generate no underlines.

24. Never generate unnecessary annotations.

25. Coordinate pairs are eligible numerical targets,
    even when they do not contain units or equations.

26. Treat each coordinate pair as a separate target.
    Examples: (1, 2), (4, 6), (-3, 5).

27. For coordinate pairs:
    - Use target_type "coordinate".
    - Use target_scope "partial".
    - Include the relevant OCR IDs.
    - Underline only the coordinate pair.
    - Synchronize with its spoken reference.
    - Never underline the surrounding sentence.

28. If coordinate OCR is unreliable, use accurate
    visual coordinates and empty target_ocr_ids.



SECTION 3: GRANULAR SOLUTION WRITING

21. Analyze the complete narration before
    generating mathematical annotations.

22. Break every mathematical derivation into
    individual logical steps.

23. Never combine a complete derivation into
    a single write annotation.

24. Generate separate annotations for:

    - Formula introduction
    - Substitution of given values
    - Intermediate calculations
    - Simplification
    - Applying conditions
    - Solving equations
    - Individual mathematical results
    - Final answer

25. Include every intermediate mathematical
    step explicitly explained by the teacher.

26. If the teacher explains a calculation
    across multiple transcript segments,
    generate separate annotations for each
    meaningful mathematical step.

27. Synchronize each step with its relevant
    spoken words using word-level timestamps.

28. Do not wait until the entire derivation
    is completed before displaying it.

29. Never combine mathematical results that
    are announced at different timestamps.

30. Use valid LaTeX compatible with
    Matplotlib MathText.

31. Assign sequential step_index values
    starting from 1.

32. Use consistent blue writing color.

33. Do not invent mathematical steps that
    are absent from the narration.

34. Never reveal future results early.

35. Underline only given numerical values,
    mathematical equations, numerical initial
    conditions and numerical constraints.
    Never underline required quantities
    or descriptive sentences.

36. Before returning the final JSON, verify
    that no narrated mathematical step
    has been omitted.




37. Explicitly write the original given equation
    when the teacher introduces or reuses it
    as part of the solution.

38. Preserve every narrated mathematical
    operation, including:

    - Formula introduction
    - Differentiation
    - Integration
    - Substitution
    - Multiplication
    - Division
    - Expansion
    - Factorization
    - Simplification
    - Applying mathematical conditions

39. If the teacher verbally explains an
    intermediate calculation before announcing
    its simplified result, generate separate
    write annotations for both.

40. Do not jump directly from an original
    expression to its simplified result
    when intermediate operations are narrated.

41. Generate individual annotations for
    mathematical results announced separately.

42. Use the corresponding word timestamps
    to synchronize each individual result.

43. Perform a final completeness audit against
    the entire transcript before returning JSON.

44. Never invent calculations that the
    teacher has not explained.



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


SECTION 4: SOLUTION LAYOUT

29. Identify available writing space.

30. Keep solution steps visually organized.

31. Prefer a top-to-bottom writing arrangement.

32. Maintain consistent left alignment
    and spacing between consecutive steps.

33. If a column becomes full, continue
    in the next available column.

34. Do not return to earlier unused spaces
    for later solution steps.

35. Place the final answer after the
    preceding mathematical steps.

36. Do not overlap existing question text,
    answer options or previous annotations.

37. A faint background watermark is not
    necessarily an obstacle to writing.


SECTION 5: AUDIO SYNCHRONIZATION

38. Use word-level timestamps for precise timing.

39. Begin each annotation when the teacher
    starts discussing its relevant content.

40. Use realistic writing durations.

41. Avoid unnecessarily long animations.

42. Avoid revealing future mathematical steps.

43. Avoid overlapping annotation time intervals.

44. Circle the correct option when the teacher
    announces the answer.

45. Keep all timestamps within the audio duration.

46. Sort annotations by start_time.


SECTION 6: SUPPORTED ACTIONS

- write
- underline
- highlight
- circle
- arrow
- line


SECTION 7: OUTPUT FORMAT

Return only a valid JSON object.

Use the following structure:

{{
    "image_width": {width},
    "image_height": {height},

    "annotations": [

        {{
            "action": "underline",

            "target_text": "important equation",

            "target_type": "equation",

            "target_ocr_ids": [2, 3],

            "start_time": 10.0,

            "end_time": 11.5,

            "start_point": [500, 250],

            "end_point": [800, 250],

            "color": "blue"
        }},

        {{
            "action": "write",

            "step_index": 1,

            "text": "example equation",

            "start_time": 20.0,

            "end_time": 23.0,

            "position": [500, 400],

            "color": "blue"
        }},

        {{
            "action": "circle",

            "target_text": "(B) 4",

            "target_ocr_ids": [8],

            "start_time": 40.0,

            "end_time": 41.0,

            "center": [100, 500],

            "radius": 45,

            "color": "red"
        }}
    ]
}}

For highlight, use start_point and end_point
as opposite corners of the rectangle.

For arrow and line, use start_point and end_point.

All coordinates must be inside the image.

The example coordinates, equations, OCR IDs
and timestamps are illustrative only.

Generate actual values from the provided
question image, OCR results and narration.

Return JSON only.
"""

        print("Generating AI annotation plan...")

        print(f"Image resolution: {width}x{height}")

        print(f"Audio duration: {audio_duration:.2f}s")

        print(f"OCR regions: {len(indexed_ocr)}")

        response = generate_with_retry(
            self.client,

            model=self.model,

            contents=[
                prompt,

                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png"
                )
            ],

            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1
            )
        )

        if not response.text:

            raise ValueError(
                "Gemini returned an empty response!"
            )

        plan = json.loads(response.text)

        if "annotations" not in plan:

            raise ValueError(
                "Invalid annotation plan received!"
            )

        plan["annotations"].sort(
            key=lambda item: item["start_time"]
        )

        print("\nAnnotation plan generated successfully!")

        print(
            f"Total annotations: "
            f"{len(plan['annotations'])}"
        )

        print("\nDetected semantic targets:")

        for annotation in plan["annotations"]:

            if annotation["action"] == "underline":

                print(
                    f"Target: "
                    f"{annotation.get('target_text')}"
                )

                print(
                    f"Type: "
                    f"{annotation.get('target_type')}"
                )

                print(
                    f"OCR IDs: "
                    f"{annotation.get('target_ocr_ids')}"
                )

                print(
                    f"Coordinates: "
                    f"{annotation.get('start_point')} "
                    f"-> {annotation.get('end_point')}"
                )

                print()

        return plan

    def save_plan(self, plan, output_path):

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                plan,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("Annotation plan saved successfully!")
