
import json
import copy
import re
import math

from difflib import SequenceMatcher
from src.plan_validator import PlanValidator


class AnnotationOptimizer:

    def __init__(self):

        self.validator = PlanValidator()

        self.writing_speed = 180
        self.line_speed = 500
        self.circle_duration = 0.9
        self.underline_padding = 8

    def get_bbox(self, item):

        return self.validator.get_bbox(item)

    def merge_bboxes(self, boxes):

        if not boxes:
            return None

        return [
            min(box[0] for box in boxes),
            min(box[1] for box in boxes),
            max(box[2] for box in boxes),
            max(box[3] for box in boxes)
        ]

    def normalize_text(self, text):

        return re.sub(
            r"\s+",
            "",
            str(text).lower()
        )

    def character_width(self, character):

        if character.isspace():
            return 0.45

        if character in "ilI.,:;!'|":
            return 0.40

        if character in "mwMW@":
            return 1.35

        if character.isupper():
            return 1.10

        return 1.0

    def phrase_bbox(self, target, item):

        original_text = item["text"]

        target_normalized = self.normalize_text(
            target
        )

        if not target_normalized:
            return None

        normalized_text = ""
        index_map = []

        for index, character in enumerate(
            original_text
        ):

            if not character.isspace():

                normalized_text += character.lower()
                index_map.append(index)

        start_index = normalized_text.find(
            target_normalized
        )

        if start_index == -1:
            return None

        end_index = (
            start_index
            + len(target_normalized)
            - 1
        )

        original_start = index_map[start_index]

        original_end = (
            index_map[end_index] + 1
        )

        x1, y1, x2, y2 = self.get_bbox(item)

        region_width = x2 - x1

        character_widths = [
            self.character_width(character)
            for character in original_text
        ]

        total_width = sum(character_widths)

        if total_width <= 0:
            return None

        prefix_width = sum(
            character_widths[:original_start]
        )

        target_width = sum(
            character_widths[
                original_start:original_end
            ]
        )

        phrase_x1 = x1 + (
            prefix_width / total_width
        ) * region_width

        phrase_x2 = x1 + (
            (prefix_width + target_width)
            / total_width
        ) * region_width

        return [
            max(x1, int(phrase_x1)),
            y1,
            min(x2, int(math.ceil(phrase_x2))),
            y2
        ]

    def get_semantic_bbox(
        self,
        annotation,
        ocr_results
    ):

        target_ids = annotation.get(
            "target_ocr_ids", []
        ) or []

        target = annotation.get(
            "target_text", ""
        )

        target_type = annotation.get(
            "target_type", ""
        )

        boxes = []

        for ocr_id in target_ids:

            if not isinstance(ocr_id, int):
                continue

            if not 0 <= ocr_id < len(ocr_results):
                continue

            item = ocr_results[ocr_id]

            box = self.get_bbox(item)

            # Preserve full mathematical OCR regions.
            # Mathematical OCR may contain errors.

            if (
                len(target_ids) == 1
                and target_type != "equation"
                and target
            ):

                partial_box = self.phrase_bbox(
                    target,
                    item
                )

                if partial_box is not None:

                    box = partial_box

                    print(
                        f"Partial OCR match: {target}"
                    )

                elif annotation.get(
                    "target_scope"
                ) == "partial":

                    # Do not underline an entire line
                    # if the partial target is unknown.

                    return None

            boxes.append(box)

        if not boxes:
            return None

        # Prevent merging separate text lines.

        if len(boxes) > 1:

            centers = [
                (box[1] + box[3]) / 2
                for box in boxes
            ]

            max_height = max(
                box[3] - box[1]
                for box in boxes
            )

            if (
                max(centers) - min(centers)
                > max_height
            ):

                print(
                    "Warning: OCR targets span "
                    "multiple text lines."
                )

                return None

        return self.merge_bboxes(boxes)

    def find_text_bbox(
        self,
        target,
        ocr_results
    ):

        if not target:
            return None

        # Priority 1: Exact phrase localization

        for item in ocr_results:

            box = self.phrase_bbox(
                target,
                item
            )

            if box is not None:
                return box

        # Priority 2: Fuzzy matching

        best_score = 0
        best_bbox = None

        target = self.normalize_text(target)

        for item in ocr_results:

            text = self.normalize_text(
                item["text"]
            )

            score = SequenceMatcher(
                None,
                target,
                text
            ).ratio()

            if score > best_score:

                best_score = score

                best_bbox = self.get_bbox(
                    item
                )

        if best_score >= 0.85:

            return best_bbox

        return None

    def find_word_time(
        self,
        transcript,
        phrase,
        start,
        end
    ):

        words = []

        for segment in transcript:

            for word in segment.get(
                "words", []
            ):

                if start <= word["start"] <= end:

                    words.append(word)

        target = phrase.lower().split()

        cleaned = [

            re.sub(
                r"[^a-z0-9]",
                "",
                word["word"].lower()
            )

            for word in words
        ]

        for i in range(
            len(cleaned) - len(target) + 1
        ):

            if (
                cleaned[i:i + len(target)]
                == target
            ):

                return words[i]["start"]

        return None

    def optimize_duration(
        self,
        annotation
    ):

        action = annotation["action"]

        if action == "write":

            image = (
                self.validator.renderer.render_equation(
                    annotation["text"],
                    annotation.get(
                        "color", "blue"
                    ),
                    font_size=annotation.get(
                        "font_size", 32
                    )
                )
            )

            return max(
                0.3,
                image.width / self.writing_speed
            )

        if action in [
            "underline",
            "line",
            "arrow"
        ]:

            x1, y1 = annotation["start_point"]

            x2, y2 = annotation["end_point"]

            distance = math.hypot(
                x2 - x1,
                y2 - y1
            )

            return max(
                0.3,
                distance / self.line_speed
            )

        if action == "circle":

            return self.circle_duration

        if action == "highlight":

            return 1.0

        return 1.2

    def correct_underline(
        self,
        annotation,
        ocr_results
    ):

        target = annotation.get("target_text", "").strip()
        target_type = annotation.get("target_type", "")
        target_ids = annotation.get("target_ocr_ids", []) or []

        if not target:
            return None

        bbox = None

        # Priority 1: Exact phrase in relevant OCR regions.

        for ocr_id in target_ids:

            if isinstance(ocr_id, int) and 0 <= ocr_id < len(ocr_results):

                bbox = self.phrase_bbox(
                    target,
                    ocr_results[ocr_id]
                )

                if bbox is not None:
                    break

        # Priority 2: Exact phrase in other OCR regions.

        if bbox is None:

            for item in ocr_results:

                bbox = self.phrase_bbox(target, item)

                if bbox is not None:
                    break

        # Priority 3: Mathematical equations split across OCR regions.

        if bbox is None and target_type == "equation":

            if len(target_ids) > 1:

                bbox = self.get_semantic_bbox(
                    annotation,
                    ocr_results
                )

        # Recover equations contained in a single OCR region
        # when mathematical OCR recognition is inaccurate.

        if bbox is None and target_type == "equation":

            target_match = re.match(
                r"^\s*\$?\s*([A-Za-z])\s*=",
                target
            )

            if target_match and len(target_ids) == 1:

                ocr_id = target_ids[0]

                if (
                    isinstance(ocr_id, int)
                    and 0 <= ocr_id < len(ocr_results)
                ):

                    region = ocr_results[ocr_id]
                    region_text = region["text"].strip()

                    region_match = re.match(
                        r"^\s*([A-Za-z])\s*=",
                        region_text
                    )

                    if (
                        region_match
                        and target_match.group(1)
                        == region_match.group(1)
                    ):

                        bbox = self.get_bbox(region)

                        print(
                            "Recovered single-region equation:",
                            target
                        )

                        print("Original OCR:", region_text)

        # Never underline a full sentence when
        # a numerical target cannot be localized.

        if bbox is None:

            print(
                "Skipped unresolved underline:",
                target
            )

            return None

        x1, y1, x2, y2 = bbox

        underline_y = int(
            y2 + self.underline_padding
        )

        annotation["start_point"] = [
            int(x1),
            underline_y
        ]

        annotation["end_point"] = [
            int(x2),
            underline_y
        ]

        annotation["color"] = "blue"

        print("Exact underline target:", target)
        print("Bounding box:", bbox)

        return annotation

    def split_final_answer(
        self,
        annotation,
        transcript
    ):

        text = annotation.get(
            "text", ""
        )

        separator_pattern = (
            r"(?:\\quad|\\qquad|\s)*"
            r"\\text\s*\{\s*or\s*\}"
            r"(?:\\quad|\\qquad|\s)*"
            r"|\\qquad"
            r"|\\quad"
        )

        parts = re.split(
            separator_pattern,
            text
        )

        parts = [

            part.strip()

            for part in parts

            if part.strip()
        ]

        if len(parts) != 2:

            return [annotation]

        first_text = (
            parts[0].strip().rstrip(",")
        )

        second_text = parts[1].strip()

        if (
            "=" not in first_text
            or "=" not in second_text
        ):

            return [annotation]

        first = copy.deepcopy(annotation)

        second = copy.deepcopy(annotation)

        first["text"] = first_text

        second["text"] = second_text

        start = annotation["start_time"]

        end = annotation["end_time"]

        def find_result_time(
            equation,
            search_start,
            search_end
        ):

            match = re.search(
                r"([a-zA-Z])\s*=\s*(-?\d+)",
                equation
            )

            if not match:

                return None

            variable = match.group(1)

            value = match.group(2)

            number_words = {
                "0": "zero",
                "1": "one",
                "2": "two",
                "3": "three",
                "4": "four",
                "5": "five",
                "6": "six",
                "7": "seven",
                "8": "eight",
                "9": "nine",
                "10": "ten"
            }

            phrases = [

                f"{variable} equal to {value}",

                f"{variable} equals {value}",

                f"{variable} is equal to {value}"
            ]

            if value in number_words:

                spoken = number_words[value]

                phrases.extend([

                    f"{variable} equal to {spoken}",

                    f"{variable} equals {spoken}",

                    f"{variable} is equal to {spoken}"
                ])

            matches = []

            for phrase in phrases:

                timestamp = self.find_word_time(
                    transcript,
                    phrase,
                    search_start,
                    search_end
                )

                if timestamp is not None:

                    matches.append(timestamp)

            return (
                min(matches)
                if matches
                else None
            )

        first_start = find_result_time(
            first_text,
            start,
            end
        )

        if first_start is None:

            first_start = start

        first_duration = self.optimize_duration(
            first
        )

        second_start = find_result_time(
            second_text,
            first_start + first_duration,
            end
        )

        if second_start is None:

            second_start = max(

                first_start + first_duration,

                start + (end - start) * 0.75
            )

        first["start_time"] = first_start

        first["end_time"] = (
            first_start + first_duration
        )

        second["start_time"] = second_start

        second["end_time"] = (
            second_start
            + self.optimize_duration(second)
        )

        print("\nCombined results separated:")

        print(
            f"{first_text} at "
            f"{first_start:.2f}s"
        )

        print(
            f"{second_text} at "
            f"{second_start:.2f}s"
        )

        return [first, second]


    def is_valid_underline(self, annotation, ocr_results):

        target = str(
            annotation.get("target_text", "")
        ).strip()

        target_type = annotation.get("target_type", "")

        allowed_types = {
            "equation",
            "given_value",
            "initial_condition",
            "constant",
            "numerical_constraint",
            "coordinate"
        }

        if not target or target_type not in allowed_types:
            return False

        forbidden_patterns = [
            r"\bstarting from rest\b",
            r"\bobtain zero velocity\b",
            r"\bthe time at which\b",
            r"\bthe time in seconds\b",
            r"\bfind the\b",
            r"\bcalculate the\b",
            r"\bdetermine the\b",
            r"\bwhich of the following\b",
            r"\bvelocity again is\b",
            r"\bwhat is the\b",
            r"^\s*\([A-Da-d]\)"
        ]

        for pattern in forbidden_patterns:
            if re.search(pattern, target, re.IGNORECASE):
                return False

        for ocr_id in annotation.get("target_ocr_ids", []) or []:

            if isinstance(ocr_id, int) and 0 <= ocr_id < len(ocr_results):

                text = ocr_results[ocr_id]["text"]

                if re.match(r"^\s*\([A-Da-d]\)", text):
                    return False

        if target_type == "equation":

            return bool(
                re.search(r"[=+\-−*/^×÷<>≤≥]", target)
                or re.search(r"\\(?:frac|sqrt|int|sum)", target)
            )

        return any(c.isdigit() for c in target)

    def underline_key(self, annotation):

        target = annotation.get("target_text", "")

        target = self.normalize_text(target)

        target = target.replace("−", "-")
        target = target.replace("²", "^2")
        target = target.replace("³", "^3")

        target = re.sub(
            r"\^\{([^{}]+)\}",
            r"^\1",
            target
        )

        return target.strip("().,:;$")

    def make_underline_safe(
        self, annotation, ocr_results, width, height
    ):

        x1, y1 = annotation["start_point"]
        x2, y2 = annotation["end_point"]

        left = max(0, int(min(x1, x2)))
        right = min(width - 1, int(max(x1, x2)))

        if right <= left:
            return None

        original_y = int(max(y1, y2))

        boxes = [
            self.get_bbox(item)
            for item in ocr_results
        ]

        offsets = [0, -2, 2, -4, 4, -6, 6, 8, 10, 12]

        for offset in offsets:

            y = original_y + offset

            if not 2 <= y < height - 2:
                continue

            collision = False

            for bx1, by1, bx2, by2 in boxes:

                horizontal_overlap = (
                    left < bx2 + 2
                    and right > bx1 - 2
                )

                vertical_overlap = (
                    by1 - 3 <= y <= by2 + 3
                )

                if horizontal_overlap and vertical_overlap:
                    collision = True
                    break

            if not collision:

                annotation["start_point"] = [left, y]
                annotation["end_point"] = [right, y]

                return annotation

        print(
            "Skipped unsafe underline:",
            annotation.get("target_text", "")
        )

        return None


    def recover_coordinate_underlines(
        self, optimized, ocr_results, transcript, width, height
    ):

        pattern = r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)"

        number_words = {
            "0": "zero", "1": "one", "2": "two",
            "3": "three", "4": "four", "5": "five",
            "6": "six", "7": "seven", "8": "eight",
            "9": "nine", "10": "ten"
        }

        existing = {
            self.underline_key(item)
            for item in optimized
            if item["action"] == "underline"
        }

        audio_duration = max(
            segment["end"] for segment in transcript
        )

        def spoken_forms(value):
            forms = [value]

            if value in number_words:
                forms.append(number_words[value])

            if value.startswith("-"):
                positive = value[1:]
                forms.append(
                    "minus " + number_words.get(
                        positive, positive
                    )
                )

            return forms

        for index, region in enumerate(ocr_results):

            text = region["text"]

            if re.match(r"^\s*\([A-Da-d]\)", text):
                continue

            for match in re.finditer(pattern, text):

                target = match.group(0)

                item = {
                    "action": "underline",
                    "target_text": target,
                    "target_type": "coordinate",
                    "target_scope": "partial",
                    "target_ocr_ids": [index],
                    "color": "blue"
                }

                key = self.underline_key(item)

                if key in existing:
                    continue

                timestamps = []

                for first in spoken_forms(match.group(1)):
                    for second in spoken_forms(match.group(2)):
                        for separator in [" ", " comma ", " and "]:

                            phrase = first + separator + second

                            timestamp = self.find_word_time(
                                transcript,
                                phrase,
                                0,
                                audio_duration
                            )

                            if timestamp is not None:
                                timestamps.append(timestamp)

                if not timestamps:
                    print(
                        "Coordinate reference not found:",
                        target
                    )
                    continue

                item = self.correct_underline(
                    item, ocr_results
                )

                if item is None:
                    continue

                item = self.make_underline_safe(
                    item, ocr_results, width, height
                )

                if item is None:
                    continue

                start = min(timestamps)

                end = min(
                    audio_duration,
                    start + self.optimize_duration(item)
                )

                if end <= start:
                    continue

                item["start_time"] = round(start, 3)
                item["end_time"] = round(end, 3)

                optimized.append(item)
                existing.add(key)

                print(
                    f"Recovered coordinate underline: "
                    f"{target} at {start:.2f}s"
                )

        return optimized

    def optimize_plan(
        self,
        plan,
        ocr_results,
        transcript
    ):

        plan = copy.deepcopy(plan)

        optimized = []

        seen_underlines = set()

        width = plan["image_width"]
        height = plan["image_height"]

        audio_duration = max(
            segment["end"]
            for segment in transcript
        )

        for annotation in plan["annotations"]:

            if annotation["action"] == "write":

                parts = self.split_final_answer(
                    annotation,
                    transcript
                )

            else:

                parts = [annotation]

            for item in parts:

                if item["action"] == "underline":

                    if not self.is_valid_underline(
                        item, ocr_results
                    ):

                        print(
                            "Rejected unnecessary underline:",
                            item.get("target_text", "")
                        )

                        continue

                    key = self.underline_key(item)

                    if key in seen_underlines:

                        print(
                            "Duplicate underline skipped:",
                            item.get("target_text", "")
                        )

                        continue

                    if item.get("target_type") != "equation":
                        item["target_scope"] = "partial"

                    item = self.correct_underline(
                        item,
                        ocr_results
                    )

                    if item is None:
                        continue

                    item = self.make_underline_safe(
                        item,
                        ocr_results,
                        width,
                        height
                    )

                    if item is None:
                        continue

                    seen_underlines.add(key)

                duration = self.optimize_duration(
                    item
                )

                original_start = item["start_time"]

                original_end = item["end_time"]

                start_time = max(

                    original_start,

                    original_end - duration
                )

                end_time = start_time + duration

                if end_time > audio_duration:

                    end_time = audio_duration

                    start_time = max(

                        original_start,

                        end_time - duration
                    )

                if end_time <= start_time:

                    continue

                item["start_time"] = round(
                    start_time, 3
                )

                item["end_time"] = round(
                    end_time, 3
                )

                optimized.append(item)

        optimized = self.recover_coordinate_underlines(
            optimized,
            ocr_results,
            transcript,
            width,
            height
        )

        optimized.sort(
            key=lambda item: item["start_time"]
        )

        step_index = 1

        for item in optimized:

            if item["action"] == "write":

                item["step_index"] = step_index

                step_index += 1

        plan["annotations"] = optimized

        plan = self.validator.validate_plan(
            plan,
            ocr_results,
            transcript
        )

        # Recalculate writing duration using final font sizes.

        for item in plan["annotations"]:

            if item["action"] != "write":
                continue

            duration = self.optimize_duration(item)

            old_start = item["start_time"]
            old_end = item["end_time"]

            item["start_time"] = round(
                max(old_start, old_end - duration),
                3
            )

            item["end_time"] = round(
                min(
                    audio_duration,
                    old_end,
                    item["start_time"] + duration
                ),
                3
            )

        print(
            "\nAnnotation optimization successful!"
        )

        print(
            f"Writing speed: "
            f"{self.writing_speed} pixels/second"
        )

        print(
            f"Line speed: "
            f"{self.line_speed} pixels/second"
        )

        print(
            f"Total optimized annotations: "
            f"{len(plan['annotations'])}"
        )

        return plan

    def save_plan(
        self,
        plan,
        output_path
    ):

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

        print(
            "Optimized plan saved successfully!"
        )
