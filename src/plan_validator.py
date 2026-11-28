
import json
import math
import re
import copy

from src.math_renderer import MathRenderer


class PlanValidator:

    def __init__(self):

        self.renderer = MathRenderer(font_size=32)

        self.font_sizes = [32, 30, 28, 26, 24]
        self.selected_font_size = 32

        self.supported_actions = {
            "write",
            "underline",
            "highlight",
            "circle",
            "arrow",
            "line"
        }

        # Layout configuration
        self.padding = 20
        self.vertical_gap = 25
        self.column_gap = 50
        self.search_step = 10

        self.column_x = None
        self.cursor_y = None
        self.column_right = None

    def get_bbox(self, item):

        points = item["bbox"]

        xs = [point[0] for point in points]
        ys = [point[1] for point in points]

        return min(xs), min(ys), max(xs), max(ys)

    def extract_options(self, ocr_results):

        options = {}

        for item in ocr_results:

            text = item["text"].strip()

            match = re.match(
                r"^\(([A-D])\)\s*(.*)",
                text,
                re.IGNORECASE
            )

            if match:

                label = match.group(1).upper()
                value = match.group(2)

                options[label] = {
                    "value": value,
                    "bbox": self.get_bbox(item)
                }

        return options

    def find_correct_option(self, transcript):

        text = " ".join(
            segment["text"]
            for segment in transcript
        )

        matches = re.findall(
            r"option\s+(?:number\s+)?([A-D])\b",
            text,
            re.IGNORECASE
        )

        if matches:

            return matches[-1].upper()

        return None

    def overlaps(self, box1, box2):

        return not (
            box1[2] <= box2[0]
            or box1[0] >= box2[2]
            or box1[3] <= box2[1]
            or box1[1] >= box2[3]
        )

    def clamp_point(self, point, width, height):

        return [
            max(
                0,
                min(int(point[0]), width - 1)
            ),
            max(
                0,
                min(int(point[1]), height - 1)
            )
        ]

    def reset_layout(self, width, height):

        self.padding = 20
        self.vertical_gap = 25
        self.column_gap = 50
        self.current_page = 0

        self.layout_start_x = int(width * 0.12)
        self.layout_start_y = int(height * 0.36)

        self.column_x = self.layout_start_x
        self.cursor_y = self.layout_start_y
        self.column_right = self.column_x

    def is_position_available(
        self,
        x,
        y,
        text_width,
        text_height,
        occupied,
        width,
        height
    ):

        box = (
            x - self.padding,
            y - self.padding,
            x + text_width + self.padding,
            y + text_height + self.padding
        )

        if (
            box[0] < 0
            or box[1] < 0
            or box[2] >= width
            or box[3] >= height
        ):

            return None

        for other in occupied:

            if self.overlaps(box, other):

                return None

        return box

    def reserve_position(
        self,
        x,
        y,
        text_width,
        text_height,
        box,
        occupied
    ):

        occupied.append(box)

        self.column_x = x

        self.cursor_y = (
            y
            + text_height
            + self.padding * 2
            + self.vertical_gap
        )

        self.column_right = max(
            self.column_right,
            x + text_width + self.padding
        )

        return [x, y]

    def allocate_position(
        self,
        equation,
        occupied,
        width,
        height
    ):

        for font_size in self.font_sizes:

            try:

                position = self.try_allocate_position(
                    equation,
                    occupied,
                    width,
                    height,
                    font_size
                )

                self.selected_font_size = font_size

                if font_size < 32:

                    print(
                        f"Adaptive font selected: {font_size}"
                    )

                return position

            except ValueError as error:

                if not str(error).startswith(
                    "Insufficient canvas space"
                ):
                    raise

                print(
                    f"Font size {font_size} does not fit."
                )

        raise ValueError(
            f"No readable writing space for: {equation}"
        )

    def try_allocate_position(
        self,
        equation,
        occupied,
        width,
        height,
        font_size
    ):

        image = self.renderer.render_equation(
            equation,
            font_size=font_size
        )

        text_width = image.width
        text_height = image.height

        margin = self.padding + 5

        max_x = width - text_width - margin
        max_y = height - text_height - margin

        # Priority 1: Continue in current column.

        x = self.column_x

        for y in range(
            self.cursor_y,
            max_y + 1,
            self.search_step
        ):

            box = self.is_position_available(
                x, y,
                text_width, text_height,
                occupied, width, height
            )

            if box is not None:

                return self.reserve_position(
                    x, y,
                    text_width, text_height,
                    box, occupied
                )

        # Priority 2: Search for a clean new column.

        next_column_x = max(
            self.column_x + self.column_gap,
            self.column_right + self.column_gap
        )

        candidates = []

        for x in range(
            next_column_x,
            max_x + 1,
            self.search_step
        ):

            for y in range(
                self.layout_start_y,
                max_y + 1,
                self.search_step
            ):

                box = self.is_position_available(
                    x, y,
                    text_width, text_height,
                    occupied, width, height
                )

                if box is None:
                    continue

                # Prefer aligned columns and upper space.

                score = (
                    (x - next_column_x) * 0.6
                    + (y - self.layout_start_y) * 2.0
                )

                # Reward space for future equations.

                available_below = height - (
                    y + text_height
                )

                for other in occupied:

                    horizontal_overlap = (
                        x < other[2]
                        and x + text_width > other[0]
                    )

                    if (
                        horizontal_overlap
                        and other[1] >= y + text_height
                    ):

                        available_below = min(
                            available_below,
                            other[1] - y - text_height
                        )

                score -= available_below * 0.3

                candidates.append(
                    (score, x, y, box)
                )

                break

        if candidates:

            _, x, y, box = min(
                candidates,
                key=lambda item: item[0]
            )

            self.column_right = x

            print(
                f"Smart column selected: [{x}, {y}]"
            )

            return self.reserve_position(
                x, y,
                text_width, text_height,
                box, occupied
            )

        # Priority 3: Search remaining canvas space.

        print("Searching remaining canvas space...")

        candidates = []

        for y in range(
            margin,
            max_y + 1,
            self.search_step
        ):

            for x in range(
                margin,
                max_x + 1,
                self.search_step
            ):

                box = self.is_position_available(
                    x, y,
                    text_width, text_height,
                    occupied, width, height
                )

                if box is None:
                    continue

                score = (
                    abs(x - self.column_x)
                    + abs(y - self.cursor_y)
                )

                candidates.append(
                    (score, x, y, box)
                )

        if candidates:

            _, x, y, box = min(
                candidates,
                key=lambda item: item[0]
            )

            self.column_right = x

            print(
                f"Alternative writing space: [{x}, {y}]"
            )

            return self.reserve_position(
                x, y,
                text_width, text_height,
                box, occupied
            )

        # Priority 4: Report insufficient space.

        raise ValueError(
            f"Insufficient canvas space for: {equation}"
        )

    def allocate_with_overflow(
        self,
        equation,
        occupied,
        width,
        height
    ):

        # Try normal layout first.

        try:

            position = self.allocate_position(
                equation, occupied, width, height
            )

            return position

        except ValueError as error:

            if not str(error).startswith(
                "No readable writing space"
            ):
                raise

        # Try compact spacing.

        print("Trying compact spacing...")

        self.padding = 10
        self.vertical_gap = 10
        self.column_gap = 25

        self.cursor_y = max(
            self.layout_start_y,
            self.cursor_y - 25
        )

        try:

            position = self.allocate_position(
                equation, occupied, width, height
            )

            print("Compact spacing selected.")

            return position

        except ValueError as error:

            if not str(error).startswith(
                "No readable writing space"
            ):
                raise

        # Create an additional solution page.

        self.current_page += 1

        print(
            f"Creating solution page {self.current_page + 1}"
        )

        occupied.clear()

        # Reserve the header area.

        occupied.append(
            (0, 0, width, 85)
        )

        self.padding = 20
        self.vertical_gap = 25
        self.column_gap = 50

        self.layout_start_x = max(
            25, int(width * 0.06)
        )

        self.layout_start_y = 110

        self.column_x = self.layout_start_x
        self.cursor_y = self.layout_start_y
        self.column_right = self.column_x

        return self.allocate_position(
            equation, occupied, width, height
        )

    def validate_plan(
        self,
        plan,
        ocr_results,
        transcript
    ):

        plan = copy.deepcopy(plan)

        width = plan["image_width"]
        height = plan["image_height"]

        audio_duration = max(
            segment["end"]
            for segment in transcript
        )

        # Reset layout for every new question
        self.reset_layout(width, height)

        options = self.extract_options(
            ocr_results
        )

        correct_option = self.find_correct_option(
            transcript
        )

        print(
            "Detected options:",
            list(options.keys())
        )

        print(
            "Narrated correct option:",
            correct_option
        )

        occupied = []

        for item in ocr_results:

            # Protect original question content.
            # Preserve low-confidence math regions.
            occupied.append(
                self.get_bbox(item)
            )

        validated = []

        step_index = 1

        for annotation in sorted(
            plan["annotations"],
            key=lambda item: item["start_time"]
        ):

            action = annotation["action"]

            if action not in self.supported_actions:

                continue

            start = max(
                0,
                float(annotation["start_time"])
            )

            end = min(
                audio_duration,
                float(annotation["end_time"])
            )

            if end <= start:

                continue

            annotation["start_time"] = start
            annotation["end_time"] = end

            annotation["page"] = 0

            if action == "write":

                equation = annotation["text"]

                annotation["position"] = (
                    self.allocate_with_overflow(
                        equation,
                        occupied,
                        width,
                        height
                    )
                )

                annotation["page"] = self.current_page

                annotation["font_size"] = (
                    self.selected_font_size
                )

                print(
                    f"Solution page: {self.current_page + 1}"
                )

                print(
                    f"Font size: {annotation['font_size']}"
                )

                annotation["step_index"] = (
                    step_index
                )

                print(
                    f"Step {step_index}: "
                    f"{equation}"
                )

                print(
                    f"Position: "
                    f"{annotation['position']}"
                )

                step_index += 1

            elif action == "circle":

                center = annotation["center"]

                near_option = any(
                    box["bbox"][0] - 80 <= center[0]
                    <= box["bbox"][2] + 80
                    and box["bbox"][1] - 80 <= center[1]
                    <= box["bbox"][3] + 80
                    for box in options.values()
                )

                if (
                    correct_option in options
                    and (
                        near_option
                        or start >= audio_duration * 0.9
                    )
                ):

                    x1, y1, x2, y2 = (
                        options[correct_option]["bbox"]
                    )

                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    radius = math.ceil(
                        math.hypot(
                            x2 - x1,
                            y2 - y1
                        ) / 2
                    ) + 5

                    annotation["center"] = [
                        center_x,
                        center_y
                    ]

                    annotation["radius"] = radius

                    option_width = x2 - x1
                    option_height = y2 - y1

                    radius_x = math.ceil(option_width * 0.60) + 4
                    radius_y = math.ceil(option_height * 0.65) + 3

                    # Limit vertical size using nearby answer options.
                    for label, option in options.items():

                        if label == correct_option:
                            continue

                        ox1, oy1, ox2, oy2 = option["bbox"]

                        if ox2 < x1 or ox1 > x2:
                            continue

                        if oy2 <= y1:
                            radius_y = min(
                                radius_y,
                                center_y - oy2 - 4
                            )

                        elif oy1 >= y2:
                            radius_y = min(
                                radius_y,
                                oy1 - center_y - 4
                            )

                    annotation["axes"] = [
                        max(1, min(
                            radius_x,
                            center_x,
                            width - 1 - center_x
                        )),
                        max(1, min(
                            radius_y,
                            center_y,
                            height - 1 - center_y
                        ))
                    ]

                annotation["center"] = (
                    self.clamp_point(
                        annotation["center"],
                        width,
                        height
                    )
                )

                cx, cy = annotation["center"]

                annotation["radius"] = min(
                    int(annotation["radius"]),
                    cx,
                    cy,
                    width - 1 - cx,
                    height - 1 - cy
                )

                if annotation["radius"] <= 0:

                    continue

            elif action in {
                "underline",
                "highlight",
                "arrow",
                "line"
            }:

                for key in [
                    "start_point",
                    "end_point"
                ]:

                    annotation[key] = (
                        self.clamp_point(
                            annotation[key],
                            width,
                            height
                        )
                    )

            validated.append(annotation)

        plan["annotations"] = validated

        plan["total_pages"] = self.current_page + 1

        print(
            f"Total solution pages: {plan['total_pages']}"
        )

        print(
            "\nAnnotation plan validated successfully!"
        )

        print(
            f"Total writing steps: {step_index - 1}"
        )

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

        print("Validated plan saved successfully!")
