
import cv2
import numpy as np
import math

from src.math_renderer import MathRenderer


class AdvancedAnimationEngine:

    def __init__(self, image_path, fps=30):

        self.background = cv2.imread(image_path)

        if self.background is None:
            raise ValueError("Background image not found!")

        self.height, self.width = self.background.shape[:2]

        self.fps = fps

        self.renderer = MathRenderer(font_size=32)

        self.colors = {
            "blue": (255, 0, 0),
            "red": (0, 0, 255),
            "green": (0, 150, 0),
            "black": (0, 0, 0),
            "yellow": (0, 255, 255)
        }

        self.equation_cache = {}

    def get_color(self, color):

        return self.colors.get(
            color.lower(),
            self.colors["blue"]
        )

    def prepare_annotations(self, annotations):

        for index, annotation in enumerate(annotations):

            if annotation["action"] == "write":

                equation = annotation["text"]

                image = self.renderer.render_equation(
                    equation,
                    annotation.get("color", "blue"),
                    font_size=annotation.get(
                        "font_size", 32
                    )
                )

                self.equation_cache[index] = np.array(image)

    def draw_equation(
        self,
        frame,
        annotation,
        progress,
        index
    ):

        image = self.equation_cache[index]

        x, y = annotation["position"]

        height, width = image.shape[:2]

        progress = max(0.0, min(1.0, progress))

        if progress <= 0:
            return

        # Slight variation in writing speed.
        natural_progress = (
            progress
            + 0.025 * math.sin(
                6 * math.pi * progress
            )
        )

        natural_progress = max(
            0.0,
            min(1.0, natural_progress)
        )

        if progress >= 1.0:
            natural_progress = 1.0

        visible_width = min(
            width,
            int(width * natural_progress),
            self.width - x
        )

        visible_height = min(
            height,
            self.height - y
        )

        if visible_width <= 0 or visible_height <= 0:
            return

        cropped = image[
            :visible_height,
            :visible_width
        ]

        rgb = cropped[:, :, :3]

        bgr = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2BGR
        )

        alpha = (
            cropped[:, :, 3:4].astype(np.float32)
            / 255.0
        )

        roi = frame[
            y:y + visible_height,
            x:x + visible_width
        ]

        blended = (
            alpha * bgr
            + (1 - alpha) * roi
        )

        frame[
            y:y + visible_height,
            x:x + visible_width
        ] = blended.astype(np.uint8)

        # Moving pen-tip indicator.
        if progress < 1.0:

            current_column = visible_width - 1

            ink_pixels = np.where(
                image[
                    :visible_height,
                    current_column,
                    3
                ] > 100
            )[0]

            if len(ink_pixels) > 0:

                pen_y = y + int(
                    np.median(ink_pixels)
                )

                pen_x = x + current_column

                color = self.get_color(
                    annotation.get("color", "blue")
                )

                cv2.circle(
                    frame,
                    (pen_x, pen_y),
                    5,
                    color,
                    -1,
                    cv2.LINE_AA
                )

    def draw_line(
        self,
        frame,
        annotation,
        progress
    ):

        x1, y1 = annotation["start_point"]
        x2, y2 = annotation["end_point"]

        current_x = int(
            x1 + (x2 - x1) * progress
        )

        current_y = int(
            y1 + (y2 - y1) * progress
        )

        color = self.get_color(
            annotation.get("color", "blue")
        )

        cv2.line(
            frame,
            (x1, y1),
            (current_x, current_y),
            color,
            4,
            cv2.LINE_AA
        )

    def draw_circle(
        self,
        frame,
        annotation,
        progress
    ):

        center = tuple(annotation["center"])

        radius = annotation["radius"]

        color = self.get_color(
            annotation.get("color", "red")
        )

        custom_axes = annotation.get("axes")

        if custom_axes:
            axes = (
                max(1, int(custom_axes[0])),
                max(1, int(custom_axes[1]))
            )
        else:
            axes = (
                radius,
                max(1, int(radius * 0.55))
            )

        cv2.ellipse(
            frame,
            center,
            axes,
            0,
            0,
            int(360 * progress),
            color,
            4,
            cv2.LINE_AA
        )

    def draw_highlight(
        self,
        frame,
        annotation,
        progress
    ):

        x1, y1 = annotation["start_point"]
        x2, y2 = annotation["end_point"]

        current_x = int(
            x1 + (x2 - x1) * progress
        )

        left, right = sorted([x1, current_x])
        top, bottom = sorted([y1, y2])

        if right <= left or bottom <= top:
            return

        color = self.get_color(
            annotation.get("color", "yellow")
        )

        roi = frame[top:bottom, left:right]

        overlay = np.full_like(roi, color)

        frame[top:bottom, left:right] = (
            cv2.addWeighted(
                overlay,
                0.25,
                roi,
                0.75,
                0
            )
        )

    def draw_arrow(
        self,
        frame,
        annotation,
        progress
    ):

        x1, y1 = annotation["start_point"]
        x2, y2 = annotation["end_point"]

        current_x = int(
            x1 + (x2 - x1) * progress
        )

        current_y = int(
            y1 + (y2 - y1) * progress
        )

        color = self.get_color(
            annotation.get("color", "blue")
        )

        cv2.arrowedLine(
            frame,
            (x1, y1),
            (current_x, current_y),
            color,
            4,
            cv2.LINE_AA,
            tipLength=0.15
        )

    def apply_annotation(
        self,
        frame,
        annotation,
        progress,
        index
    ):

        action = annotation["action"]

        if action == "write":

            self.draw_equation(
                frame,
                annotation,
                progress,
                index
            )

        elif action in ["line", "underline"]:

            self.draw_line(
                frame,
                annotation,
                progress
            )

        elif action == "circle":

            self.draw_circle(
                frame,
                annotation,
                progress
            )

        elif action == "highlight":

            self.draw_highlight(
                frame,
                annotation,
                progress
            )

        elif action == "arrow":

            self.draw_arrow(
                frame,
                annotation,
                progress
            )

    def create_page_background(self, page):

        if page == 0:

            return self.background.copy()

        frame = np.full_like(
            self.background,
            255
        )

        cv2.putText(
            frame,
            f"Solution continued - Page {page + 1}",
            (30, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (80, 80, 80),
            2,
            cv2.LINE_AA
        )

        cv2.line(
            frame,
            (30, 75),
            (self.width - 30, 75),
            (210, 210, 210),
            2
        )

        return frame

    def generate_video(
        self,
        plan,
        output_path,
        duration
    ):

        if (
            plan["image_width"] != self.width
            or plan["image_height"] != self.height
        ):
            raise ValueError("Plan and image dimensions differ!")

        annotations = sorted(
            plan["annotations"],
            key=lambda item: item["start_time"]
        )

        self.equation_cache.clear()

        self.prepare_annotations(annotations)

        total_pages = plan.get("total_pages", 1)

        print(f"Solution pages: {total_pages}")

        page_backgrounds = {
            page: self.create_page_background(page)
            for page in range(total_pages)
        }

        total_frames = math.ceil(
            duration * self.fps
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            self.fps,
            (self.width, self.height)
        )

        if not writer.isOpened():
            raise RuntimeError("Video writer could not open!")

        print("Generating advanced animation...")
        print(f"Resolution: {self.width}x{self.height}")
        print(f"Duration: {duration:.2f} seconds")
        print(f"Total frames: {total_frames}")

        try:

            for frame_number in range(total_frames):

                current_time = frame_number / self.fps

                active_page = 0

                for annotation in annotations:

                    if annotation["start_time"] > current_time:
                        break

                    active_page = annotation.get("page", 0)

                frame = page_backgrounds[
                    active_page
                ].copy()

                for index, annotation in enumerate(annotations):

                    if annotation.get("page", 0) != active_page:
                        continue

                    start = annotation["start_time"]
                    end = annotation["end_time"]

                    if current_time < start:
                        continue

                    if current_time >= end:

                        progress = 1.0

                    else:

                        progress = (
                            (current_time - start)
                            / (end - start)
                        )

                    progress = max(
                        0.0,
                        min(1.0, progress)
                    )

                    self.apply_annotation(
                        frame,
                        annotation,
                        progress,
                        index
                    )

                writer.write(frame)

                if frame_number % (self.fps * 5) == 0:

                    percentage = (
                        frame_number / total_frames
                    ) * 100

                    print(
                        f"Progress: {percentage:.1f}%"
                    )

        finally:

            writer.release()

        print("Progress: 100%")
        print("Advanced animation generated successfully!")
        print(f"Saved to: {output_path}")
