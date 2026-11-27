
import cv2
import numpy as np


class AnnotationRenderer:

    def __init__(self, image_path):

        self.image = cv2.imread(image_path)

        if self.image is None:
            raise ValueError("Background image not found")

    def write_text(self, text, position):

        cv2.putText(
            self.image,
            text,
            position,
            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
            1.2,
            (255, 0, 0),
            2,
            cv2.LINE_AA
        )

    def draw_line(self, start, end):

        cv2.line(
            self.image,
            start,
            end,
            (0, 0, 255),
            2
        )

    def draw_circle(self, center, radius):

        cv2.circle(
            self.image,
            center,
            radius,
            (255, 0, 0),
            2
        )

    def draw_arrow(self, start, end):

        cv2.arrowedLine(
            self.image,
            start,
            end,
            (255, 0, 0),
            2
        )

    def save(self, output_path):

        cv2.imwrite(output_path, self.image)
