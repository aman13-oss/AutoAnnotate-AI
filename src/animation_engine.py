
import cv2
import numpy as np
import math


class AnimationEngine:

    def __init__(self, image_path, fps=30):

        self.canvas = cv2.imread(image_path)

        if self.canvas is None:
            raise ValueError("Background image not found")

        self.fps = fps
        self.frames = []
        self.color = (255, 0, 0)

    def animate_text(self, text, position, duration=2):

        total_frames = max(1, int(duration * self.fps))
        background = self.canvas.copy()

        for i in range(1, total_frames + 1):

            frame = background.copy()

            count = math.ceil(
                len(text) * i / total_frames
            )

            cv2.putText(
                frame,
                text[:count],
                position,
                cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
                1.2,
                self.color,
                2,
                cv2.LINE_AA
            )

            self.frames.append(frame)

        self.canvas = self.frames[-1].copy()

    def animate_line(self, start, end, duration=1):

        total_frames = max(1, int(duration * self.fps))
        background = self.canvas.copy()

        for i in range(1, total_frames + 1):

            progress = i / total_frames

            x = int(start[0] + (end[0] - start[0]) * progress)
            y = int(start[1] + (end[1] - start[1]) * progress)

            frame = background.copy()

            cv2.line(
                frame,
                start,
                (x, y),
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )

            self.frames.append(frame)

        self.canvas = self.frames[-1].copy()

    def animate_circle(self, center, radius, duration=1):

        total_frames = max(1, int(duration * self.fps))
        background = self.canvas.copy()

        for i in range(1, total_frames + 1):

            frame = background.copy()

            angle = int(360 * i / total_frames)

            cv2.ellipse(
                frame,
                center,
                (radius, radius),
                0,
                0,
                angle,
                self.color,
                2,
                cv2.LINE_AA
            )

            self.frames.append(frame)

        self.canvas = self.frames[-1].copy()

    def pause(self, duration=1):

        for _ in range(int(duration * self.fps)):
            self.frames.append(self.canvas.copy())

    def save_video(self, output_path):

        height, width = self.canvas.shape[:2]

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        video = cv2.VideoWriter(
            output_path,
            fourcc,
            self.fps,
            (width, height)
        )

        if not video.isOpened():
            raise RuntimeError("Could not create video")

        for frame in self.frames:
            video.write(frame)

        video.release()

        print("Animation video generated successfully!")
