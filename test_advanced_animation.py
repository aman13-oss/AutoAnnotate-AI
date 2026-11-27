
import json
import wave

from src.advanced_animation_engine import (
    AdvancedAnimationEngine
)

with open("outputs/optimized_plan.json") as file:
    plan = json.load(file)

with wave.open("inputs/narration.wav", "rb") as audio:
    duration = (
        audio.getnframes()
        / audio.getframerate()
    )

engine = AdvancedAnimationEngine(
    image_path="inputs/question.png",
    fps=30
)

engine.generate_video(
    plan=plan,
    output_path="outputs/optimized_animation.mp4",
    duration=duration
)
