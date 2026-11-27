
from src.video_generator import VideoGenerator

generator = VideoGenerator()

generator.merge_audio(
    "outputs/optimized_animation.mp4",
    "inputs/narration.wav",
    "outputs/optimized_final_video.mp4"
)
