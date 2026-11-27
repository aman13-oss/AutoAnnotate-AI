
from src.audio_processor import AudioProcessor


processor = AudioProcessor()

transcript = processor.transcribe(
    "inputs/narration.wav"
)

processor.save_transcript(
    transcript,
    "outputs/transcript.json"
)
