
from faster_whisper import WhisperModel
import json
import wave
import numpy as np


class AudioProcessor:

    def __init__(self):

        self.model = WhisperModel(
            "small",
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            num_workers=1
        )

    def transcribe(self, audio_path):

        # Read WAV audio directly
        with wave.open(audio_path, "rb") as wav:

            if (
                wav.getframerate() != 16000
                or wav.getnchannels() != 1
                or wav.getsampwidth() != 2
            ):
                raise ValueError(
                    "Audio must be 16 kHz mono 16-bit WAV"
                )

            audio = wav.readframes(wav.getnframes())

        # Convert audio into NumPy array
        audio = np.frombuffer(
            audio, dtype="<i2"
        ).astype(np.float32) / 32768.0

        # Pass audio array directly to Whisper
        segments, info = self.model.transcribe(
            audio,
            beam_size=5,
            word_timestamps=True
        )

        transcript = []

        for segment in segments:

            data = {
                "start": round(segment.start, 2),
                "end": round(segment.end, 2),
                "text": segment.text.strip(),
                "words": [
                    {
                        "word": word.word.strip(),
                        "start": round(word.start, 2),
                        "end": round(word.end, 2)
                    }
                    for word in (segment.words or [])
                ]
            }

            transcript.append(data)

            print(
                f"[{segment.start:.2f} - "
                f"{segment.end:.2f}] "
                f"{segment.text}"
            )

        return transcript

    def save_transcript(self, transcript, output_path):

        with open(output_path, "w", encoding="utf-8") as file:

            json.dump(
                transcript,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("Transcript saved successfully!")
