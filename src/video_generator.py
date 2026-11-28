
import subprocess
import wave


class VideoGenerator:

    def merge_audio(
        self,
        video_path,
        audio_path,
        output_path
    ):

        with wave.open(audio_path, "rb") as audio:

            duration = (
                audio.getnframes()
                / audio.getframerate()
            )

        command = [
            "ffmpeg",
            "-y",

            "-i", video_path,
            "-i", audio_path,

            "-map", "0:v:0",
            "-map", "1:a:0",

            "-c:v", "libx264",
            "-threads", "2",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",

            "-c:a", "aac",
            "-b:a", "128k",
            "-ar", "48000",

            "-t", str(duration),

            "-movflags", "+faststart",

            output_path
        ]

        subprocess.run(
            command,
            check=True
        )

        print("Final video generated successfully!")
        print(f"Duration: {duration:.2f} seconds")
        print(f"Saved to: {output_path}")
