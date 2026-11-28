import os
import csv
import io
import re
import shutil
import subprocess
from collections import defaultdict


class TesseractProcessor:

    def __init__(self):

        self.executable = (
            os.getenv("TESSERACT_CMD")
            or shutil.which("tesseract")
        )

        if not self.executable or not shutil.which(self.executable):
            raise RuntimeError("Tesseract executable not found.")

    def make_region(self, words):

        x1 = min(w["left"] for w in words)
        y1 = min(w["top"] for w in words)

        x2 = max(
            w["left"] + w["width"] for w in words
        )

        y2 = max(
            w["top"] + w["height"] for w in words
        )

        text = " ".join(w["text"] for w in words)

        confidence = sum(
            w["confidence"] for w in words
        ) / len(words)

        return {
            "text": text,
            "confidence": confidence,
            "bbox": [
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2]
            ]
        }

    def extract_text(self, image_path):

        env = os.environ.copy()
        env["OMP_THREAD_LIMIT"] = "2"

        process = subprocess.run(
            [
                self.executable,
                str(image_path),
                "stdout",
                "-l", "eng",
                "--psm", "11",
                "tsv"
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=60,
            check=True
        )

        reader = csv.DictReader(
            io.StringIO(process.stdout),
            delimiter="\t"
        )

        lines = defaultdict(list)

        for row in reader:

            text = (row.get("text") or "").strip()

            if row["level"] != "5" or not text:
                continue

            key = (
                row["page_num"],
                row["block_num"],
                row["par_num"],
                row["line_num"]
            )

            lines[key].append({
                "text": text,
                "left": int(row["left"]),
                "top": int(row["top"]),
                "width": int(row["width"]),
                "height": int(row["height"]),
                "confidence": max(
                    0.0, float(row["conf"]) / 100
                )
            })

        results = []

        for words in lines.values():

            words.sort(key=lambda w: w["left"])

            line_text = " ".join(
                w["text"] for w in words
            )

            # Keep answer options together.
            if re.match(
                r"^\([A-Da-d]\)", line_text
            ):
                results.append(
                    self.make_region(words)
                )
                continue

            i = 0

            while i < len(words):

                token = words[i]["text"]

                # Group parenthesized expressions.
                if "(" in token and ")" not in token:

                    group = [words[i]]
                    j = i + 1

                    while j < len(words):

                        group.append(words[j])

                        if ")" in words[j]["text"]:
                            break

                        j += 1

                    if ")" in group[-1]["text"]:

                        results.append(
                            self.make_region(group)
                        )

                        i = j + 1
                        continue

                # Group equation beginning with
                # a variable followed by '='.
                if re.match(
                    r"^[A-Za-z]\s*=", token
                ):

                    results.append(
                        self.make_region(words[i:])
                    )

                    break

                results.append(
                    self.make_region([words[i]])
                )

                i += 1

        if not results:
            raise ValueError("No text detected by Tesseract.")

        for item in results:

            print(
                f"Text: {item['text']} | "
                f"Confidence: {item['confidence']:.2f}"
            )

        return results

    def save_results(self, results, output_path):

        import json

        with open(output_path, "w", encoding="utf-8") as file:

            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("OCR results saved successfully!")

    def visualize(self, image_path, results, output_path):

        import cv2

        cv2.setNumThreads(2)

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError("Unable to read question image.")

        for item in results:

            bbox = item["bbox"]

            cv2.rectangle(
                image,
                tuple(bbox[0]),
                tuple(bbox[2]),
                (0, 255, 0),
                2
            )

        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError("OCR visualization could not be saved.")

        print("OCR visualization saved successfully!")
