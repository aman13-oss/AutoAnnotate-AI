
import torch
import easyocr
import cv2
import json


class ImageProcessor:

    def __init__(self):

        torch.set_num_threads(2)
        cv2.setNumThreads(2)
        self.reader = easyocr.Reader(
            ["en"],
            gpu=False
        )

    def extract_text(self, image_path):

        results = self.reader.readtext(
            image_path,
            batch_size=1,
            workers=0,
            canvas_size=2560
        )

        extracted_data = []

        for bbox, text, confidence in results:

            data = {
                "text": text,
                "confidence": float(confidence),
                "bbox": [
                    [int(x), int(y)]
                    for x, y in bbox
                ]
            }

            extracted_data.append(data)

            print(
                f"Text: {text} | "
                f"Confidence: {confidence:.2f}"
            )

        return extracted_data

    def save_results(self, results, output_path):

        with open(output_path, "w", encoding="utf-8") as file:

            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("OCR results saved successfully!")

    def visualize(self, image_path, results, output_path):

        image = cv2.imread(image_path)

        for item in results:

            bbox = item["bbox"]

            cv2.rectangle(
                image,
                tuple(bbox[0]),
                tuple(bbox[2]),
                (0, 255, 0),
                2
            )

        cv2.imwrite(output_path, image)

        print("OCR visualization saved successfully!")
