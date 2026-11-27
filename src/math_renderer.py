
import io
import matplotlib

matplotlib.use("Agg")

from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from PIL import Image


class MathRenderer:

    def __init__(self, font_size=32):

        self.font_size = font_size

    def render_equation(
        self,
        equation,
        color="blue",
        font_size=None
    ):

        equation = equation.strip().strip("$")

        buffer = io.BytesIO()

        math_to_image(
            f"${equation}$",
            buffer,
            prop=FontProperties(
                size=self.font_size if font_size is None else font_size
            ),
            dpi=120,
            format="png",
            color=color
        )

        buffer.seek(0)

        image = Image.open(buffer).convert("RGBA")

        # Convert white background into transparency
        pixels = image.load()

        for y in range(image.height):
            for x in range(image.width):

                r, g, b, a = pixels[x, y]

                if r > 245 and g > 245 and b > 245:
                    pixels[x, y] = (255, 255, 255, 0)

        buffer.close()

        return image

    def save_equation(self, equation, output_path):

        image = self.render_equation(equation)

        image.save(output_path)

        print(f"Equation saved: {output_path}")
