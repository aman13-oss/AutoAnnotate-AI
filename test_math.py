
from src.math_renderer import MathRenderer
from PIL import Image


renderer = MathRenderer(font_size=32)

equations = [
    r"v = \frac{ds}{dt}",
    r"v = \frac{d}{dt}(6t^2-t^3)",
    r"v = 6(2t)-3t^2",
    r"v = 12t-3t^2",
    r"12t-3t^2=0",
    r"3t(4-t)=0",
    r"t=0",
    r"t=4\ \mathrm{s}"
]

canvas = Image.new(
    "RGB",
    (1280, 1000),
    "white"
)

y = 30

for equation in equations:

    image = renderer.render_equation(equation)

    canvas.paste(
        image,
        (50, y),
        image
    )

    y += image.height + 30

canvas.save("outputs/math_test.png")

print("Mathematical rendering successful!")
