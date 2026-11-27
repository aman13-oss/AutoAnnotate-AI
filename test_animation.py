
from src.animation_engine import AnimationEngine


engine = AnimationEngine(
    "inputs/background.png",
    fps=24
)

engine.animate_text(
    "Given: s = 6t^2 - t^3",
    (100, 100),
    duration=3
)

engine.animate_line(
    (100, 120),
    (400, 120),
    duration=1
)

engine.pause(1)

engine.animate_text(
    "v = ds/dt",
    (100, 220),
    duration=2
)

engine.pause(1)

engine.animate_text(
    "v = 12t - 3t^2",
    (100, 300),
    duration=3
)

engine.pause(1)

engine.animate_text(
    "3t(4 - t) = 0",
    (100, 380),
    duration=3
)

engine.animate_text(
    "t = 4",
    (100, 500),
    duration=2
)

engine.animate_circle(
    (155, 485),
    65,
    duration=1
)

engine.pause(2)

engine.save_video("outputs/animation.mp4")
