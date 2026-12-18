"""Time the demonstrations and draw a readable instruction strip in the MP4."""
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class Step:
    start: float
    draw: float
    practice: float
    end: float


def schedule(lesson, segments, end):
    groups = [[] for _ in lesson.steps]
    for stroke, segment in zip(lesson.drawing.strokes, segments, strict=True):
        groups[stroke.priority].append(segment)
    # Leave room to read, demonstrate at a steady speed, then let kids copy.
    weights = [np.sqrt(sum(s.cum[-1] for s in group)) for group in groups]
    lengths = (end - 5) * (0.5 / len(groups) + 0.5 * np.array(weights) / sum(weights))
    steps = []
    start = 5.
    for group, length in zip(groups, lengths):
        step = Step(start, start + 2, start + length * 0.65, start + length)
        steps.append(step)
        travel = min(0.65, (step.practice - step.draw) * 0.22 / len(group))
        ink = step.practice - step.draw - travel * len(group)
        total = sum(s.cum[-1] for s in group)
        t = step.draw
        for s in group:
            s.t_move = t
            s.t_start = t + travel
            t = s.t_end = s.t_start + ink * s.cum[-1] / total
        start = step.end
    return steps


@lru_cache(maxsize=64)
def _font(size):
    for name in ("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


class LessonGuide:
    def __init__(self, lesson, segments, end, width, height):
        self.lesson = lesson
        self.steps = schedule(lesson, segments, end)
        self.starts = [step.start for step in self.steps]
        self.end = end
        self.width = width
        self.height = round(min(width, height) * 0.16)
        self.state = None

    def update(self, t):
        i = bisect_right(self.starts, t) - 1
        if i < 0:
            state = (-1, "Get ready", "Grab a pencil and paper!")
        elif t >= self.end:
            state = (len(self.steps), "Well done!", "Try adding your own colors.")
        else:
            step = self.steps[i]
            label = "Your turn" if t >= step.practice else "Watch" if t >= step.draw else "Get ready"
            state = (i, label, self.lesson.steps[i])
        if state != self.state:
            self.state = state
            self.banner = self._banner(*state)
        return state[1] in ("Watch", "Well done!")

    def draw(self, frame, t):
        frame[:self.height] = self.banner
        i = self.state[0]
        if 0 <= i < len(self.steps):
            step = self.steps[i]
            fraction = (t - step.start) / (step.end - step.start)
            frame[self.height-3:self.height, :round(self.width*fraction)] = (82, 147, 248)

    def _banner(self, i, label, instruction):
        w, h = self.width, self.height
        image = Image.new("RGB", (w, h), "#fff5df" if label == "Your turn" else "#e0f5ef")
        d = ImageDraw.Draw(image)
        navy, teal = "#182d4c", "#116356"
        x = round(h * 0.29)
        def write(text, y, size, color):
            font = _font(round(size*h))
            if font.getlength(text) > w - x - 1.2*h:
                font = _font(max(10, int(size*h * (w-x-1.2*h)/font.getlength(text))))
            d.text((x, round(h*y)), text, font=font, fill=color, anchor="lm")
        title = self.lesson.title
        if 0 <= i < len(self.steps):
            title += f"    /    Step {i+1} of {len(self.steps)}"
        else:
            title = "How to draw a" + ("n " if title == "Owl" else " ") + title.lower()
        write(f"{title}    /    {label}", 0.25, 0.245, teal)
        write(instruction, 0.67, 0.35, navy)
        # A small cumulative model highlights exactly what to add this step.
        for stroke in self.lesson.drawing.strokes:
            if i >= 0 and stroke.priority > i:
                continue
            pts = (stroke.points - [300, 400]) * (h / 630) + [w - h*0.62, h*0.5]
            color = "#c64024" if stroke.priority == i else navy
            d.line([tuple(pt) for pt in pts], fill=color, width=max(1, round(h/53)), joint="curve")
        return np.asarray(image)[:, :, ::-1].copy()
