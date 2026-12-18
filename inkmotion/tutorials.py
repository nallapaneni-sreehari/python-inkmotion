"""Original draw-along lessons on a 600-unit square. Each step owns its paths."""
from dataclasses import dataclass

import numpy as np

from .strokes import Stroke, StrokeSet


def oval(x, y, rx, ry=None, start=-90, end=270):
    a = np.deg2rad(np.linspace(start, end, 97))
    return np.column_stack((x + rx * np.cos(a), y + (ry or rx) * np.sin(a)))


def line(*points):
    return np.array(points, dtype=float).reshape(-1, 2)


def curve(*points):
    """One or more cubic Bezier curves sharing endpoints."""
    p = line(*points)
    t = np.linspace(0, 1, 41)[:, None]
    u = 1 - t
    basis = np.hstack((u**3, 3*u*u*t, 3*u*t*t, t**3))
    return np.vstack([basis @ p[i:i+4] for i in range(0, len(p)-1, 3)])


def pair(*paths):
    return [*paths, *([600, 0] - p * [1, -1] for p in paths)]


def eyes(x, y, r):
    return pair(oval(x, y, r), oval(x+2, y+2, r*0.44))


def butterfly():
    return [
        ("Draw a small circle for the head.", oval(300, 158, 52)),
        ("Add a long oval under the head.", oval(300, 350, 37, 140)),
        ("Curl two feelers up from the head.", *pair(
            curve(282,110, 271,66, 205,42, 223,79, 230,90, 249,80, 239,71))),
        ("Sweep up and out for the left wing.",
         curve(276,244, 88,-34, 2,244, 143,311, 185,331, 224,328, 264,319)),
        ("Make a matching wing on the right.",
         curve(324,244, 512,-34, 598,244, 457,311, 415,331, 376,328, 336,319)),
        ("Add two round wings below.", *pair(
            curve(143,311, 11,449, 187,603, 271,439))),
        ("Draw spots inside all four wings.", *pair(oval(155,217,43,51), oval(175,414,36))),
        ("Give your butterfly a happy face.", *eyes(280,151,8), oval(300,168,19,14,10,170)),
        ("Add three stripes across the body.", *[oval(300,y,r,12,0,180)
                                                   for y,r in [(288,33),(350,37),(412,33)]]),
    ]


def cat(lion):
    a = np.linspace(0, 2*np.pi, 385)
    r = 232 + 26*np.cos(8*a)**2
    steps = [
        ("Draw a big circle for the face.", oval(300,300,165)),
        ("Add two round ears.", *pair(oval(177,177,54,54,126,324))),
        ("Add a smaller curve in each ear.", *pair(oval(177,177,30,30,136,314))),
        ("Draw two eyes with little pupils.", *eyes(232,270,19)),
        ("Make a triangle nose. Point it down.", line(270,310,330,310,300,341,270,310)),
        ("Draw two smiles under the nose.", *pair(curve(300,341, 300,392, 223,394, 225,345))),
        ("Add three whiskers on each cheek.", *pair(
            line(216,333,155,316), line(212,346,145,346), line(217,359,162,382))),
    ]
    if lion:
        steps.insert(3, ("Draw a wavy mane around the head.",
                         np.column_stack((300+r*np.cos(a),300+r*np.sin(a)))))
        steps.append(("Put little tufts in the mane.", *[
            line(300+185*np.cos(t),300+185*np.sin(t),300+220*np.cos(t),300+220*np.sin(t))
            for t in np.arange(0,2*np.pi,np.pi/4) if not (3.2 < t < 6)]))
    else:
        steps.insert(3, ("Add three stripes on the forehead.",
                         line(284,136,300,220,316,136), *pair(line(223,154,259,206,252,142))))
        steps.append(("Make pointy stripes beside the eyes.", *pair(
            line(152,227,196,252,142,253), line(137,274,195,287,135,301))))
    return steps


def owl():
    return [
        ("Start with a wide U for the body.", oval(300,290,195,218,0,180)),
        ("Draw two pointy ears and a dip.", curve(105,290,90,231,127,210,92,98,
                                               227,182,373,182,508,98,473,210,510,231,495,290)),
        ("Draw two big round eyes.", *pair(oval(222,247,75))),
        ("Add smaller circles inside.", *eyes(222,247,31)),
        ("Make a little diamond beak.", line(273,308,300,286,327,308,300,347,273,308)),
        ("Curve two wings down the sides.", *pair(curve(110,286,180,310,211,399,185,466))),
        ("Add V shapes for feathers.", *[line(x-16,y,x,y+16,x+16,y)
                                         for x,y in [(245,369),(300,369),(355,369),(270,413),(330,413)]]),
        ("Draw two feet with three toes each.", *pair(*[line(x,499,x-6,531) for x in (237,253,269)])),
    ]


def penguin():
    return [
        ("Draw a tall oval for the body.", oval(300,286,160,222)),
        ("Add a heart dip and a round tummy.", curve(300,188,205,74,146,225,204,293,
                                                 122,514,478,514,396,293,454,225,395,74,300,188)),
        ("Add two round eyes.", *eyes(244,222,17)),
        ("Draw a diamond for the beak.", line(252,270,300,249,348,270,300,301,252,270)),
        ("Sweep a flipper down the left side.", curve(146,225,42,317,56,474,153,374)),
        ("Copy that flipper on the right.", curve(454,225,558,317,544,474,447,374)),
        ("Add two flat feet at the bottom.", *pair(curve(221,479,102,501,155,569,289,508))),
        ("Add two tiny toes on each foot.", *pair(line(185,515,173,530),line(215,517,210,532))),
    ]


def fish():
    return [
        ("Draw a big oval lying on its side.", oval(255,300,190,137)),
        ("Make a triangle tail on the right.", line(432,250,554,174,554,426,432,350)),
        ("Add a curved fin on top.", curve(190,171,225,53,343,105,371,191)),
        ("Draw a smaller fin underneath.", curve(209,433,275,528,328,480,343,421)),
        ("Draw an eye and a small pupil.", oval(154,270,29),oval(146,270,13)),
        ("Add a smile and a curved gill.", oval(121,329,38,26,4,155),
         curve(212,215,260,257,260,343,212,385)),
        ("Make three curved rows of scales.", *[oval(x,y,22,25,-90,90)
            for x in (280,327,374) for y in (251,301,351)]),
        ("Blow three bubbles above the fish.", oval(72,200,15),oval(109,144,22),oval(64,80,28)),
    ]


def turtle():
    return [
        ("Draw a large oval for the shell.", oval(300,316,155,163)),
        ("Add a round head above it.", oval(300,109,72,67,135,405)),
        ("Give the turtle eyes and a smile.", *eyes(269,98,12),oval(300,119,28,16,5,175)),
        ("Draw a long flipper on the left.", curve(188,203,40,121,0,391,145,308)),
        ("Add the other front flipper.", curve(412,203,560,121,600,391,455,308)),
        ("Make two smaller back flippers.", *pair(curve(159,383,49,506,140,587,232,462))),
        ("Draw a six-sided shape in the shell.",
         line(300,222,379,269,379,363,300,410,221,363,221,269,300,222)),
        ("Join each corner to the shell edge.",line(300,222,300,153),line(300,410,300,479),
         *pair(line(221,269,167,232),line(221,363,167,400))),
    ]


LESSONS = {
    "butterfly": ("Butterfly", "Insects", butterfly),
    "lion": ("Lion", "Land animals", lambda: cat(True)),
    "tiger": ("Tiger", "Land animals", lambda: cat(False)),
    "owl": ("Owl", "Birds", owl),
    "penguin": ("Penguin", "Birds", penguin),
    "fish": ("Fish", "Ocean animals", fish),
    "turtle": ("Sea turtle", "Ocean animals", turtle),
}


@dataclass
class Lesson:
    title: str
    steps: list[str]
    drawing: StrokeSet


def lesson(key):
    title, _, make = LESSONS[key]
    drawing = StrokeSet(600, 760)
    instructions = []
    for index, (text, *paths) in enumerate(make()):
        instructions.append(text)
        for path in paths:
            pts = np.asarray(path + [0, 100], np.float32)
            drawing.strokes.append(Stroke(len(drawing.strokes), "outline", 2.6, pts, priority=index))
    return Lesson(title, instructions, drawing)
