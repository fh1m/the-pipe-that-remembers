#!/usr/bin/env python3
"""A pretend slalom for the real navigator: versions/dino_idea_v12.py, lifted out of its file and not touched.

Four red pipes stand in a line. A robot swims past at half a metre a second. We draw what its camera would see, hand it the
boxes a perfect detector would give, and write down what it says. Then again, with two lines changed.

  python3 course.py
"""
import ast, os, types
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2, numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__)); W, H, F = 640, 480, 500.0
TALL, WIDE = 1.5, 0.2                                  # metres. 0.2 is the width version 12 was told
PIPES = [(0.35, 4.0), (-0.35, 6.5), (0.35, 9.0), (-0.35, 11.5)]      # left or right of the line, and how far along it

def navigator(fixed):
    src = open(HERE + "/versions/dino_idea_v12.py").read(); room = dict(np=np, cv2=cv2, deque=deque, dataclass=dataclass, List=List, Tuple=Tuple, Optional=Optional, linear_sum_assignment=linear_sum_assignment, YOLO=lambda _: None)
    if fixed:
        for was, now in [("if conf > 0.8 and template_score > 0.7 and len(self.pipe_templates) < 5:", "if conf > 0.8 and (not self.pipe_templates or template_score > 0.7) and len(self.pipe_templates) < 5:"),
                         ("(self.real_pipe_diameter * self.focal_length) / max(height, 1)", "(self.real_pipe_diameter * self.focal_length) / max(width, 1)")]:
            assert src.count(was) == 1; src = src.replace(was, now)
    for n in ast.parse(src).body:
        if (isinstance(n, ast.ClassDef)) or (isinstance(n, ast.Assign) and n.targets[0].id != "device"): exec(compile(ast.Module([n], []), "v12", "exec"), room)
    return room["SlalomNavigator"]("")

def look(z, noise):
    """What the camera sees from here, and the boxes round the red things in it."""
    im = np.full((H, W, 3), (118, 92, 30), np.uint8); im[H // 2:] = (96, 80, 34)
    for i in range(-12, 13):                            # tiles on the floor, so there's something to see moving
        for d in np.arange(np.ceil(z + .8), z + 14, 1.0): cv2.circle(im, (int(W / 2 + F * i * .5 / (d - z)), int(H / 2 + F * .8 / (d - z))), 2, (150, 130, 80), -1)
    boxes = []; near = None
    for x, pz in sorted(PIPES, key=lambda p: -p[1]):
        d = pz - z
        if d < .6: continue
        u = W / 2 + F * x / d; w = F * WIDE / d / 2; t = F * TALL / d / 2; x1, y1, x2, y2 = [float(np.clip(v, 0, m)) for v, m in ((u - w, W), (H / 2 - t, H), (u + w, W), (H / 2 + t, H))]
        if x2 - x1 < 3: continue
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), (36, 36, 190), -1); cv2.rectangle(im, (int(x1), int(y1)), (int(x1 + (x2 - x1) * .3), int(y2)), (90, 90, 235), -1)
        boxes.append([x1, y1, x2, y2, .93, 0]); near = d
    return np.clip(im.astype(int) + noise.normal(0, 5, im.shape), 0, 255).astype(np.uint8), boxes, near

def swim(fixed):
    nav = navigator(fixed); noise = np.random.default_rng(4); said, true, stop, slow, learned = [], [], [], [], []; n = 0
    class Row(list):
        def tolist(self): return list(self)
    for z in np.arange(0, 11.0, .5 / 15):
        im, boxes, near = look(z, noise); det = types.SimpleNamespace(boxes=types.SimpleNamespace(data=[Row(b) for b in boxes]))
        yolo = lambda _: [det]; nav.yolo = type("Y", (), {"__call__": lambda s, f: [det], "names": {0: "red_pipe"}})()
        pipes, flow, cmd = nav.process_frame(im); n += 1; learned.append(len(nav.pipe_templates))
        if near is not None and pipes: true.append(near); said.append(cmd["min_distance"]); stop.append(cmd["emergency"]); slow.append(cmd["speed"])

    return dict(learned=learned[-1], said=np.array(said), true=np.array(true), emergency=float(np.mean(stop)), speed=float(np.mean(slow)), memories=nav.pipe_templates)

if __name__ == "__main__":
    for fixed in (False, True):
        r = swim(fixed); off = np.median(r["said"] / r["true"])
        print(f"{'two lines changed' if fixed else 'version 12, as written':<24} memories made: {r['learned']}   says a pipe 4 m away is {4 * off:4.1f} m away   emergency: {r['emergency']:4.0%} of the time   speed: {r['speed']:.2f}")
