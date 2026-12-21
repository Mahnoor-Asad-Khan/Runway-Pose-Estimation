"""Runway detection and pose estimation - demo GUI.
Run from the repo root:  python app.py [model_dir]   (needs: pip install gradio)"""
import glob
import sys

import cv2
import gradio as gr
import numpy as np

from src.geometry.camera import R_C2W_LEVEL, intrinsics_from_fov
from src.geometry.pnp import runway_corners_3d, solve_pose
from src.pipeline import SIZE, RunwayPipeline

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "runs/seg_b0/best"
pipe = RunwayPipeline(MODEL_DIR)

GREEN = gr.themes.Color(name="forest", c50="#f1f7f3", c100="#dfece4", c200="#c0d9ca", c300="#94bea6",
                        c400="#649d7f", c500="#438062", c600="#31664d", c700="#28523f",
                        c800="#224234", c900="#1d372c", c950="#0f1f19")
THEME = gr.themes.Soft(primary_hue=GREEN, secondary_hue=GREEN, neutral_hue="zinc",
                       font=[gr.themes.GoogleFont("Inter"), "sans-serif"]).set(
    button_primary_background_fill="*primary_600", button_primary_background_fill_hover="*primary_700",
    button_primary_text_color="white", slider_color="*primary_600")
CSS = """
.signal {padding: 16px 20px; border-radius: 12px; margin-bottom: 12px;}
.signal h2, .signal p, .signal b {color: #fff !important; margin: 0;}
.signal h2 {font-size: 1.5rem;} .signal p {font-size: 1.1rem; margin-top: 6px;}
.signal.unknown {background: #8a5300;}
.signal.ok {background: #137a3a;}
.signal.bad {background: #c81e1e; animation: blink 1s ease-in-out infinite;}
@keyframes blink {50% {box-shadow: 0 0 0 7px rgba(220, 38, 38, .55);}}
.gradio-container {max-width: 1150px !important; margin: auto;}
#head {display: flex; align-items: center; justify-content: space-between; gap: 20px; overflow: hidden;
       padding: 0 0 0 28px; min-height: 170px; border-radius: 16px; background: linear-gradient(#0f1f19, #28523f);}
#head > div {padding: 22px 0;}
#head svg {width: 320px; height: 170px; flex-shrink: 0;}
@media (max-width: 700px) {#head {padding-right: 28px;} #head svg {display: none;}}
#steps {display: flex; flex-wrap: wrap; gap: 10px; list-style: none; padding: 0; margin: 12px 0 0; counter-reset: n;}
#steps li {flex: 1; min-width: 180px; margin: 0; padding: 10px 14px; border-radius: 10px; counter-increment: n;
           border: 1px solid var(--border-color-primary); color: var(--body-text-color);}
#steps li::before {content: counter(n); display: inline-block; width: 24px; height: 24px; line-height: 24px;
                   margin-right: 10px; border-radius: 50%; text-align: center; background: #31664d; color: #fff;}
#head h1 {font-size: 1.7rem; margin: 0; color: #fff;}
#head p {margin: 6px 0 0; color: #c0d9ca;}
.cards {display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px;}
.card {flex: 1; min-width: 140px; padding: 14px 16px; border-radius: 10px;
       background: var(--block-background-fill); border: 1px solid var(--border-color-primary);
       border-top: 3px solid #438062;}
.card b {display: block; font-size: 1.8rem; color: var(--body-text-color);}
.card span {font-size: .85rem; color: var(--body-text-color); opacity: .75;}
.note {padding: 14px; border-radius: 10px; border: 1px solid var(--border-color-primary);
       border-left: 4px solid #438062; color: var(--body-text-color);}
"""


def cards(*items):
    return '<div class="cards">' + "".join(f'<div class="card"><b>{v}</b><span>{k}</span></div>'
                                            for k, v in items) + "</div>"


def attitude(corners, length, width, fov):
    """Camera pitch, yaw and roll in degrees, from the rotation that solve_pose returns."""
    R = solve_pose(runway_corners_3d(length, width), corners, intrinsics_from_fov(SIZE, SIZE, fov))[0]
    M = R.T @ R_C2W_LEVEL.T  # camera attitude relative to the runway
    pitch = np.arcsin(np.clip(M[2, 0], -1, 1))
    yaw = np.arctan2(M[1, 0], M[0, 0])
    roll = np.arctan2(M[2, 1], M[2, 2])
    return np.degrees([pitch, yaw, roll])


# Demo warning limits (not official aviation limits) - change them here
MAX_ROLL, MAX_PITCH, MAX_YAW = 10, 10, 10   # degrees
MAX_SIDE_ANGLE = 3                          # degrees off the centre line
MIN_GLIDE, MAX_GLIDE = 2, 4.5               # approach angle in degrees (normal is about 3)


def problems(c, pitch, yaw, roll):
    """List of (what is wrong, what to do)."""
    found = []
    if abs(roll) > MAX_ROLL:
        side, fix = ("RIGHT", "LEFT") if roll > 0 else ("LEFT", "RIGHT")
        found.append((f"Tilted: {side} wing down {abs(roll):.0f}°", f"ROLL {fix}"))
    if abs(pitch) > MAX_PITCH:
        nose, fix = ("UP", "LOWER") if pitch > 0 else ("DOWN", "RAISE")
        found.append((f"Nose {nose} {abs(pitch):.0f}°", f"{fix} THE NOSE"))
    if abs(yaw) > MAX_YAW:
        side, fix = ("LEFT", "RIGHT") if yaw > 0 else ("RIGHT", "LEFT")
        found.append((f"Heading turned {side} {abs(yaw):.0f}°", f"TURN {fix}"))
    ahead = c["distance_m"] + 300  # aim point is about 300 m past the runway start
    if abs(np.degrees(np.arctan2(c["lateral_m"], ahead))) > MAX_SIDE_ANGLE:
        side, fix = ("LEFT", "RIGHT") if c["lateral_m"] > 0 else ("RIGHT", "LEFT")
        found.append((f"{abs(c['lateral_m']):.0f} m {side} of centre line", f"MOVE {fix}"))
    glide = np.degrees(np.arctan2(c["height_m"], ahead))
    if glide > MAX_GLIDE:
        found.append(("Too HIGH for the approach", "DESCEND"))
    elif glide < MIN_GLIDE:
        found.append(("Too LOW for the approach", "CLIMB"))
    return found


def signal(found):
    if not found:
        return '<div class="signal ok"><h2>✔ POSITION OK</h2><p>Aircraft is within the limits.</p></div>'
    rows = "".join(f"<p>{what} → <b>{action}</b></p>" for what, action in found)
    return f'<div class="signal bad"><h2>⚠ WARNING: CORRECT YOUR POSITION</h2>{rows}</div>'


def analyse(image, length, width, fov):
    if image is None:
        return None, '<div class="note">Upload an approach image first.</div>'
    r = pipe.run(image, length, width, fov)
    if r["corners"] is None:
        return r["overlay"], '<div class="signal unknown"><h2>⚠ POSITION NOT CHECKED</h2><p>No runway found in the central area of the image.</p></div>'
    if r["camera"] is None:
        return r["overlay"], '<div class="signal unknown"><h2>⚠ POSITION NOT CHECKED</h2><p>Runway found, but the pose could not be computed.</p></div>'
    c = r["camera"]
    side = "left" if c["lateral_m"] >= 0 else "right"
    pitch, yaw, roll = attitude(r["corners"], length, width, fov)
    angles = cards((f"Pitch (nose {'up' if pitch >= 0 else 'down'})", f"{abs(pitch):.1f}°"),
                   (f"Yaw (turned {'left' if yaw >= 0 else 'right'})", f"{abs(yaw):.1f}°"),
                   (f"Roll ({'right' if roll >= 0 else 'left'} wing down, rough)", f"{abs(roll):.1f}°"))
    found = problems(c, pitch, yaw, roll)
    cv2.rectangle(r["overlay"], (0, 0), (SIZE - 1, SIZE - 1), (220, 30, 30) if found else (30, 160, 70), 24)
    return r["overlay"], signal(found) + cards(("Distance to runway", f"{c['distance_m']:.0f} m"),
                               (f"Offset from centre line ({side})", f"{abs(c['lateral_m']):.0f} m"),
                               ("Height above runway", f"{c['height_m']:.0f} m")) + angles


with gr.Blocks(title="Runway Detection") as demo:
    gr.HTML('<div id="head"><div><h1>Runway Detection &amp; Pose Estimation</h1>'
            "<p>Upload an approach image to find the runway and your position relative to it.</p></div>"
            '<svg viewBox="0 0 320 160" preserveAspectRatio="xMidYMax meet" aria-hidden="true"><path d="M0 22H320" stroke="#649d7f" stroke-width="1"/><path d="M153 22H167L238 160H82Z" fill="#0f1f19"/><path d="M160 30V160" stroke="#fff" stroke-width="3" stroke-dasharray="4 7 8 10 14 14 22 18 30"/><g fill="#ffd479"><circle cx="151" cy="32" r="1.2"/><circle cx="169" cy="32" r="1.2"/><circle cx="143" cy="48" r="1.6"/><circle cx="177" cy="48" r="1.6"/><circle cx="131" cy="70" r="2.2"/><circle cx="189" cy="70" r="2.2"/><circle cx="114" cy="100" r="3"/><circle cx="206" cy="100" r="3"/><circle cx="91" cy="142" r="4"/><circle cx="229" cy="142" r="4"/></g></svg></div>'
            '<ol id="steps"><li>Find the runway</li><li>Mark its four corners</li><li>Estimate your position</li></ol>')
    with gr.Row(equal_height=False):
        with gr.Column():
            img = gr.Image(type="numpy", label="Approach image", height=420)
            with gr.Row():
                length = gr.Slider(1000, 5000, value=3100, step=50, label="Runway length (m)")
                width = gr.Slider(25, 80, value=46, step=1, label="Runway width (m)")
            fov = gr.Slider(30, 120, value=60, step=1, label="Camera field of view (°)")
            btn = gr.Button("Analyse", variant="primary", size="lg")
        with gr.Column():
            result = gr.HTML(cards(("Distance to runway", "–"), ("Offset from centre line", "–"),
                                   ("Height above runway", "–"))
                             + cards(("Pitch", "–"), ("Yaw", "–"), ("Roll", "–")))
            out = gr.Image(label="Detected runway and corners", height=420, interactive=False)
    examples = sorted(glob.glob("examples/*.[jp][pn]g"))
    if examples:
        gr.Examples(examples=[[e] for e in examples], inputs=img, label="Examples")
    gr.Markdown("<center><small>Estimates only - distance is the least certain value, "
                "especially when the runway looks small.</small></center>")
    btn.click(analyse, [img, length, width, fov], [out, result])

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
