"""Lights the windows of an apartment block: 53 weeks x 7 days, one window per day.

The building is pre-rendered in layers.npz, once dark and once with every window lit.
This script asks GitHub for the contributions and switches on the right windows.

Usage: GITHUB_TOKEN=... python windows.py <user> <output folder>
"""
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FRAMES, FPS = 45, 15
WEEKS, DAYS = 53, 7
LIGHT = {"NONE": 0.0, "FIRST_QUARTILE": 0.24, "SECOND_QUARTILE": 0.46, "THIRD_QUARTILE": 0.75, "FOURTH_QUARTILE": 1.1}
# Where the windows are in the picture: scale (px per meter), distances in meters
SCALE, PITCH_X, PITCH_Z, TOP_ROW_Y = 141.1, 0.157, 0.221, 69.0


def contributions(user):
    query = """query($user: String!) { user(login: $user) { contributionsCollection { contributionCalendar {
      weeks { contributionDays { weekday contributionLevel } } } } } }"""
    request = urllib.request.Request(
        "https://api.github.com/graphql",
        json.dumps({"query": query, "variables": {"user": user}}).encode(),
        {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}", "User-Agent": "profile-windows"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    if data.get("errors"):
        raise SystemExit(f"GitHub API: {data['errors']}")
    weeks = data["data"]["user"]["contributionsCollection"]["contributionCalendar"]["weeks"][-WEEKS:]
    light = np.zeros((DAYS, WEEKS), np.float32)
    for column, week in enumerate(weeks, WEEKS - len(weeks)):
        for day in week["contributionDays"]:
            light[day["weekday"], column] = LIGHT[day["contributionLevel"]]
    return light


def blur(image, sigma):
    pad = int(min(3 * sigma, min(image.shape[:2]) - 1))
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="edge").astype(np.float32)
    h, w = padded.shape[:2]
    kernel = np.exp(-2 * (np.pi * sigma) ** 2 * (np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None] ** 2))
    out = np.fft.irfft2(np.fft.rfft2(padded, axes=(0, 1)) * kernel[..., None], s=(h, w), axes=(0, 1))
    return out[pad:h - pad, pad:w - pad].astype(np.float32)


def tone(x):
    x = np.maximum(x, 0) * 0.8
    y = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.maximum(y, 1e-6) ** (1 / 2.4) - 0.055)


def main(user, out):
    layers = np.load(Path(__file__).parent / "layers.npz")
    dark, lit = layers["dark"].astype(np.float32) * 1.25, layers["lit"].astype(np.float32)
    h, w = dark.shape[:2]
    light = contributions(user)
    print(f"{int((light > 0).sum())} windows are lit")

    # Which window does each pixel belong to?
    column = np.clip(np.round((np.arange(w) - w / 2) / SCALE / PITCH_X + WEEKS // 2), 0, WEEKS - 1).astype(int)
    row = np.clip(np.round((np.arange(h) - TOP_ROW_Y) / SCALE / PITCH_Z), 0, DAYS - 1).astype(int)

    rng = np.random.default_rng(int(light.sum() * 100))
    on = np.argwhere(light > 0)
    picks = on[rng.permutation(len(on))[:5]]  # one TV, four people who switch the light off and on
    flicker = 0.35 + 0.65 * rng.random(FRAMES)

    n = 150
    x0, y0, depth = rng.random(n) * w, rng.random(n), rng.random(n) ** 1.6
    laps = np.round(4 + 3 * depth)

    def rain(f):
        image = Image.new("L", (w * 2, h * 2))
        draw = ImageDraw.Draw(image)
        for x, y, z, lap in zip(x0, y0, depth, laps):
            length = 22 + 60 * z
            top = ((y + f / FRAMES * lap) % 1) * (h + 2 * length) - length
            draw.line([(x * 2, top * 2), ((x + length * 0.045) * 2, (top + length) * 2)], fill=int(45 + 110 * z), width=1 + int(z * 1.6))
        return np.asarray(image.resize((w, h), Image.BOX), np.float32)[..., None] / 255

    frames = []
    for f in range(FRAMES):
        now = np.repeat(light[..., None], 3, 2)
        for i, (r, c) in enumerate(picks):
            if i == 0:
                now[r, c] = np.array([0.35, 1.1, 3.2], np.float32) * 0.6 * flicker[f]
            elif 6 + i * 6 <= f < 15 + i * 6:
                now[r, c] = 0
        x = dark + lit * blur(now[row][:, column], 1.5)
        x = x + 0.12 * blur(np.minimum(x, 8), 4) + 0.07 * blur(np.minimum(x, 8), 18)
        x = x + rain(f) * (blur(np.minimum(x, 3), 30) * 0.3 + 0.012)
        frames.append(Image.fromarray((np.clip(tone(x), 0, 1) * 255 + 0.5).astype(np.uint8)))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames[0].save(out / "windows.webp", save_all=True, append_images=frames[1:], duration=round(1000 / FPS), loop=0, quality=80, method=4)
    frames[0].save(out / "windows-still.webp", quality=88)


if __name__ == "__main__":
    main(*sys.argv[1:])
