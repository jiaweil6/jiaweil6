"""Write a .wav whose spectrogram spells a name, plus a dark 'studio' render of that spectrogram.

Each letter is one note of a melody in A minor, made by additive synthesis: the note's low
harmonics (under F_BODY) give it its pitch and body, and the harmonics inside the text band sound
only where the letter is drawn, so the letters appear as evenly spaced horizontal stripes.

Usage: python make_name.py ["DAVID LIU"] [font.ttf]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, stft

TEXT = sys.argv[1] if len(sys.argv) > 1 else "DAVID LIU"
FONT = sys.argv[2] if len(sys.argv) > 2 else "/System/Library/Fonts/Supplemental/Arial Black.ttf"
OUT = Path(__file__).parent / "david-liu"

SR, NFFT, HOP = 44100, 2048, 512
DUR = 6.0
F_LO, F_HI, F_SHOW = 2000, 12000, 14000  # text band, and top of the plot
F_BODY = 1000  # the notes' low harmonics stay under this
# one note per letter (spaces rest), cycled if the text is longer: A3 C4 E3 G3 A3 | E3 G3 A2
MELODY = [220.0, 261.63, 164.81, 196.0, 220.0, 164.81, 196.0, 110.0]
AMBER, GREEN, PANEL = "#ffb000", "#39ff14", "#0b0b0b"

font = ImageFont.truetype(FONT, 200)
L, T, R, B = font.getbbox(TEXT)
PAD = 40
IMG_W = R - L + 2 * PAD


def text_mask(n_frames, n_bins):
    """Text bitmap shaped (n_bins, n_frames), row 0 = lowest frequency."""
    img = Image.new("L", (IMG_W, B - T + PAD), 0)
    ImageDraw.Draw(img).text((PAD - L, PAD // 2 - T), TEXT, font=font, fill=255)
    img = img.resize((n_frames, n_bins), Image.LANCZOS)
    return np.flipud(np.asarray(img, dtype=float) / 255)


def fade(n, ms=8):
    """Short linear fade in and out, to keep note edges click-free."""
    k = max(1, min(n // 2, int(SR * ms / 1000)))
    env = np.ones(n)
    env[:k] = env[-k:][::-1] = np.linspace(0, 1, k)
    return env


freqs = np.fft.rfftfreq(NFFT, 1 / SR)
n_frames = int(DUR * SR / HOP)
band = (freqs >= F_LO) & (freqs <= F_HI)
mask = np.zeros((len(freqs), n_frames))
mask[band] = text_mask(n_frames, band.sum())

n = n_frames * HOP
t = np.arange(n) / SR
frame_t = np.arange(n_frames) * HOP / SR
to_sec = lambda x: (x - L + PAD) / IMG_W * n_frames * HOP / SR  # glyph x (font px) -> time
body, letters = np.zeros(n), np.zeros(n)
notes = iter(MELODY * len(TEXT))
for i, ch in enumerate(TEXT):
    if ch == " ":
        continue
    f0 = next(notes)
    end = to_sec(font.getlength(TEXT[: i + 1])) if i + 1 < len(TEXT) else DUR  # note lasts until the next letter
    seg = slice(int(to_sec(font.getlength(TEXT[:i])) * SR), int(min(end, DUR) * SR))
    ts = t[seg]
    edges = fade(len(ts))
    # body: the low harmonics, plucked (fast attack, decay to a sustain)
    lt = ts - ts[0]
    env = (1 - np.exp(-lt / 0.008)) * (0.4 + 0.6 * np.exp(-lt / 0.25)) * edges
    for k in range(1, int(F_BODY / f0) + 1):
        body[seg] += env * np.sin(2 * np.pi * k * f0 * ts) / k**1.5
    # letters: each harmonic in the band sounds wherever the letter covers its frequency
    for k in range(int(np.ceil(F_LO / f0)), int(F_HI / f0) + 1):
        gate = np.interp(ts, frame_t, mask[int(round(k * f0 * NFFT / SR))])
        letters[seg] += edges * gate * (k * f0 / F_LO) ** -0.5 * np.sin(2 * np.pi * k * f0 * ts)

# a soft A-minor pad under everything, and a short room reverb on the low parts only (on the
# letters it would smear them to the right)
swell = 0.5 - 0.5 * np.cos(2 * np.pi * t / DUR)
pad = swell * sum(a * np.sin(2 * np.pi * f * t) for f, a in [(55, 1), (110, 0.5), (164.81, 0.3)])
norm = lambda x: x / np.abs(x).max()
low = 0.55 * norm(body) + 0.15 * norm(pad)
rng = np.random.default_rng(0)
ir = rng.standard_normal(int(1.2 * SR)) * np.exp(-np.arange(int(1.2 * SR)) / SR / 0.3)
wet = fftconvolve(low, ir)[:n]
y = low + 0.2 * wet * np.sqrt((low**2).mean() / (wet**2).mean()) + 0.3 * norm(letters)
y = 0.89 * norm(y * fade(n, 50))
wavfile.write(f"{OUT}.wav", SR, (y * 32767).astype(np.int16))

# re-analyze the written audio and check the name is really in it, averaging power over ~320 Hz
# (wider than the stripe spacing) so the gaps between harmonics don't count against the letters
_, _, S = stft(y, SR, nperseg=NFFT, noverlap=NFFT - HOP)
P = np.abs(S[:, :n_frames]) ** 2
Ps = uniform_filter1d(P, 15, axis=0)
inside = Ps[band][mask[band] > 0.5].mean()
outside = Ps[band][mask[band] < 0.05].mean()
ratio_db = 10 * np.log10(inside / outside)
assert ratio_db > 15, f"text barely visible in spectrogram ({ratio_db:.1f} dB)"
print(f"text/background contrast: {ratio_db:.1f} dB")

# studio-style render, with the colors scaled to the letters rather than the louder body below them
db = 10 * np.log10(P + 1e-12)
top = np.percentile(db[band][mask[band] > 0.5], 99)
show = freqs <= F_SHOW
plt.rcParams["font.family"] = "monospace"
fig, ax = plt.subplots(figsize=(12, 4), dpi=150, facecolor=PANEL)
ax.set_facecolor("black")
ax.imshow(db[show], origin="lower", aspect="auto", cmap="inferno",
          vmin=top - 45, vmax=top,
          extent=[0, n_frames * HOP / SR, 0, F_SHOW / 1000])
ax.grid(color=GREEN, alpha=0.18, linewidth=0.6)
ax.tick_params(colors=AMBER, labelsize=9)
for s in ax.spines.values():
    s.set_color("#333")
ax.set_xlabel("time (s)", color=AMBER, fontsize=9)
ax.set_ylabel("freq (kHz)", color=AMBER, fontsize=9)
ax.set_title("● SPECTRUM ANALYZER   david-liu.wav   44.1 kHz   2048-pt STFT",
             color=GREEN, loc="left", fontsize=10, pad=8)
fig.tight_layout()
fig.savefig(f"{OUT}.png", facecolor=PANEL)
print(f"wrote {OUT}.wav and {OUT}.png")
