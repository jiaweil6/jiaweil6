"""Write a .wav whose spectrogram spells a name, plus a dark 'studio' render of that spectrogram.

Each letter is a gently strummed guitar chord, made by additive synthesis: every string is a
plucked tone whose partials decay (the high ones faster), strummed low to high. The partials below
F_LO always sound; the ones inside the text band sound only where the letter is drawn, so the
letters appear as stripes that fade a little toward their right edge as each strum rings out.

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
DUR = 8.0
F_LO, F_HI, F_SHOW = 2000, 12000, 14000  # text band, and top of the plot
# one open-position chord per letter (spaces let the last chord ring), cycled if the text is longer:
# Am Fmaj7 C G Am | Fmaj7 G Am, as MIDI notes low string to high
AM, FMAJ7, C, G = [45, 52, 57, 60, 64], [53, 57, 60, 64], [48, 52, 55, 60, 64], [43, 47, 50, 55, 62, 67]
CHORDS = [AM, FMAJ7, C, G, AM, FMAJ7, G, AM]
STRUM = 0.035     # s between strings, a slow downstroke
PLUCK = 0.13      # pluck position along the string (shapes the partial amplitudes)
INHARM = 1e-5     # string stiffness: partial k sits at k*f0*sqrt(1 + INHARM*k^2)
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
rng = np.random.default_rng(0)
low, letters = np.zeros(n), np.zeros(n)
starts = [(i, to_sec(font.getlength(TEXT[:i]))) for i, ch in enumerate(TEXT) if ch != " "]
for (i, t0), (_, t1), chord in zip(starts, starts[1:] + [(None, DUR)], CHORDS * len(TEXT)):
    for j, midi in enumerate(chord):  # each string rings until the next strum damps it
        f0 = 440 * 2 ** ((midi - 69) / 12)
        seg = slice(int((t0 + j * STRUM + rng.uniform(0, 0.008)) * SR), int(min(t1, DUR) * SR))
        ts = t[seg]
        lt = ts - ts[0]
        vel = rng.uniform(0.75, 1.0)
        edges = fade(len(ts), 25)
        for k in range(1, 400):
            f = k * f0 * np.sqrt(1 + INHARM * k * k)
            if f > F_HI:
                break
            amp = vel * (abs(np.sin(np.pi * k * PLUCK)) + 0.05) / k
            env = edges * (1 - np.exp(-lt / 0.004)) * np.exp(-lt * (1 + f / 4000) / 2.2)
            tone = amp * env * np.sin(2 * np.pi * f * ts + rng.uniform(0, 2 * np.pi))
            if f < F_LO:
                low[seg] += tone
            else:
                letters[seg] += tone * np.interp(ts, frame_t, mask[int(round(f * NFFT / SR))])

# a hall-ish reverb on the low partials only (on the letters it would smear them to the right)
ir = rng.standard_normal(int(2.0 * SR)) * np.exp(-np.arange(int(2.0 * SR)) / SR / 0.5)
wet = fftconvolve(low, ir)[:n]
y = low + 0.3 * wet * np.sqrt((low**2).mean() / (wet**2).mean()) + letters
norm = lambda x: x / np.abs(x).max()
y = 0.89 * norm(y * fade(n, 50))
wavfile.write(f"{OUT}.wav", SR, (y * 32767).astype(np.int16))

# re-analyze the written audio and check the name is really in it, averaging power over ~320 Hz
# (wider than the stripe spacing) so the gaps between harmonics don't count against the letters
_, _, S = stft(y, SR, nperseg=NFFT, noverlap=NFFT - HOP)
P = np.abs(S[:, :n_frames]) ** 2
Ps = uniform_filter1d(P, 15, axis=0)
check = band & (freqs > F_LO + 500)  # leave out where that averaging spreads the guitar body below F_LO
inside = Ps[check][mask[check] > 0.5].mean()
outside = Ps[check][mask[check] < 0.05].mean()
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
