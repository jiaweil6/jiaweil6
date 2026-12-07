"""Write a .wav whose spectrogram spells a name, plus a dark 'studio' render of that spectrogram.

What you hear is a slow, gently strummed nylon-string guitar progression (Am Fmaj7 C G Am | Fmaj7 G
Am), one strum per letter, made with a Karplus-Strong plucked-string model in a warm hall reverb and
kept under F_GUITAR. What you see is drawn above it: quiet noise in the F_LO..F_HI band, shaped
into the letters, which reads as a little air over the guitar.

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
from scipy.signal import butter, fftconvolve, istft, lfilter, sosfiltfilt, stft

TEXT = sys.argv[1] if len(sys.argv) > 1 else "DAVID LIU"
FONT = sys.argv[2] if len(sys.argv) > 2 else "/System/Library/Fonts/Supplemental/Arial Black.ttf"
OUT = Path(__file__).parent / "david-liu"

SR, NFFT, HOP = 44100, 2048, 512
DUR = 8.0
F_GUITAR = 3000                          # the guitar is low-passed here so it stays under the letters
F_LO, F_HI, F_SHOW = 4500, 14500, 16000  # text band, and top of the plot
LETTERS_DB = -30                         # letter noise level relative to the guitar (RMS)
# one open-position chord per letter (spaces let the last chord ring), cycled if the text is longer,
# as MIDI notes from the lowest string up
AM, FMAJ7, C, G = [45, 52, 57, 60, 64], [41, 48, 53, 57, 60, 64], [48, 52, 55, 60, 64], [43, 47, 50, 55, 59, 67]
CHORDS = [AM, FMAJ7, C, G, AM, FMAJ7, G, AM]
STRUM = 0.045  # s between strings: a slow downstroke
AMBER, GREEN, PANEL = "#ffb000", "#39ff14", "#0b0b0b"

font = ImageFont.truetype(FONT, 200)
L, T, R, B = font.getbbox(TEXT)
PAD = 40
IMG_W = R - L + 2 * PAD
rng = np.random.default_rng(0)


def text_mask(n_frames, n_bins):
    """Text bitmap shaped (n_bins, n_frames), row 0 = lowest frequency."""
    img = Image.new("L", (IMG_W, B - T + PAD), 0)
    ImageDraw.Draw(img).text((PAD - L, PAD // 2 - T), TEXT, font=font, fill=255)
    img = img.resize((n_frames, n_bins), Image.LANCZOS)
    return np.flipud(np.asarray(img, dtype=float) / 255)


def griffin_lim(mag, iters=40):
    """Noise whose STFT magnitude matches mag."""
    Z = mag * np.exp(2j * np.pi * rng.random(mag.shape))
    for _ in range(iters):
        _, x = istft(Z, SR, nperseg=NFFT, noverlap=NFFT - HOP)
        _, _, S = stft(x, SR, nperseg=NFFT, noverlap=NFFT - HOP)
        Z = mag * np.exp(1j * np.angle(S[:, : mag.shape[1]]))
    _, x = istft(Z, SR, nperseg=NFFT, noverlap=NFFT - HOP)
    return x


def pluck(f0, n, vel):
    """One plucked nylon string, n samples long (Karplus-Strong).

    The loop is a delay, a two-point average (the string loses its highs as it rings) and a
    first-order allpass for the fractional part of the period, so every string is in tune.
    """
    period = SR / f0
    N = int(period - 0.6)
    d = period - 0.5 - N                       # allpass delay, in (0.1, 1.1)
    c = (1 - d) / (1 + d)
    g = 10 ** (-3 / (f0 * (3.5 - f0 / 400)))  # per-period gain: low strings ring ~3 s, high ones less
    # 1 / (1 - g z^-N * (1 + z^-1)/2 * (c + z^-1)/(1 + c z^-1)), over a common denominator
    a = np.zeros(N + 3)
    a[0], a[1] = 1, c
    a[N:N + 3] -= g / 2 * np.array([c, 1 + c, 1])
    # excitation: one period of soft (low-passed) noise, plucked a fifth of the way along the string
    x = lfilter([0.35], [1, -0.65], rng.uniform(-1, 1, N))
    x -= np.roll(x, int(0.2 * N))
    x = np.concatenate([vel * x, np.zeros(n - N)])
    return lfilter([1, c], a, x)


def fade(n, ms):
    """Linear fade in and out over ms milliseconds."""
    k = max(1, min(n // 2, int(SR * ms / 1000)))
    env = np.ones(n)
    env[:k] = env[-k:][::-1] = np.linspace(0, 1, k)
    return env


freqs = np.fft.rfftfreq(NFFT, 1 / SR)
n_frames = int(DUR * SR / HOP)
n = n_frames * HOP
band = (freqs >= F_LO) & (freqs <= F_HI)
mask = np.zeros((len(freqs), n_frames))
mask[band] = text_mask(n_frames, band.sum())
# letters a little brighter toward the top, so the colormap runs red to yellow
mag = mask * 10 ** (-12 / 20 * (1 - np.clip((freqs - F_LO) / (F_HI - F_LO), 0, 1)))[:, None]

# guitar: one slow downstroke per letter; each strum damps the strings of the one before
to_sec = lambda x: (x - L + PAD) / IMG_W * n_frames * HOP / SR  # glyph x (font px) -> time
starts = [to_sec(font.getlength(TEXT[:i])) for i, ch in enumerate(TEXT) if ch != " "]
guitar = np.zeros(n)
for t0, t1, chord in zip(starts, starts[1:] + [DUR], CHORDS * len(TEXT)):
    for j, midi in enumerate(chord):
        i0 = int((t0 + j * STRUM + rng.uniform(0, 0.012)) * SR)
        i1 = min(int(t1 * SR) + int(0.08 * SR), n)  # ring a moment into the next strum
        vel = rng.uniform(0.7, 0.9) * (1 - 0.06 * j)  # a downstroke eases off toward the thin strings
        string = pluck(440 * 2 ** ((midi - 69) / 12), i1 - i0, vel)
        string[-int(0.08 * SR):] *= np.linspace(1, 0, int(0.08 * SR))
        guitar[i0:i1] += string

# a soft body bump around 100-250 Hz, then a darkened hall
body = butter(2, [90, 260], "bandpass", fs=SR, output="sos")
guitar += 0.6 * sosfiltfilt(body, guitar)
ir_n = int(2.8 * SR)
ir = sosfiltfilt(butter(2, 2500, fs=SR, output="sos"), rng.standard_normal(ir_n)) * np.exp(-np.arange(ir_n) / SR / 0.7)
wet = fftconvolve(guitar, ir)[:n]
guitar = guitar + 0.35 * wet * np.sqrt((guitar**2).mean() / (wet**2).mean())
guitar = sosfiltfilt(butter(8, F_GUITAR, fs=SR, output="sos"), guitar)

letters = griffin_lim(mag)
letters = np.pad(letters, (0, max(0, n - len(letters))))[:n]
letters *= 10 ** (LETTERS_DB / 20) * np.sqrt((guitar**2).mean() / (letters**2).mean())
y = (guitar + letters) * fade(n, 60)
y = 0.89 * y / np.abs(y).max()
wavfile.write(f"{OUT}.wav", SR, (y * 32767).astype(np.int16))

# re-analyze the written audio and check the name is really in it
_, _, S = stft(y, SR, nperseg=NFFT, noverlap=NFFT - HOP)
P = np.abs(S[:, :n_frames]) ** 2
inside = P[band][mask[band] > 0.5].mean()
outside = P[band][mask[band] < 0.05].mean()
ratio_db = 10 * np.log10(inside / outside)
assert ratio_db > 15, f"text barely visible in spectrogram ({ratio_db:.1f} dB)"
print(f"text/background contrast: {ratio_db:.1f} dB")

# studio-style render with an analyzer slope (+4.5 dB/octave around 1 kHz, as many spectrum
# analyzers do), so the guitar's harmonics show instead of saturating, and the colors scaled to the letters
SLOPE = 4.5
db = 10 * np.log10(P + 1e-12) + SLOPE * np.log2(np.maximum(freqs, 20) / 1000)[:, None]
top = np.percentile(db[band][mask[band] > 0.5], 99)
show = freqs <= F_SHOW
plt.rcParams["font.family"] = "monospace"
fig, ax = plt.subplots(figsize=(12, 4), dpi=150, facecolor=PANEL)
ax.set_facecolor("black")
ax.imshow(db[show], origin="lower", aspect="auto", cmap="inferno",
          vmin=top - 50, vmax=top,
          extent=[0, n_frames * HOP / SR, 0, F_SHOW / 1000])
ax.grid(color=GREEN, alpha=0.18, linewidth=0.6)
ax.tick_params(colors=AMBER, labelsize=9)
for s in ax.spines.values():
    s.set_color("#333")
ax.set_xlabel("time (s)", color=AMBER, fontsize=9)
ax.set_ylabel("freq (kHz)", color=AMBER, fontsize=9)
ax.set_title("● SPECTRUM ANALYZER   david-liu.wav   44.1 kHz   2048-pt STFT   slope 4.5 dB/oct",
             color=GREEN, loc="left", fontsize=10, pad=8)
fig.tight_layout()
fig.savefig(f"{OUT}.png", facecolor=PANEL)
print(f"wrote {OUT}.wav and {OUT}.png")
