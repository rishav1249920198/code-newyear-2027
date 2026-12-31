import math
import os
import subprocess
import wave
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT_DIR = r"c:\Users\Pawan\Downloads\main folder\new-year-2027"
os.makedirs(OUT_DIR, exist_ok=True)

W, H = 1080, 1920
FPS = 30
DURATION = 21.0
N_FRAMES = int(FPS * DURATION)  # 630 frames
HORIZON_Y = 1280

RNG = np.random.default_rng(202702)

FONT_DIR = r"C:\Windows\Fonts"
F_GARA = os.path.join(FONT_DIR, "GARA.TTF")
F_GARA_I = os.path.join(FONT_DIR, "GARAIT.TTF")
F_GEORGIA_B = os.path.join(FONT_DIR, "georgiab.ttf")


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t):
    t = np.clip(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t):
    t = np.clip(t, 0.0, 1.0)
    return np.where(t < 0.5, 4.0 * t**3, 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0)


# ---------------------------------------------------------
# 1. SAMPLE HIGH-DENSITY 3D PARTICLE NUMERALS ("2026" -> "2027")
# ---------------------------------------------------------
def sample_numerals(text, count, font_size=330):
    cw, ch = 1080, 440
    img = Image.new("L", (cw, ch), 0)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(F_GEORGIA_B, font_size)
    bb = draw.textbbox((0, 0), text, font=font)
    x0 = (cw - (bb[2] - bb[0])) / 2.0 - bb[0]
    y0 = (ch - (bb[3] - bb[1])) / 2.0 - bb[1]
    draw.text((x0, y0), text, font=font, fill=255)
    arr = np.array(img, dtype=np.float32)
    edges = cv2.Canny((arr > 120).astype(np.uint8) * 255, 40, 140)
    ye, xe = np.where(edges > 0)
    yf, xf = np.where(arr > 140)

    n_edge = int(count * 0.55)
    n_fill = count - n_edge
    ie = RNG.integers(0, len(xe), n_edge)
    if_ = RNG.integers(0, len(xf), n_fill)

    xs = np.concatenate([xe[ie], xf[if_]]).astype(np.float32) - cw / 2.0
    ys = np.concatenate([ye[ie], yf[if_]]).astype(np.float32) - ch / 2.0
    xs += RNG.normal(0, 1.4, count).astype(np.float32)
    ys += RNG.normal(0, 1.4, count).astype(np.float32)
    zs = RNG.uniform(-24, 24, count).astype(np.float32)
    return np.stack([xs, ys, zs], axis=1)


N_TEXT = 6500
print("Sampling 6,500 numeral particles...")
p_2026 = sample_numerals("2026", N_TEXT, font_size=335)
p_2027 = sample_numerals("2027", N_TEXT, font_size=335)

# Keep "202" crisp, make "6" -> "7" explode wildly across the sky!
oa = np.argsort(p_2026[:, 0] + RNG.normal(0, 12, N_TEXT))
ob = np.argsort(p_2027[:, 0] + RNG.normal(0, 12, N_TEXT))
p_2026 = p_2026[oa]
p_2027 = p_2027[ob]
is_last = (p_2026[:, 0] > 145) | (p_2027[:, 0] > 145)

swirl_dir = RNG.normal(0, 1.0, (N_TEXT, 3)).astype(np.float32)
swirl_dir[:, 1] -= 0.45
swirl_dir /= np.linalg.norm(swirl_dir, axis=1, keepdims=True) + 1e-6
swirl_amp = RNG.uniform(160, 560, N_TEXT).astype(np.float32)
t_phase = RNG.uniform(0, 2 * np.pi, N_TEXT).astype(np.float32)
t_freq = RNG.uniform(3.0, 7.5, N_TEXT).astype(np.float32)
t_sz = RNG.choice([1, 2, 2, 2, 3], N_TEXT)

pal_text = np.array([
    [130, 224, 255],  # rich champagne gold (BGR)
    [225, 248, 255],  # hot ivory starlight
    [72, 188, 255],   # molten amber gold
    [155, 198, 255],  # warm rose gold
    [255, 238, 210],  # silver glint
], dtype=np.float32)
text_cols = pal_text[RNG.choice(len(pal_text), N_TEXT, p=[0.34, 0.28, 0.18, 0.12, 0.08])]

# ---------------------------------------------------------
# 2. RICH SKY + MILKY WAY + DISTANT MOUNTAINS + CITY LIGHTS
# ---------------------------------------------------------
print("Building layered midnight world...")
yy = np.linspace(0, 1, HORIZON_Y, dtype=np.float32)[:, None]
xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]

# Velvet midnight indigo -> warm sapphire -> subtle amber/rose horizon haze
SKY_BASE = np.zeros((HORIZON_Y, W, 3), dtype=np.float32)
SKY_BASE[:, :, 0] = 22 + 46 * (yy**1.15) + 18 * (yy**3.2)   # B
SKY_BASE[:, :, 1] = 8 + 18 * (yy**1.35) + 28 * (yy**4.0)    # G
SKY_BASE[:, :, 2] = 6 + 14 * (yy**1.4) + 54 * (yy**4.2)     # R

# Soft glowing golden dome along the horizon
dome = np.exp(-(xx**2) / 0.55) * np.exp(-((yy - 1.0) ** 2) / 0.065)
SKY_BASE[:, :, 0] += dome * 28.0
SKY_BASE[:, :, 1] += dome * 42.0
SKY_BASE[:, :, 2] += dome * 76.0

# Subtle diagonal Milky Way nebula dust
mw_dist = ((xx * 0.72 + (yy - 0.35) * 0.95) ** 2) / 0.095
mw = np.exp(-mw_dist) * (1.0 - yy * 0.65)
SKY_BASE[:, :, 0] += mw * 32.0
SKY_BASE[:, :, 1] += mw * 19.0
SKY_BASE[:, :, 2] += mw * 24.0

# Distant mountain ridge silhouette (gives real cinematic scale!)
mx = np.linspace(0, 1, W)
ridge = (
    HORIZON_Y - 12
    - 58 * np.exp(-((mx - 0.14) / 0.16) ** 2)
    - 42 * np.exp(-((mx - 0.38) / 0.18) ** 2)
    - 74 * np.exp(-((mx - 0.76) / 0.21) ** 2)
    - 34 * np.exp(-((mx - 0.94) / 0.11) ** 2)
    - 12 * np.sin(mx * 19.0)
    - 6 * np.sin(mx * 47.0)
).astype(np.int32)
MOUNTAIN_MASK = np.zeros((HORIZON_Y, W), dtype=np.bool_)
for x_i in range(W):
    MOUNTAIN_MASK[ridge[x_i]:, x_i] = True

# Twinkling city shoreline bokeh lights
N_CITY = 165
city_x = RNG.integers(10, W - 10, N_CITY)
city_y = np.array([min(HORIZON_Y - 4, HORIZON_Y - RNG.integers(2, 18)) for _ in range(N_CITY)])
city_r = RNG.choice([1, 2, 2, 3], N_CITY)
city_col = np.array([
    [130, 210, 255],
    [180, 232, 255],
    [140, 180, 255],
    [255, 220, 175],
], dtype=np.float32)[RNG.integers(0, 4, N_CITY)]
city_phase = RNG.uniform(0, 2 * np.pi, N_CITY)

# Cosmos stars
N_STARS = 420
star_x = RNG.integers(0, W, N_STARS)
star_y = RNG.integers(0, HORIZON_Y - 120, N_STARS)
star_r = RNG.choice([1, 1, 1, 2], N_STARS)
star_ph = RNG.uniform(0, 2 * np.pi, N_STARS)
star_fr = RNG.uniform(1.0, 3.8, N_STARS)
star_br = RNG.uniform(95, 245, N_STARS)

# ---------------------------------------------------------
# 3. LARGE FLOATING SKY LANTERNS (Clearly visible warm amber!)
# ---------------------------------------------------------
N_LAN = 48
lan_x0 = RNG.uniform(35, W - 35, N_LAN)
lan_y0 = RNG.uniform(120, HORIZON_Y + 60, N_LAN)
lan_vy = RNG.uniform(22, 54, N_LAN)
lan_sz = RNG.uniform(4.5, 11.5, N_LAN)
lan_ph = RNG.uniform(0, 2 * np.pi, N_LAN)
lan_sw = RNG.uniform(12, 36, N_LAN)

# ---------------------------------------------------------
# 4. MASSIVE SCREEN-SPACE FIREWORKS (Real Long-Exposure Streaks!)
# ---------------------------------------------------------
# (t_launch, t_burst, sx, sy, n_sparks, colors_bgr, radius_px, gravity_px, drag, life, style)
FW_EVENTS = [
    # Midnight ignition super-burst right behind "2027"
    (3.75, 4.50, 540, 620, 240, [(125, 228, 255), (210, 248, 255), (75, 185, 255)], 490, 140, 1.85, 3.3, "willow"),
    # Left & Right rapid golden wing salvo
    (4.65, 5.40, 225, 430, 175, [(115, 210, 255), (170, 165, 255), (235, 250, 255)], 340, 125, 2.0, 2.8, "peony"),
    (4.95, 5.70, 860, 410, 175, [(255, 215, 120), (140, 232, 255), (255, 245, 235)], 340, 125, 2.0, 2.8, "peony"),
    # Huge royal weeping willow overhead
    (6.20, 7.05, 520, 320, 260, [(95, 210, 255), (185, 240, 255), (60, 168, 255)], 510, 165, 1.65, 3.8, "willow"),
    # Rose-gold & electric cyan double rings
    (7.60, 8.35, 255, 340, 180, [(185, 155, 255), (225, 235, 255), (130, 200, 255)], 330, 110, 1.95, 2.9, "ring"),
    (8.10, 8.85, 825, 360, 180, [(255, 225, 110), (255, 160, 175), (255, 250, 240)], 330, 110, 1.95, 2.9, "ring"),
    # Big low-sky amber chrysanthemum
    (9.35, 10.15, 350, 520, 200, [(95, 198, 255), (190, 238, 255), (80, 145, 255)], 385, 138, 1.85, 3.2, "willow"),
    (9.80, 10.60, 745, 490, 200, [(255, 190, 150), (255, 130, 205), (255, 246, 235)], 385, 138, 1.85, 3.2, "peony"),
    # GRAND FINALE CASCADE (11.2 - 17.5s — Sky completely alive!)
    (11.15, 11.95, 540, 290, 280, [(125, 232, 255), (230, 252, 255), (75, 188, 255)], 540, 165, 1.68, 3.9, "willow"),
    (11.80, 12.60, 210, 440, 190, [(255, 210, 105), (185, 165, 255), (255, 248, 235)], 370, 132, 1.90, 3.1, "peony"),
    (12.20, 13.00, 875, 420, 190, [(145, 195, 255), (245, 185, 255), (245, 252, 255)], 370, 132, 1.90, 3.1, "peony"),
    (13.45, 14.30, 540, 340, 260, [(115, 224, 255), (170, 185, 255), (225, 250, 255)], 520, 158, 1.72, 3.7, "willow"),
    # Twin closing crown bursts flanking the title!
    (15.20, 16.05, 245, 370, 210, [(125, 222, 255), (210, 248, 255), (90, 172, 255)], 390, 148, 1.78, 3.5, "willow"),
    (15.65, 16.50, 835, 360, 210, [(140, 215, 255), (195, 175, 255), (245, 252, 255)], 390, 148, 1.78, 3.5, "willow"),
]

FW_PACKED = []
for fw in FW_EVENTS:
    t0, tb, bx, by, n, pals, rad, grav, drag, life, style = fw
    if style == "ring":
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + RNG.normal(0, 0.025, n)
        dx = np.cos(ang)
        dy = np.sin(ang) * 0.92
        sp = rad * drag * RNG.uniform(0.88, 1.06, n)
        # Add inner gold ring!
        ang2 = np.linspace(0, 2 * np.pi, n // 2, endpoint=False)
        dx = np.concatenate([dx, np.cos(ang2) * 0.55])
        dy = np.concatenate([dy, np.sin(ang2) * 0.50])
        sp = np.concatenate([sp, rad * drag * RNG.uniform(0.85, 1.0, n // 2)])
        n = len(dx)
    else:
        # Radial disk projection of 3D sphere so it looks HUGE & volumetric!
        ang = RNG.uniform(0, 2 * np.pi, n)
        if style == "willow":
            mag = np.sqrt(RNG.uniform(0.08, 1.0, n)) ** 0.72
        else:
            mag = np.sqrt(RNG.uniform(0.28, 1.0, n))
        dx = np.cos(ang) * mag
        dy = np.sin(ang) * mag
        sp = rad * drag * RNG.uniform(0.82, 1.08, n)

    pal_arr = np.array(pals, dtype=np.float32)
    cols = pal_arr[RNG.integers(0, len(pal_arr), n)]
    lf = life * RNG.uniform(0.75, 1.06, n)
    thick = RNG.choice([2, 2, 3, 3], n)
    FW_PACKED.append((fw, dx, dy, sp, cols, lf, thick))


# ---------------------------------------------------------
# 5. CRISP EDITORIAL TYPOGRAPHY PLATES (Zero Kerning Bugs!)
# ---------------------------------------------------------
def make_plate(lines, y_center, divider=True, lw=110):
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    fg = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ds, dg, df = ImageDraw.Draw(shadow), ImageDraw.Draw(glow), ImageDraw.Draw(fg)
    cx = W / 2.0

    for item in lines:
        font = ImageFont.truetype(item["font"], item["size"])
        txt = item["text"]
        dy = item["dy"]
        tracking = item.get("tracking", 0)
        color = item["color"]
        if tracking > 0:
            ws = []
            for ch in txt:
                b = df.textbbox((0, 0), ch, font=font)
                ws.append(max(b[2] - b[0], font.size * 0.30 if ch == " " else 0))
            tw = sum(ws) + tracking * (len(txt) - 1)
            x = cx - tw / 2.0
            sb = df.textbbox((0, 0), "Ag", font=font)
            y = y_center + dy - (sb[3] - sb[1]) / 2.0 - sb[1]
            for ch, w_c in zip(txt, ws):
                ds.text((x, y + 4), ch, font=font, fill=(0, 0, 0, 225))
                if item.get("glow", False):
                    dg.text((x, y), ch, font=font, fill=(255, 208, 120, 165))
                df.text((x, y), ch, font=font, fill=color)
                x += w_c + tracking
        else:
            b = df.textbbox((0, 0), txt, font=font)
            x = cx - (b[2] - b[0]) / 2.0 - b[0]
            y = y_center + dy - (b[3] - b[1]) / 2.0 - b[1]
            ds.text((x, y + 4), txt, font=font, fill=(0, 0, 0, 225))
            if item.get("glow", False):
                dg.text((x, y), txt, font=font, fill=(255, 208, 120, 175))
            df.text((x, y), txt, font=font, fill=color)

    if divider:
        ly = y_center + 2
        ds.line([(cx - lw, ly + 3), (cx + lw, ly + 3)], fill=(0, 0, 0, 160), width=2)
        df.line([(cx - lw, ly), (cx + lw, ly)], fill=(250, 214, 140, 210), width=2)
        df.polygon([(cx, ly - 5), (cx + 5, ly), (cx, ly + 5), (cx - 5, ly)], fill=(255, 238, 190, 240))

    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=10))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=18))
    out = Image.alpha_composite(shadow, glow)
    out = Image.alpha_composite(out, fg)
    arr = np.array(out, dtype=np.float32)
    return arr[:, :, :3][:, :, ::-1], arr[:, :, 3:4] / 255.0


print("Rendering typography plates...")
CD_PLATES = {}
for num, txt in [(3, "3"), (2, "2"), (1, "1")]:
    CD_PLATES[num] = make_plate(
        [{"text": txt, "font": F_GEORGIA_B, "size": 124, "tracking": 0, "dy": 0, "color": (255, 242, 205, 255), "glow": True}],
        y_center=510,
        divider=False,
    )

INTRO_BGR, INTRO_A = make_plate(
    [
        {"text": "GOODBYE 2026", "font": F_GARA, "size": 36, "tracking": 10, "dy": -40, "color": (255, 244, 222, 245)},
        {"text": "Make one last wish", "font": F_GARA_I, "size": 52, "tracking": 0, "dy": 42, "color": (252, 210, 128, 252), "glow": True},
    ],
    y_center=1090,
)

OUTRO_BGR, OUTRO_A = make_plate(
    [
        {"text": "HAPPY NEW YEAR", "font": F_GARA, "size": 46, "tracking": 10, "dy": -46, "color": (255, 248, 232, 255), "glow": True},
        {"text": "May every dream find its light", "font": F_GARA_I, "size": 52, "tracking": 0, "dy": 44, "color": (252, 210, 128, 255), "glow": True},
    ],
    y_center=1085,
)

# ---------------------------------------------------------
# 6. SYNCED DYNAMIC AUDIO (Pad + Countdown + Drop + 14 Booms!)
# ---------------------------------------------------------
AUDIO_WAV = os.path.join(OUT_DIR, "newyear_2027_v2_audio.wav")
print("Synthesizing energetic New Year soundtrack...")
SR = 44100
ta = np.linspace(0, DURATION, int(SR * DURATION), endpoint=False, dtype=np.float32)
L = np.zeros_like(ta)
R = np.zeros_like(ta)

chords = [
    (0.0, 4.5, [146.83, 220.00, 261.63, 329.63]),
    (4.5, 9.0, [174.61, 220.00, 261.63, 349.23]),
    (9.0, 13.5, [130.81, 196.00, 261.63, 329.63]),
    (13.5, 17.5, [174.61, 220.00, 293.66, 392.00]),
    (17.5, 21.0, [174.61, 261.63, 329.63, 440.00]),
]
for c0, c1, freqs in chords:
    env = smoothstep(c0, c0 + 0.7, ta) * (1.0 - smoothstep(c1 - 0.8, c1, ta))
    for k, f in enumerate(freqs):
        sig = 0.032 * (np.sin(2 * np.pi * f * ta) + 0.35 * np.sin(2 * np.pi * f * 1.002 * ta + 0.5))
        L += sig * env * (0.95 if k % 2 == 0 else 0.78)
        R += sig * env * (0.78 if k % 2 == 0 else 0.95)

# Dramatic 3-2-1 countdown ticks (1.5s, 2.5s, 3.5s)
for tp, f_hi in [(1.5, 659.25), (2.5, 783.99), (3.5, 987.77)]:
    dt = ta - tp
    m = (dt >= 0) & (dt < 0.8)
    d = dt[m]
    sub = np.exp(-d * 7.5) * np.sin(2 * np.pi * 64.0 * d) * 0.24
    bell = np.exp(-d * 5.0) * np.sin(2 * np.pi * f_hi * d) * 0.11
    L[m] += sub + bell
    R[m] += sub + bell * 0.92

# HUGE midnight drop chord chime @ 4.50s!
for k, f in enumerate([261.63, 523.25, 659.25, 783.99, 1046.50, 1318.51]):
    dt = ta - (4.48 + k * 0.04)
    m = (dt >= 0) & (dt < 3.6)
    d = dt[m]
    ch = np.exp(-d * 1.35) * (np.sin(2 * np.pi * f * d) + 0.25 * np.sin(2 * np.pi * f * 2.0 * d)) * 0.085
    L[m] += ch * (1.0 if k % 2 == 0 else 0.75)
    R[m] += ch * (0.75 if k % 2 == 0 else 1.0)

# Synced stereo firework booms + crackles for ALL 14 bursts!
for fw in FW_EVENTS:
    t0, tb, bx, by, n, pals, rad, grav, drag, life, style = fw
    pan = float(np.clip(((bx - 540.0) / 540.0) * 0.65, -0.65, 0.65))
    vol = 1.05 if rad >= 480 else 0.78
    dt = ta - tb
    m = (dt >= 0) & (dt < 1.55)
    d = dt[m]
    noise = RNG.normal(0, 1, len(d)).astype(np.float32)
    boom = (np.sin(2 * np.pi * (62.0 * np.exp(-d * 1.6)) * d) * 0.21 + noise * 0.065) * np.exp(-d * 3.6)
    cm = (dt >= 0.08) & (dt < 2.2)
    dc = dt[cm]
    cg = (RNG.random(len(dc)) > 0.96).astype(np.float32)
    cr = RNG.normal(0, 1, len(dc)).astype(np.float32) * cg * np.exp(-dc * 1.5) * 0.16
    L[m] += boom * vol * (1.0 - max(0, pan))
    R[m] += boom * vol * (1.0 + min(0, pan))
    L[cm] += cr * vol * (1.0 - max(0, pan) * 0.7)
    R[cm] += cr * vol * (1.0 + min(0, pan) * 0.7)

env_m = smoothstep(0.0, 0.45, ta) * (1.0 - smoothstep(19.0, 21.0, ta))
L = np.tanh(L * env_m * 1.38) * 0.90
R = np.tanh(R * env_m * 1.38) * 0.90
pcm = (np.clip(np.stack([L, R], axis=1), -1.0, 1.0) * 32767.0).astype(np.int16)
with wave.open(AUDIO_WAV, "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(SR)
    wf.writeframes(pcm.tobytes())

# ---------------------------------------------------------
# 7. RENDER 630 FRAMES STRAIGHT TO FFMPEG
# ---------------------------------------------------------
OUT_MP4 = os.path.join(OUT_DIR, "Happy_New_Year_2027_V2_9x16.mp4")
cmd = [
    "ffmpeg", "-y",
    "-f", "rawvideo", "-vcodec", "rawvideo",
    "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(FPS), "-i", "-",
    "-i", AUDIO_WAV,
    "-c:v", "libx264", "-preset", "faster", "-crf", "17", "-pix_fmt", "yuv420p",
    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest",
    OUT_MP4,
]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

wy_i = np.arange(H - HORIZON_Y, dtype=np.float32)[:, None]
wx_i = np.arange(W, dtype=np.float32)[None, :]
src_y = np.broadcast_to(np.clip(HORIZON_Y - 1 - wy_i * 1.05, 0, HORIZON_Y - 1), (H - HORIZON_Y, W)).copy().astype(np.float32)
w_fade = (np.exp(-wy_i / 430.0) * 0.62 + 0.08)[:, :, None]
w_tint = np.array([20.0, 11.0, 6.0], dtype=np.float32)[None, None, :]

# Pre-build subtle drifting aurora wave grid (1/4 res)
aw, ah = W // 4, HORIZON_Y // 4
ay = np.linspace(0, 1, ah, dtype=np.float32)[:, None]
ax = np.linspace(0, 1, aw, dtype=np.float32)[None, :]

QA_TS = [1.6, 3.6, 4.65, 5.65, 7.3, 10.3, 12.4, 16.4]
QA_MAP = {int(round(t * FPS)): t for t in QA_TS}
qa_imgs = []


def draw_dots_fast(canvas, xs, ys, cols, szs, alphas):
    h, w, _ = canvas.shape
    m = (xs >= 1) & (xs < w - 1) & (ys >= 1) & (ys < h - 1) & (alphas > 0.02)
    if not np.any(m):
        return
    xi = xs[m].astype(np.int32)
    yi = ys[m].astype(np.int32)
    c = cols[m] * alphas[m, None]
    np.add.at(canvas, (yi, xi), c)
    m2 = szs[m] >= 2
    if np.any(m2):
        x2, y2, c2 = xi[m2], yi[m2], c[m2] * 0.65
        for ox, oy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            np.add.at(canvas, (np.clip(y2 + oy, 0, h - 1), np.clip(x2 + ox, 0, w - 1)), c2)
    m3 = szs[m] >= 3
    if np.any(m3):
        x3, y3, c3 = xi[m3], yi[m3], c[m3] * 0.42
        for ox, oy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            np.add.at(canvas, (np.clip(y3 + oy, 0, h - 1), np.clip(x3 + ox, 0, w - 1)), c3)


for fi in range(N_FRAMES):
    t = fi / float(FPS)
    sky = SKY_BASE.copy()

    # Subtle animated teal/rose aurora ribbon across upper cosmos
    band_y = 0.28 + 0.06 * np.sin(ax * 6.5 + t * 0.45) + 0.03 * np.cos(ax * 11.0 - t * 0.35)
    aur = np.exp(-((ay - band_y) / 0.11) ** 2) * (0.55 + 0.45 * np.sin(ax * 8.0 + t * 0.55))
    aur_rgb = np.zeros((ah, aw, 3), dtype=np.float32)
    aur_rgb[:, :, 0] = aur * 42.0  # B (cool teal-cyan)
    aur_rgb[:, :, 1] = aur * 36.0  # G
    aur_rgb[:, :, 2] = aur * 24.0  # R (subtle rose warmth)
    sky += cv2.resize(aur_rgb, (W, HORIZON_Y), interpolation=cv2.INTER_LINEAR)

    # Stars
    tw = 0.55 + 0.45 * np.sin(t * star_fr + star_ph)
    sb = star_br * tw
    s_col = np.stack([sb * 1.0, sb * 0.96, sb * 0.92], axis=1)
    draw_dots_fast(sky, star_x.astype(np.float32), star_y.astype(np.float32), s_col, star_r, np.ones(N_STARS, np.float32))

    # Shooting stars
    for st0, x0, y0, vx, vy in [(0.9, 60, 140, 680, 230), (6.5, 990, 210, -640, 220), (14.2, 80, 180, 710, 240)]:
        ds = t - st0
        if 0 <= ds <= 0.72:
            hx, hy = x0 + vx * ds, y0 + vy * ds
            a_s = math.sin(ds / 0.72 * math.pi)
            cv2.line(sky, (int(hx - vx * 0.19), int(hy - vy * 0.19)), (int(hx), int(hy)), (235 * a_s, 242 * a_s, 255 * a_s), 3, cv2.LINE_AA)
            cv2.circle(sky, (int(hx), int(hy)), 4, (255 * a_s, 252 * a_s, 255 * a_s), -1, cv2.LINE_AA)

    # 1. MASSIVE LONG-EXPOSURE FIREWORKS (drawn on clean additive layer!)
    fw_layer = np.zeros_like(sky)
    for fw, dx, dy, sp, cols, lf, thick in FW_PACKED:
        t0, tb, bx, by, n, pals, rad, grav, drag, life, style = fw
        if t0 <= t < tb:
            u = ease_out_cubic((t - t0) / (tb - t0))
            ry = (HORIZON_Y - 12) * (1.0 - u) + by * u
            cv2.line(fw_layer, (int(bx), int(min(HORIZON_Y - 1, ry + 75))), (int(bx), int(ry)), (120, 200, 255), 3, cv2.LINE_AA)
            cv2.circle(fw_layer, (int(bx), int(ry)), 5, (235, 250, 255), -1, cv2.LINE_AA)
        elif tb <= t <= tb + life + 0.15:
            dt = t - tb
            # Soft initial burst flash right at burst center!
            if dt < 0.28:
                fl = float((1.0 - dt / 0.28) ** 2.2)
                cv2.circle(fw_layer, (int(bx), int(by)), int(30 + dt * 260), (200.0 * fl, 232.0 * fl, 255.0 * fl), -1, cv2.LINE_AA)
            # Current & tail positions for silky long-exposure streaks!
            dt_prev = max(0.0, dt - (0.14 if style == "willow" else 0.085))
            d1 = (1.0 - np.exp(-drag * dt)) / drag
            d0 = (1.0 - np.exp(-drag * dt_prev)) / drag
            x1 = bx + dx * sp * d1
            y1 = by + dy * sp * d1 + 0.5 * grav * dt * dt
            x0 = bx + dx * sp * d0
            y0 = by + dy * sp * d0 + 0.5 * grav * dt_prev * dt_prev
            fade = np.clip(1.0 - dt / lf, 0.0, 1.0) ** 1.35
            n_pts = len(dx)
            twk = 0.78 + 0.22 * np.sin(dt * 26.0 + np.arange(n_pts))
            fa = fade * twk
            # Fast integer line draw across all sparks
            for j in range(n_pts):
                aj = float(fa[j])
                if aj <= 0.04:
                    continue
                px1, py1 = int(x1[j]), int(y1[j])
                if py1 < -20 or py1 >= HORIZON_Y + 4 or px1 < -20 or px1 >= W + 20:
                    continue
                col = (float(cols[j, 0]) * aj, float(cols[j, 1]) * aj, float(cols[j, 2]) * aj)
                cv2.line(fw_layer, (int(x0[j]), int(y0[j])), (px1, py1), col, int(thick[j]), cv2.LINE_AA)
                if dt < 1.3:
                    cv2.circle(fw_layer, (px1, py1), 2, (min(255, col[0] * 1.4), min(255, col[1] * 1.4), min(255, col[2] * 1.4)), -1, cv2.LINE_AA)

    # Lake shoreline sparkle fountains during finale (10.5 -> 17.5s)
    if 10.5 <= t <= 17.8:
        f_env = float(smoothstep(10.5, 11.2, t) * (1.0 - smoothstep(16.8, 17.8, t)))
        for fx_base in (140, 940):
            for k in range(28):
                ang_f = -math.pi * 0.5 + math.sin(k * 2.3 + t * 9.0) * 0.34
                age = (t * 2.1 + k * 0.17) % 1.0
                spd_f = 220 + (k % 5) * 45
                px = fx_base + math.cos(ang_f) * spd_f * age * 0.65
                py = HORIZON_Y - 12 + math.sin(ang_f) * spd_f * age + 135 * age * age
                a_f = (1.0 - age) * f_env
                if 0 <= py < HORIZON_Y:
                    cv2.circle(fw_layer, (int(px), int(py)), 2, (125 * a_f, 222 * a_f, 255 * a_f), -1, cv2.LINE_AA)

    sky += fw_layer

    # Distant mountain silhouette & twinkling shoreline city lights
    sky[MOUNTAIN_MASK] *= 0.22
    for j in range(N_CITY):
        cb = 0.55 + 0.45 * math.sin(t * 2.5 + city_phase[j])
        cc = (float(city_col[j, 0]) * cb, float(city_col[j, 1]) * cb, float(city_col[j, 2]) * cb)
        cv2.circle(sky, (int(city_x[j]), int(city_y[j])), int(city_r[j]), cc, -1, cv2.LINE_AA)

    # Large warm floating sky lanterns rising across the night!
    lan_layer = np.zeros_like(sky)
    for j in range(N_LAN):
        ly = (lan_y0[j] - lan_vy[j] * t) % (HORIZON_Y - 60) + 20
        lx = lan_x0[j] + math.sin(t * 0.7 + lan_ph[j]) * lan_sw[j]
        flk = 0.80 + 0.20 * math.sin(t * 6.5 + lan_ph[j])
        sr = int(lan_sz[j])
        cv2.circle(lan_layer, (int(lx), int(ly)), sr * 2, (25 * flk, 75 * flk, 145 * flk), -1, cv2.LINE_AA)
        cv2.ellipse(lan_layer, (int(lx), int(ly)), (sr, int(sr * 1.25)), 0, 0, 360, (70 * flk, 175 * flk, 255 * flk), -1, cv2.LINE_AA)
        cv2.circle(lan_layer, (int(lx), int(ly + sr * 0.25)), max(1, sr // 2), (185 * flk, 240 * flk, 255 * flk), -1, cv2.LINE_AA)
    sky += lan_layer

    # 2. Twin Golden Comet Ribbons orbiting around "2026" during intro (0.0 -> 4.6s)
    if t < 4.9:
        ca = float(smoothstep(0.0, 0.5, t) * (1.0 - smoothstep(4.2, 4.9, t)))
        for sgn, ph_o in [(1.0, 0.0), (-1.0, math.pi)]:
            for k in range(36):
                tk = t - k * 0.022
                ang = tk * 3.1 * sgn + ph_o
                cx_k = W * 0.5 + math.cos(ang) * (410 - tk * 26)
                cy_k = 835 + math.sin(ang) * 145
                fk = (1.0 - k / 36.0) * ca
                cv2.circle(sky, (int(cx_k), int(cy_k)), max(1, int(6 - k * 0.14)), (130 * fk, 224 * fk, 255 * fk), -1, cv2.LINE_AA)

    # 3. 3D Particle "2026" -> Exploding Embers -> "2027"
    mt = float(smoothstep(3.55, 4.60, t))
    em = float(ease_in_out_cubic(mt))
    arc = math.sin(mt * math.pi)
    bw = np.where(is_last, 1.0, 0.30).astype(np.float32)

    pts = p_2026 * (1.0 - em) + p_2027 * em
    pts = pts + swirl_dir * (swirl_amp * arc * bw)[:, None]
    pts[:, 1] += np.sin(t * 1.6 + t_phase) * (2.5 + 8.0 * arc)

    # Smooth subtle 3D yaw + zoom pulse on midnight drop!
    yaw = math.sin(t * 0.45) * 0.11
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    px_r = pts[:, 0] * c_y - pts[:, 2] * s_y
    pz_r = pts[:, 0] * s_y + pts[:, 2] * c_y

    drop_punch = math.exp(-((t - 4.52) ** 2) / 0.16) * 110.0
    fov = 880.0
    rz = pz_r + 920.0 - drop_punch
    scale = fov / np.maximum(rz, 120.0)
    tsx = W * 0.5 + px_r * scale
    tsy = 830.0 + pts[:, 1] * scale

    tw_t = 0.72 + 0.28 * np.sin(t * t_freq + t_phase)
    flash = math.exp(-((t - 4.52) ** 2) / 0.12) * 1.25
    alpha_t = smoothstep(0.0, 0.7, t) * (tw_t + flash)
    draw_dots_fast(sky, tsx, tsy, text_cols, t_sz, alpha_t)

    # Giant expanding supernova shockwave ring at midnight (4.50s -> 5.75s)
    if 4.48 <= t <= 5.82:
        dt_r = t - 4.48
        rad_r = int(40 + float(ease_out_cubic(dt_r / 1.35)) * 690)
        ra = float(max(0.0, 1.0 - dt_r / 1.35) ** 1.7)
        if ra > 0.01:
            cv2.circle(sky, (W // 2, 830), rad_r, (140.0 * ra, 224.0 * ra, 255.0 * ra), 8, cv2.LINE_AA)
            cv2.circle(sky, (W // 2, 830), max(10, rad_r - 28), (220.0 * ra, 245.0 * ra, 255.0 * ra), 3, cv2.LINE_AA)

    # 4. STRONG Multi-Tier HDR Additive Bloom (Makes fireworks & 2027 truly BLAZE!)
    bright = np.clip(sky - 40.0, 0.0, 255.0)
    b1 = cv2.resize(bright, (W // 4, HORIZON_Y // 4), interpolation=cv2.INTER_AREA)
    b1 = cv2.GaussianBlur(b1, (0, 0), sigmaX=7.0)
    b1 = cv2.resize(b1, (W, HORIZON_Y), interpolation=cv2.INTER_LINEAR)

    b2 = cv2.resize(bright, (W // 8, HORIZON_Y // 8), interpolation=cv2.INTER_AREA)
    b2 = cv2.GaussianBlur(b2, (0, 0), sigmaX=11.0)
    b2 = cv2.resize(b2, (W, HORIZON_Y), interpolation=cv2.INTER_LINEAR)

    sky_glow = np.clip(sky + b1 * 0.85 + b2 * 0.62, 0.0, 255.0)

    # 5. Rippled Glass Lake Reflection
    wx_shift = np.sin(wy_i * 0.09 + t * 2.8) * (3.0 + wy_i * 0.018) + np.sin(wy_i * 0.22 - t * 1.9) * 1.8
    map_x = np.clip(wx_i + wx_shift, 0, W - 1).astype(np.float32)
    water = cv2.remap(sky_glow, map_x, src_y, interpolation=cv2.INTER_LINEAR)
    water = np.clip(water * w_fade + w_tint, 0.0, 255.0)
    # Crisp glowing horizon seam
    hl = np.exp(-(wy_i / 14.0) ** 2) * 44.0
    water[:, :, 0] += hl * 0.65
    water[:, :, 1] += hl * 0.88
    water[:, :, 2] += hl * 1.18

    frame = np.vstack([sky_glow, water])

    # 6. Crisp Typography Overlays (Slice-blended!)
    # Countdown 3, 2, 1 @ 1.5s, 2.5s, 3.5s
    for num, t_start in [(3, 1.45), (2, 2.45), (1, 3.45)]:
        if t_start <= t <= t_start + 0.92:
            a_cd = float(smoothstep(t_start, t_start + 0.14, t) * (1.0 - smoothstep(t_start + 0.55, t_start + 0.92, t)))
            cbgr, ca_ = CD_PLATES[num]
            y0, y1 = 420, 600
            m = ca_[y0:y1] * a_cd
            frame[y0:y1] = frame[y0:y1] * (1.0 - m) + cbgr[y0:y1] * m

    # Intro whisper (0.2 -> 3.4s)
    a_in = float(smoothstep(0.2, 0.8, t) * (1.0 - smoothstep(2.75, 3.4, t)))
    if a_in > 0.01:
        y0, y1 = 960, 1230
        m = INTRO_A[y0:y1] * a_in
        frame[y0:y1] = frame[y0:y1] * (1.0 - m) + INTRO_BGR[y0:y1] * m

    # Happy New Year 2027 (12.8 -> 20.6s) — ZERO water overlap!
    a_out = float(smoothstep(12.8, 13.85, t) * (1.0 - smoothstep(19.8, 20.85, t)))
    if a_out > 0.01:
        y0, y1 = 955, 1225
        m = OUTRO_A[y0:y1] * a_out
        frame[y0:y1] = frame[y0:y1] * (1.0 - m) + OUTRO_BGR[y0:y1] * m

    env_f = float(smoothstep(0.0, 0.4, t) * (1.0 - smoothstep(20.0, 21.0, t)))
    u8 = np.clip(frame * env_f, 0, 255).astype(np.uint8)

    if fi in QA_MAP:
        sm = cv2.resize(u8, (270, 480), interpolation=cv2.INTER_AREA)
        lbl = f"{QA_MAP[fi]:.1f}s"
        cv2.putText(sm, lbl, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(sm, lbl, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 232, 175), 2, cv2.LINE_AA)
        qa_imgs.append(sm)

    proc.stdin.write(u8.tobytes())
    if fi % 90 == 0 or fi == N_FRAMES - 1:
        print(f"V2 frame {fi + 1}/{N_FRAMES} ({t:.1f}s)")

proc.stdin.close()
ret = proc.wait()
if ret != 0:
    raise SystemExit(f"FFmpeg error {ret}")

sheet = np.vstack([np.hstack(qa_imgs[:4]), np.hstack(qa_imgs[4:8])])
sp_path = os.path.join(OUT_DIR, "qa_contact_sheet_v2.png")
cv2.imwrite(sp_path, sheet)
sz_mb = os.path.getsize(OUT_MP4) / (1024 * 1024)
print(f"SUCCESS V2: {OUT_MP4} ({sz_mb:.2f} MB)")
print(f"QA SHEET V2: {sp_path}")
