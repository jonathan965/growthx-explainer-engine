#!/usr/bin/env python3
"""GROWTHx Long-Form 2D Explainer Renderer (1920x1080, 24 fps, Colab-ready).

Supports:
- Darkened, blurred HD photo backgrounds with vignette + smooth Ken Burns motion
- Subtle cinematic film grain (2-4%) unifying HD photos and 2D stickman art
- 6 reusable scene blocks:
    1. character_headline  (character left/right + eyebrow + bold headline + accent word)
    2. comparison          (A vs B split cards with sequential bullet reveals)
    3. diagram             (step-by-step boxes + arrows revealing sequentially)
    4. chapter_card        (numbered chapter/section opener)
    5. story_stat          (HD photo + giant stat/phrase + small reacting character in corner)
    6. cta_comment         (closing comment-trigger card)
- Phrase-anchored timing ("start": "say:...") via audio/words.json or explicit seconds
- Automatic lightweight SFX mixing (pop / whoosh / thud) + voice + optional background music
- Fast --stills QA mode generating a contact sheet in seconds
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# Palette matching GROWTHx Climber character (orange beanie + cobalt hoodie)
PALETTE = {
    "text": (248, 250, 252),        # #F8FAFC cream-white
    "muted": (186, 198, 218),       # #BAC6DA soft slate
    "orange": (249, 115, 22),       # #F97316 beanie orange
    "yellow": (250, 204, 21),       # #FACC15 highlight gold
    "blue": (59, 130, 246),         # #3B82F6 hoodie cobalt
    "red": (239, 68, 68),           # #EF4444 alert coral
    "green": (34, 197, 94),         # #22C55E success
    "card_bg": (15, 23, 42, 218),   # #0F172A translucent dark navy
    "card_border": (148, 163, 184, 72),
    "dark_bg": (12, 17, 29),
}


def hex_or_name(val, default="orange"):
    if not val:
        return PALETTE[default]
    if val in PALETTE:
        return PALETTE[val]
    if isinstance(val, str) and val.startswith("#") and len(val) == 7:
        return tuple(int(val[i : i + 2], 16) for i in (1, 3, 5))
    return PALETTE[default]


def find_font(bold=True):
    candidates = (
        [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


FONT_BOLD_PATH = find_font(True)
FONT_REG_PATH = find_font(False)
_FONT_CACHE = {}


def get_font(size: int, bold: bool = True):
    key = (size, bold)
    if key not in _FONT_CACHE:
        path = FONT_BOLD_PATH if bold else FONT_REG_PATH
        _FONT_CACHE[key] = ImageFont.truetype(path, size) if path else ImageFont.load_default()
    return _FONT_CACHE[key]


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def ease_out_back(x: float, overshoot: float = 1.45) -> float:
    x = max(0.0, min(1.0, x))
    c3 = overshoot + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + overshoot * ((x - 1.0) ** 2)


def resolve_say_time(expr, words):
    if isinstance(expr, (int, float)):
        return float(expr)
    if not isinstance(expr, str):
        return 0.0
    if not expr.startswith("say:"):
        return float(expr)
    phrase = expr[4:].strip().lower()
    tokens = [re.sub(r"[^a-z0-9']", "", w) for w in phrase.split() if w.strip()]
    tokens = [t for t in tokens if t]
    if not tokens or not words:
        return 0.0
    norm_words = [re.sub(r"[^a-z0-9']", "", str(w.get("w", "")).lower()) for w in words]
    for i in range(len(norm_words) - len(tokens) + 1):
        if norm_words[i : i + len(tokens)] == tokens:
            return float(words[i]["t0"])
    # Fallback: partial match on first token
    for i, nw in enumerate(norm_words):
        if nw == tokens[0]:
            return float(words[i]["t0"])
    return 0.0


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int):
    lines = []
    for para in str(text).split("\n"):
        words = para.split(" ")
        cur = ""
        for w in words:
            test = f"{cur} {w}".strip()
            bbox = draw.textbbox((0, 0), test, font=font)
            if bbox[2] - bbox[0] <= max_w or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
    return lines


def draw_highlighted_lines(draw, lines, x, y, font, base_color, accent_word, accent_color, line_h, align="left", box_w=0):
    accent_low = (accent_word or "").strip().lower()
    for idx, line in enumerate(lines):
        ly = y + idx * line_h
        bbox = draw.textbbox((0, 0), line, font=font)
        lw = bbox[2] - bbox[0]
        lx = x
        if align == "center" and box_w:
            lx = x + (box_w - lw) // 2
        elif align == "right" and box_w:
            lx = x + box_w - lw

        if not accent_low or accent_low not in line.lower():
            draw.text((lx + 3, ly + 4), line, font=font, fill=(0, 0, 0, 150))
            draw.text((lx, ly), line, font=font, fill=base_color)
            continue

        # Render word by word so accent phrase gets highlighted cleanly
        cursor = lx
        parts = re.split(f"({re.escape(accent_word)})", line, flags=re.IGNORECASE)
        for part in parts:
            if not part:
                continue
            col = accent_color if part.lower() == accent_low else base_color
            draw.text((cursor + 3, ly + 4), part, font=font, fill=(0, 0, 0, 150))
            draw.text((cursor, ly), part, font=font, fill=col)
            pb = draw.textbbox((0, 0), part, font=font)
            cursor += pb[2] - pb[0]


def make_vignette_mask(w: int, h: int, strength: float = 0.58) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - w / 2.0) / (w / 2.0)) ** 2 + ((yy - h / 2.0) / (h / 2.0)) ** 2)
    vig = np.clip(1.0 - strength * (dist ** 1.65), 0.22, 1.0)
    return vig[:, :, None]


def make_grain_tile(w: int, h: int, strength: float = 0.03) -> np.ndarray:
    """Precomputed subtle monochrome film grain (2-4%) for fast per-frame shifting."""
    rng = np.random.default_rng(12345)
    amp = 255.0 * strength
    noise = rng.normal(0.0, amp, (h, w, 1)).astype(np.float32)
    return noise


class LongStudioRenderer:
    def __init__(self, spec: dict, base_dir: Path, project_root: Path):
        self.spec = spec
        self.base_dir = base_dir
        self.root = project_root
        self.W = int(spec.get("width", 1920))
        self.H = int(spec.get("height", 1080))
        self.fps = int(spec.get("fps", 24))
        self.grain_strength = float(spec.get("grain", 0.03))  # 3% subtle film grain

        self.vig = make_vignette_mask(self.W, self.H, strength=0.58)
        self.grain_tile = make_grain_tile(self.W, self.H, strength=self.grain_strength)

        self.char_cache = {}
        self.bg_cache = {}

        # Load words.json if present
        words_path = spec.get("audio", {}).get("words")
        self.words = []
        if words_path:
            wp = self.resolve_path(words_path)
            if wp.exists():
                self.words = json.loads(wp.read_text()).get("words", [])

        # Resolve scene timings
        self.scenes = []
        raw_scenes = spec.get("scenes", [])
        for idx, sc in enumerate(raw_scenes):
            sc_copy = dict(sc)
            sc_copy["_start"] = resolve_say_time(sc.get("start", 0.0), self.words)
            self.scenes.append(sc_copy)

        total_dur = float(spec.get("duration", 0.0))
        if total_dur <= 0 and self.words:
            total_dur = float(self.words[-1]["t1"]) + 1.0
        if total_dur <= 0 and self.scenes:
            total_dur = self.scenes[-1]["_start"] + 4.0
        self.duration = total_dur

        for idx, sc in enumerate(self.scenes):
            if "end" in sc:
                sc["_end"] = resolve_say_time(sc["end"], self.words)
            elif idx + 1 < len(self.scenes):
                sc["_end"] = self.scenes[idx + 1]["_start"]
            else:
                sc["_end"] = self.duration
            sc["_dur"] = max(0.2, sc["_end"] - sc["_start"])

        self.check_pacing()

    def resolve_path(self, rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute():
            return p
        if (self.base_dir / p).exists():
            return self.base_dir / p
        return self.root / p

    def check_pacing(self):
        warnings = []
        for idx, sc in enumerate(self.scenes):
            st, dur = sc["_start"], sc["_dur"]
            if st < 30.0 and dur > 3.5:
                warnings.append(f"  [Hook pacing] Scene {idx} ({sc.get('type')}) at {st:.1f}s lasts {dur:.1f}s (> 3.5s target in first 30s)")
            elif st >= 30.0 and dur > 7.0:
                warnings.append(f"  [Body pacing] Scene {idx} ({sc.get('type')}) at {st:.1f}s lasts {dur:.1f}s (> 7.0s target)")
        if warnings:
            print("[Pacing QA Warnings]\n" + "\n".join(warnings))
        else:
            print(f"[Pacing QA] OK — {len(self.scenes)} scenes over {self.duration:.2f}s (hook <=3.5s, body <=7s).")

    def load_character(self, pose_name: str) -> Image.Image:
        if not pose_name:
            pose_name = "explaining"
        if pose_name not in self.char_cache:
            p = self.root / "assets" / "character" / f"{pose_name}.png"
            if not p.exists():
                # Graceful fallback to explaining.png while remaining poses are added
                p = self.root / "assets" / "character" / "explaining.png"
            im = Image.open(p).convert("RGBA")
            self.char_cache[pose_name] = im
        return self.char_cache[pose_name]

    def load_bg_overscan(self, bg_rel: str, blur: int = 8, darken: float = 0.38) -> Image.Image:
        key = (bg_rel, blur, darken)
        if key not in self.bg_cache:
            # 10% overscan for silky Ken Burns zoom/pan without re-blurring per frame
            ow, oh = int(self.W * 1.12), int(self.H * 1.12)
            if bg_rel:
                p = self.resolve_path(bg_rel)
                if p.exists():
                    im = Image.open(p).convert("RGB")
                else:
                    im = self._procedural_bg(ow, oh)
            else:
                im = self._procedural_bg(ow, oh)
            # Aspect-fill crop
            src_ratio = im.width / im.height
            dst_ratio = ow / oh
            if src_ratio > dst_ratio:
                nw = int(im.height * dst_ratio)
                x0 = (im.width - nw) // 2
                im = im.crop((x0, 0, x0 + nw, im.height))
            else:
                nh = int(im.width / dst_ratio)
                y0 = (im.height - nh) // 2
                im = im.crop((0, y0, im.width, y0 + nh))
            im = im.resize((ow, oh), Image.LANCZOS)
            if blur > 0:
                im = im.filter(ImageFilter.GaussianBlur(radius=blur))
            arr = np.array(im, dtype=np.float32) * darken
            # Subtle cool-navy cinematic color grade
            arr[:, :, 0] *= 0.88
            arr[:, :, 1] *= 0.94
            arr[:, :, 2] = np.clip(arr[:, :, 2] * 1.12 + 10.0, 0, 255)
            self.bg_cache[key] = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return self.bg_cache[key]

    def _procedural_bg(self, w, h):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.clip(18 + 22 * (1 - yy / h), 0, 255)
        g = np.clip(28 + 30 * (1 - yy / h), 0, 255)
        b = np.clip(52 + 44 * (1 - yy / h), 0, 255)
        return Image.fromarray(np.stack([r, g, b], axis=2).astype(np.uint8))

    def render_bg(self, sc: dict, local_t: float, dur: float) -> Image.Image:
        bg_rel = sc.get("bg", self.spec.get("default_bg", ""))
        blur = int(sc.get("bg_blur", 4 if sc.get("type") == "story_stat" else 9))
        darken = float(sc.get("bg_darken", 0.48 if sc.get("type") == "story_stat" else 0.36))
        overscan = self.load_bg_overscan(bg_rel, blur=blur, darken=darken)

        prog = max(0.0, min(1.0, local_t / max(0.01, dur)))
        # Ken Burns smooth zoom (1.00 -> 1.07) + subtle drift
        zoom = 1.0 + 0.065 * prog
        crop_w = overscan.width / zoom
        crop_h = overscan.height / zoom
        drift_x = (overscan.width - crop_w) * (0.35 + 0.30 * prog)
        drift_y = (overscan.height - crop_h) * (0.45 + 0.12 * prog)
        box = (int(drift_x), int(drift_y), int(drift_x + crop_w), int(drift_y + crop_h))
        frame = overscan.crop(box).resize((self.W, self.H), Image.BILINEAR)

        arr = np.array(frame, dtype=np.float32) * self.vig
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")

    def composite_character(self, canvas: Image.Image, pose: str, cx: int, bottom_y: int, target_h: int, local_t: float, enter_delay: float = 0.0, flip: bool = False):
        if local_t < enter_delay:
            return
        im = self.load_character(pose)
        if flip:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        t_anim = local_t - enter_delay
        pop = ease_out_back(t_anim / 0.28, overshoot=1.35)
        scale_h = max(16, int(target_h * pop))
        scale_w = max(16, int(im.width * (scale_h / im.height)))
        im_r = im.resize((scale_w, scale_h), Image.LANCZOS)

        # Gentle alive floating/breathing after pop-in
        bob = int(math.sin(local_t * 3.2) * 5.0 * min(1.0, t_anim / 0.4))
        x0 = cx - scale_w // 2
        y0 = bottom_y - scale_h + bob

        # Soft dark drop shadow behind character to seat nicely on HD backgrounds
        alpha_ch = im_r.split()[3]
        shadow = Image.new("RGBA", im_r.size, (0, 0, 0, 120))
        shadow.putalpha(alpha_ch.point(lambda a: int(a * 0.45)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(10))
        canvas.alpha_composite(shadow, (x0 + 8, y0 + 14))
        canvas.alpha_composite(im_r, (x0, y0))

    def draw_card(self, draw: ImageDraw.ImageDraw, box, accent_color=None, radius=24, fill=None):
        draw.rounded_rectangle(box, radius=radius, fill=fill or PALETTE["card_bg"], outline=PALETTE["card_border"], width=2)
        if accent_color:
            x0, y0, x1, _ = box
            draw.rounded_rectangle((x0 + 18, y0, x1 - 18, y0 + 8), radius=4, fill=accent_color)

    def render_scene_frame(self, sc: dict, local_t: float, frame_idx: int) -> np.ndarray:
        dur = sc["_dur"]
        canvas = self.render_bg(sc, local_t, dur)
        overlay = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        stype = sc.get("type", "character_headline")
        accent = hex_or_name(sc.get("accent"), "orange")

        if stype == "character_headline":
            side = sc.get("side", "left")
            char_cx = 430 if side == "left" else self.W - 430
            self.composite_character(canvas, sc.get("pose", "explaining"), char_cx, self.H - 70, 820, local_t, flip=(side == "right" and sc.get("flip", False)))

            tx = 820 if side == "left" else 130
            tw = 960
            p_text = ease_out_cubic(local_t / 0.30)
            y_off = int((1.0 - p_text) * 32)

            eyebrow = sc.get("eyebrow", "")
            if eyebrow:
                f_eye = get_font(34, bold=True)
                eb = draw.textbbox((0, 0), eyebrow.upper(), font=f_eye)
                pill_w = (eb[2] - eb[0]) + 44
                draw.rounded_rectangle((tx, 230 + y_off, tx + pill_w, 290 + y_off), radius=30, fill=(*accent, 235))
                draw.text((tx + 22, 240 + y_off), eyebrow.upper(), font=f_eye, fill=(15, 23, 42))

            f_head = get_font(86, bold=True)
            lines = wrap_text(draw, sc.get("headline", ""), f_head, tw)
            draw_highlighted_lines(draw, lines, tx, 330 + y_off, f_head, PALETTE["text"], sc.get("highlight", ""), accent, 102)

            sub = sc.get("subtitle", "")
            if sub:
                f_sub = get_font(40, bold=False)
                slines = wrap_text(draw, sub, f_sub, tw)
                sy = 330 + len(lines) * 102 + 34 + y_off
                for i, sl in enumerate(slines):
                    draw.text((tx, sy + i * 52), sl, font=f_sub, fill=PALETTE["muted"])

        elif stype == "chapter_card":
            p = ease_out_cubic(local_t / 0.32)
            y_off = int((1.0 - p) * 36)
            num = sc.get("number", "01")
            f_num = get_font(120, bold=True)
            nb = draw.textbbox((0, 0), num, font=f_num)
            draw.text(((self.W - (nb[2] - nb[0])) // 2, 240 + y_off), num, font=f_num, fill=accent)

            bar_w = int(260 * p)
            draw.rounded_rectangle(((self.W - bar_w) // 2, 395 + y_off, (self.W + bar_w) // 2, 405 + y_off), radius=5, fill=accent)

            f_t = get_font(88, bold=True)
            lines = wrap_text(draw, sc.get("title", ""), f_t, 1480)
            draw_highlighted_lines(draw, lines, 220, 445 + y_off, f_t, PALETTE["text"], sc.get("highlight", ""), accent, 104, align="center", box_w=1480)

            if sc.get("subtitle"):
                f_s = get_font(40, bold=False)
                sb = draw.textbbox((0, 0), sc["subtitle"], font=f_s)
                draw.text(((self.W - (sb[2] - sb[0])) // 2, 465 + len(lines) * 104 + y_off), sc["subtitle"], font=f_s, fill=PALETTE["muted"])

            if sc.get("pose"):
                self.composite_character(canvas, sc["pose"], self.W - 230, self.H + 30, 500, local_t, enter_delay=0.15)

        elif stype == "comparison":
            # Title at top
            f_t = get_font(62, bold=True)
            title = sc.get("title", "")
            if title:
                tb = draw.textbbox((0, 0), title, font=f_t)
                draw.text(((self.W - (tb[2] - tb[0])) // 2, 72), title, font=f_t, fill=PALETTE["text"])

            left = sc.get("left", {})
            right = sc.get("right", {})
            c_left = hex_or_name(left.get("color"), "red")
            c_right = hex_or_name(right.get("color"), "blue")

            # Left card
            p_l = ease_out_cubic(local_t / 0.25)
            lx_off = int((1.0 - p_l) * -60)
            self.draw_card(draw, (110 + lx_off, 190, 895 + lx_off, 855), accent_color=c_left)
            f_ch = get_font(54, bold=True)
            draw.text((160 + lx_off, 232), left.get("label", "BEFORE"), font=f_ch, fill=c_left)

            # Right card
            p_r = ease_out_cubic((local_t - 0.18) / 0.25)
            rx_off = int((1.0 - p_r) * 60)
            if local_t >= 0.15:
                self.draw_card(draw, (1025 + rx_off, 190, 1810 + rx_off, 855), accent_color=c_right)
                draw.text((1075 + rx_off, 232), right.get("label", "AFTER"), font=f_ch, fill=c_right)

            # Center VS badge
            if local_t >= 0.22:
                vs_s = ease_out_back((local_t - 0.22) / 0.25)
                r_vs = int(52 * vs_s)
                draw.ellipse((960 - r_vs, 520 - r_vs, 960 + r_vs, 520 + r_vs), fill=PALETTE["orange"], outline=(255, 255, 255), width=4)
                f_vs = get_font(44, bold=True)
                vb = draw.textbbox((0, 0), "VS", font=f_vs)
                draw.text((960 - (vb[2] - vb[0]) // 2, 520 - (vb[3] - vb[1]) // 2 - 4), "VS", font=f_vs, fill=(15, 23, 42))

            # Sequential bullets
            f_item = get_font(40, bold=False)
            l_items = left.get("items", [])
            r_items = right.get("items", [])
            step_dt = max(0.35, (dur - 0.6) / max(1, max(len(l_items), len(r_items))))
            for i, txt in enumerate(l_items):
                if local_t >= 0.30 + i * step_dt:
                    y_i = 335 + i * 135
                    draw.ellipse((160, y_i + 14, 180, y_i + 34), fill=c_left)
                    for j, ln in enumerate(wrap_text(draw, txt, f_item, 640)):
                        draw.text((202, y_i + j * 48), ln, font=f_item, fill=PALETTE["text"])
            for i, txt in enumerate(r_items):
                if local_t >= 0.45 + i * step_dt:
                    y_i = 335 + i * 135
                    draw.ellipse((1075, y_i + 14, 1095, y_i + 34), fill=c_right)
                    for j, ln in enumerate(wrap_text(draw, txt, f_item, 640)):
                        draw.text((1117, y_i + j * 48), ln, font=f_item, fill=PALETTE["text"])

            if sc.get("pose"):
                self.composite_character(canvas, sc["pose"], 960, self.H + 35, 330, local_t, enter_delay=0.25)

        elif stype == "diagram":
            f_t = get_font(62, bold=True)
            title = sc.get("title", "")
            if title:
                tb = draw.textbbox((0, 0), title, font=f_t)
                draw.text(((self.W - (tb[2] - tb[0])) // 2, 78), title, font=f_t, fill=PALETTE["text"])

            steps = sc.get("steps", [])
            n = max(1, len(steps))
            margin = 100
            gap = 72
            card_w = (self.W - 2 * margin - (n - 1) * gap) // n
            card_y0, card_y1 = 235, 620
            step_dt = max(0.45, (dur - 0.5) / n)

            for i, st in enumerate(steps):
                t_show = 0.15 + i * step_dt
                if local_t < t_show:
                    continue
                p_box = ease_out_back((local_t - t_show) / 0.28, overshoot=1.2)
                x0 = margin + i * (card_w + gap)
                x1 = x0 + card_w
                y_shift = int((1.0 - min(1.0, p_box)) * 28)
                col = hex_or_name(st.get("color"), ["blue", "orange", "yellow", "green"][i % 4])
                self.draw_card(draw, (x0, card_y0 + y_shift, x1, card_y1 + y_shift), accent_color=col)

                f_num = get_font(36, bold=True)
                draw.text((x0 + 28, card_y0 + 30 + y_shift), f"0{i + 1}", font=f_num, fill=col)

                f_st = get_font(44, bold=True)
                s_lines = wrap_text(draw, st.get("label", ""), f_st, card_w - 56)
                for j, ln in enumerate(s_lines):
                    draw.text((x0 + 28, card_y0 + 92 + j * 52 + y_shift), ln, font=f_st, fill=PALETTE["text"])

                if st.get("desc"):
                    f_d = get_font(30, bold=False)
                    d_lines = wrap_text(draw, st["desc"], f_d, card_w - 56)
                    for j, ln in enumerate(d_lines):
                        draw.text((x0 + 28, card_y0 + 215 + j * 38 + y_shift), ln, font=f_d, fill=PALETTE["muted"])

                # Arrow to next card
                if i < n - 1 and local_t >= t_show + 0.15:
                    ax0 = x1 + 12
                    ax1 = x1 + gap - 14
                    ay = (card_y0 + card_y1) // 2
                    draw.line((ax0, ay, ax1 - 12, ay), fill=PALETTE["orange"], width=7)
                    draw.polygon([(ax1, ay), (ax1 - 20, ay - 14), (ax1 - 20, ay + 14)], fill=PALETTE["orange"])

            if sc.get("pose"):
                self.composite_character(canvas, sc["pose"], 260, self.H + 10, 440, local_t, enter_delay=0.1)
            if sc.get("takeaway"):
                f_tk = get_font(42, bold=True)
                self.draw_card(draw, (460, 725, 1800, 930), accent_color=accent, radius=20)
                t_lines = wrap_text(draw, sc["takeaway"], f_tk, 1260)
                for j, ln in enumerate(t_lines):
                    draw.text((505, 765 + j * 54), ln, font=f_tk, fill=PALETTE["text"])

        elif stype == "story_stat":
            # New requested block: HD photo + giant stat/number + caption + small reacting character in corner
            # Lower-left dark gradient scrim for extreme contrast over crisp HD photos
            scrim = Image.new("RGBA", (self.W, self.H), (0, 0, 0, 0))
            s_arr = np.zeros((self.H, self.W, 4), dtype=np.uint8)
            yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
            grad = np.clip((1.0 - xx / (self.W * 0.85)) * 0.72 + (yy / self.H) * 0.35, 0.0, 0.82)
            s_arr[:, :, 0] = 10
            s_arr[:, :, 1] = 15
            s_arr[:, :, 2] = 28
            s_arr[:, :, 3] = (grad * 255).astype(np.uint8)
            canvas.alpha_composite(Image.fromarray(s_arr))

            p = ease_out_back(local_t / 0.26, overshoot=1.3)
            y_off = int((1.0 - min(1.0, p)) * 40)

            tag = sc.get("eyebrow", "REAL STORY")
            f_tag = get_font(34, bold=True)
            tb = draw.textbbox((0, 0), tag.upper(), font=f_tag)
            draw.rounded_rectangle((130, 170 + y_off, 174 + (tb[2] - tb[0]), 230 + y_off), radius=28, fill=(*accent, 240))
            draw.text((152, 180 + y_off), tag.upper(), font=f_tag, fill=(15, 23, 42))

            # Giant stat or phrase
            stat = str(sc.get("stat", "544 MILES"))
            f_stat = get_font(172 if len(stat) <= 10 else 128, bold=True)
            draw.text((136, 268 + y_off), stat, font=f_stat, fill=(0, 0, 0, 185))
            draw.text((130, 260 + y_off), stat, font=f_stat, fill=accent)

            # Punchy context line
            f_cap = get_font(64, bold=True)
            c_lines = wrap_text(draw, sc.get("caption", ""), f_cap, 1180)
            cy = 480 + y_off
            draw_highlighted_lines(draw, c_lines, 130, cy, f_cap, PALETTE["text"], sc.get("highlight", ""), PALETTE["yellow"], 80)

            if sc.get("subcaption"):
                f_sc = get_font(38, bold=False)
                for j, ln in enumerate(wrap_text(draw, sc["subcaption"], f_sc, 1120)):
                    draw.text((130, cy + len(c_lines) * 80 + 28 + j * 48), ln, font=f_sc, fill=PALETTE["muted"])

            # Small reacting character in bottom-right corner
            self.composite_character(canvas, sc.get("pose", "shocked"), self.W - 280, self.H + 35, 560, local_t, enter_delay=0.14)

        elif stype == "cta_comment":
            self.composite_character(canvas, sc.get("pose", "explaining"), 390, self.H - 40, 760, local_t)
            self.draw_card(draw, (720, 210, 1790, 860), accent_color=accent, radius=32)
            f_ey = get_font(36, bold=True)
            draw.text((780, 260), sc.get("eyebrow", "YOUR TURN — COMMENT BELOW").upper(), font=f_ey, fill=accent)
            f_q = get_font(68, bold=True)
            q_lines = wrap_text(draw, sc.get("question", ""), f_q, 950)
            draw_highlighted_lines(draw, q_lines, 780, 340, f_q, PALETTE["text"], sc.get("highlight", ""), PALETTE["yellow"], 84)
            if sc.get("subtext"):
                f_s = get_font(38, bold=False)
                for j, ln in enumerate(wrap_text(draw, sc["subtext"], f_s, 950)):
                    draw.text((780, 360 + len(q_lines) * 84 + 34 + j * 48), ln, font=f_s, fill=PALETTE["muted"])

        canvas.alpha_composite(overlay)
        rgb = np.array(canvas.convert("RGB"), dtype=np.float32)

        # Subtle film grain (2-4%) shifted each frame to unify HD photo & 2D stickman
        if self.grain_strength > 0:
            sx = (frame_idx * 37) % self.W
            sy = (frame_idx * 53) % self.H
            g = np.roll(self.grain_tile, shift=(sy, sx), axis=(0, 1))
            rgb = np.clip(rgb + g, 0, 255)

        return rgb.astype(np.uint8)

    def collect_sfx_events(self):
        events = []
        for idx, sc in enumerate(self.scenes):
            st = sc["_start"]
            dur = sc["_dur"]
            stype = sc.get("type", "character_headline")
            if idx > 0:
                events.append((st, "whoosh"))
            if stype == "story_stat":
                events.append((st + 0.04, "thud"))
                events.append((st + 0.16, "pop"))
            elif stype == "character_headline":
                events.append((st + 0.05, "pop"))
            elif stype == "comparison":
                events.append((st + 0.22, "pop"))
                n_items = max(len(sc.get("left", {}).get("items", [])), len(sc.get("right", {}).get("items", [])))
                step_dt = max(0.35, (dur - 0.6) / max(1, n_items))
                for i in range(n_items):
                    events.append((st + 0.30 + i * step_dt, "pop"))
            elif stype == "diagram":
                n = max(1, len(sc.get("steps", [])))
                step_dt = max(0.45, (dur - 0.5) / n)
                for i in range(n):
                    events.append((st + 0.15 + i * step_dt, "pop"))
            elif stype == "cta_comment":
                events.append((st + 0.06, "pop"))
        return events

    def render_stills(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        thumbs = []
        for idx, sc in enumerate(self.scenes):
            # Sample at 75% of scene so all sequential elements are visible
            local_t = sc["_dur"] * 0.78
            arr = self.render_scene_frame(sc, local_t, idx * 10)
            im = Image.fromarray(arr)
            p = out_dir / f"scene_{idx:02d}_{sc.get('type','scene')}.jpg"
            im.save(p, quality=88)
            thumbs.append(im.resize((640, 360), Image.LANCZOS))
        cols = 3
        rows = math.ceil(len(thumbs) / cols)
        sheet = Image.new("RGB", (cols * 640, rows * 360), (10, 14, 24))
        for i, th in enumerate(thumbs):
            sheet.paste(th, ((i % cols) * 640, (i // cols) * 360))
        sheet_path = out_dir / "sheet.jpg"
        sheet.save(sheet_path, quality=90)
        print(f"[Stills] Saved {len(thumbs)} frames + contact sheet -> {sheet_path}")

    def build_audio_track(self, tmp_dir: Path, t_from: float, t_to: float) -> Path | None:
        dur = t_to - t_from
        au = self.spec.get("audio", {})
        voice_rel = au.get("voice")
        music_rel = au.get("music")
        sfx_events = [(t - t_from, name) for (t, name) in self.collect_sfx_events() if t_from <= t < t_to]

        inputs = []
        filters = []
        mix_labels = []
        idx = 0

        # Base silence bed so mix always has exact duration
        inputs += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]
        mix_labels.append(f"[{idx}:a]")
        idx += 1

        if voice_rel and self.resolve_path(voice_rel).exists():
            vp = self.resolve_path(voice_rel)
            inputs += ["-ss", f"{t_from:.3f}", "-t", f"{dur:.3f}", "-i", str(vp)]
            filters.append(f"[{idx}:a]aresample=44100,aformat=channel_layouts=stereo,volume=1.0[v_a]")
            mix_labels.append("[v_a]")
            idx += 1

        if music_rel and self.resolve_path(music_rel).exists():
            mp = self.resolve_path(music_rel)
            inputs += ["-stream_loop", "-1", "-ss", f"{t_from:.3f}", "-t", f"{dur:.3f}", "-i", str(mp)]
            vol = float(au.get("music_volume", 0.10))
            filters.append(f"[{idx}:a]aresample=44100,aformat=channel_layouts=stereo,volume={vol}[m_a]")
            mix_labels.append("[m_a]")
            idx += 1

        sfx_dir = self.root / "assets" / "sfx"
        sfx_vol = float(au.get("sfx_volume", 0.35))
        for k, (ev_t, name) in enumerate(sfx_events):
            sp = sfx_dir / f"{name}.wav"
            if not sp.exists():
                continue
            delay_ms = max(0, int(round(ev_t * 1000)))
            inputs += ["-i", str(sp)]
            lbl = f"s_{k}"
            filters.append(f"[{idx}:a]aresample=44100,aformat=channel_layouts=stereo,volume={sfx_vol},adelay={delay_ms}|{delay_ms}[{lbl}]")
            mix_labels.append(f"[{lbl}]")
            idx += 1

        out_wav = tmp_dir / "mixed_audio.m4a"
        fc = ";".join(filters + [f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0,alimiter=limit=0.95[aout]"])
        cmd = ["ffmpeg", "-y", "-v", "error"] + inputs + ["-filter_complex", fc, "-map", "[aout]", "-c:a", "aac", "-b:a", "192k", str(out_wav)]
        subprocess.run(cmd, check=True)
        return out_wav

    def render_video(self, out_mp4: Path, t_from: float = 0.0, t_to: float | None = None):
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        t_to = self.duration if t_to is None else min(self.duration, t_to)
        f0 = int(round(t_from * self.fps))
        f1 = int(round(t_to * self.fps))
        total_frames = max(1, f1 - f0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            audio_path = self.build_audio_track(tmp_dir, t_from, t_to)

            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{self.W}x{self.H}", "-r", str(self.fps),
                "-i", "-",
                "-i", str(audio_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "fast", "-crf", "23",
                "-maxrate", "8M", "-bufsize", "16M", "-movflags", "+faststart",
                "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest",
                str(out_mp4),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            print(f"[Render] {total_frames} frames ({t_to - t_from:.2f}s @ {self.W}x{self.H} {self.fps}fps) -> {out_mp4}")

            sc_idx = 0
            for i in range(total_frames):
                t = (f0 + i) / self.fps
                while sc_idx + 1 < len(self.scenes) and t >= self.scenes[sc_idx]["_end"]:
                    sc_idx += 1
                sc = self.scenes[sc_idx]
                local_t = max(0.0, t - sc["_start"])
                frame = self.render_scene_frame(sc, local_t, f0 + i)
                proc.stdin.write(frame.tobytes())
                if (i + 1) % (self.fps * 5) == 0 or i + 1 == total_frames:
                    print(f"  progress: {i + 1}/{total_frames} frames ({100.0 * (i + 1) / total_frames:.0f}%)")

            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc}")
            print(f"[Done] Rendered -> {out_mp4}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", help="Path to episode JSON storyboard")
    ap.add_argument("out", help="Output MP4 path")
    ap.add_argument("--stills", action="store_true", help="Render QA stills & contact sheet only")
    ap.add_argument("--from", dest="t_from", type=float, default=0.0)
    ap.add_argument("--to", dest="t_to", type=float, default=None)
    args = ap.parse_args()

    spec_path = Path(args.spec).resolve()
    spec = json.loads(spec_path.read_text())
    project_root = Path(__file__).resolve().parent.parent
    renderer = LongStudioRenderer(spec, spec_path.parent, project_root)

    if args.stills:
        out_p = Path(args.out)
        stills_dir = out_p.parent / f"{out_p.stem}_stills"
        renderer.render_stills(stills_dir)
    else:
        renderer.render_video(Path(args.out), t_from=args.t_from, t_to=args.t_to)


if __name__ == "__main__":
    main()
