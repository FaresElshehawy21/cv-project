"""
cvpipeline.py - Symptom-driven preprocessing, enhancement and OCR pipeline
for camera-captured / scanned book pages.

Design principle (required by the project brief):
    Every filter is applied ONLY when a measurable symptom is detected in the
    image.  `diagnose()` measures the symptoms, `run_pipeline()` decides which
    steps to run and records WHY (or why not) in `PipelineResult.steps`.

Pipeline order
    0. Work-resolution resize
    1. Luminance extraction (YCrCb -> Y)               [colour space handling]
    2. Periodic-noise removal (FFT notch / band-reject) [frequency domain]
    3. Impulse-noise removal (median)                   [order-statistic filter]
    4. Gaussian-noise reduction (Gaussian blur)         [spatial filter]
    5. Page detection + perspective correction          [geometric]
    6. Illumination flattening (background division)    [illumination]
    7. Contrast enhancement (gamma / min-max / CLAHE)   [contrast]
    8. Deskew (projection-profile rotation)             [geometric]
    9. Margin / ROI crop                                [geometric]
   10. Sharpening (unsharp mask / high-boost)           [detail]
   11. Binarisation (Sauvola / adaptive / Otsu)         [segmentation]
"""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.fft import fft2, ifft2, fftshift, ifftshift

# ---- locate Tesseract even when it is not on PATH (common on Windows) -------
try:
    import pytesseract
    if shutil.which("tesseract") is None:
        for _p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                   r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                   os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")):
            if os.path.exists(_p):
                pytesseract.pytesseract.tesseract_cmd = _p
                break
except ImportError:
    pass

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    lang: str = "eng"                 # Tesseract language: "eng" or "ara"
    psm: int | str = "auto"           # Tesseract page-segmentation mode, or "auto" (best of 3 and 6)
    work_max_side: int = 2400         # images larger than this are down-scaled

    # ---- symptom thresholds (tune on your dataset, report them) ----------
    illum_range_thresh: float = 0.12  # (p95-p5)/p95 of estimated background
    low_contrast_thresh: float = 140  # p99 - p1 grey-level range
    dark_median_thresh: float = 100   # median grey level -> "too dark"
    impulse_thresh: float = 0.012     # fraction of isolated impulse pixels
    gauss_sigma_thresh: float = 4.0   # Immerkaer sigma estimate
    periodic_ratio_thresh: float = 15.0  # spike / strongest neighbour (5 bins away)
    periodic_stationarity: float = 0.3   # 10th/90th pct block energy of the wave
    periodic_min_freq: float = 0.06      # cycles/pixel; below = text structure
    skew_min_deg: float = 0.3         # smaller tilts are ignored
    skew_max_deg: float = 20.0
    skew_min_conf: float = 1.15       # peak/median of projection score

    use_perspective: bool = True
    orientation_check: bool = False   # OFF by default: auto-rotate upside-down pages (can mis-fire on upright pages)
    binarize_method: str = "sauvola"  # "sauvola" | "adaptive" | "otsu"
    sauvola_window: int = 41
    sauvola_k: float = 0.2
    ocr_input: str = "gray"           # which output goes to OCR: gray|binary

    # Force a step on/off regardless of detection: {"periodic": False, ...}
    # keys: periodic, impulse, gaussian, perspective, illumination,
    #       contrast, deskew, crop, sharpen
    force: dict = field(default_factory=dict)


@dataclass
class Step:
    name: str
    applied: bool
    reason: str


@dataclass
class PipelineResult:
    gray: np.ndarray                  # luminance at work resolution (input to pipeline)
    enhanced: np.ndarray              # enhanced grayscale (after step 10)
    binary: np.ndarray                # binarised image (step 11)
    diagnostics: dict
    steps: list[Step]
    stages: dict[str, np.ndarray]     # intermediate images (for visualisation)

    @property
    def applied(self) -> list[str]:
        return [s.name for s in self.steps if s.applied]


# --------------------------------------------------------------------------- #
# I/O helpers
# --------------------------------------------------------------------------- #
def load_image(path: str | Path) -> np.ndarray:
    """Read an image as BGR (EXIF orientation is honoured by OpenCV)."""
    data = Path(path).read_bytes()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise ValueError(f"Cannot decode image: {path}")
    return img


def save_image(path: str | Path, image: np.ndarray, params=()) -> None:
    """Encode first so OpenCV also works with Unicode paths on Windows."""
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image, params)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())


def _resize(img: np.ndarray, scale: float) -> np.ndarray:
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA)


def resize_to_work(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return _resize(img, s)


def to_luminance(bgr: np.ndarray) -> np.ndarray:
    """Luminance (Y of YCrCb): isolates brightness from colour noise."""
    if bgr.ndim == 2:
        return bgr.copy()
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)[..., 0]


# --------------------------------------------------------------------------- #
# Symptom estimators
# --------------------------------------------------------------------------- #
def estimate_background(gray: np.ndarray) -> np.ndarray:
    """Paper-background estimate: large morphological closing removes the dark
    ink, then Gaussian smoothing gives a smooth illumination surface."""
    h, w = gray.shape
    s = 0.25 if max(h, w) > 1000 else 1.0
    small = _resize(gray, s) if s < 1 else gray
    k = max(9, int(min(small.shape) / 12) | 1)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def estimate_gaussian_sigma(gray: np.ndarray) -> float:
    """Robust Immerkaer noise-sigma estimate (median instead of mean so that
    text edges do not inflate it)."""
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = cv2.filter2D(gray.astype(np.float32), -1, m)
    return float(np.median(np.abs(conv)) / (0.6745 * 6.0))


def impulse_ratio(gray: np.ndarray) -> float:
    """Fraction of ISOLATED pixels that deviate strongly from their 3x3
    median (salt & pepper).  Thin text strokes are connected, so they are not
    counted."""
    med = cv2.medianBlur(gray, 3)
    dev = (cv2.absdiff(gray, med) > 80).astype(np.uint8)
    neigh = cv2.boxFilter(dev, -1, (3, 3), normalize=False,
                          borderType=cv2.BORDER_CONSTANT)
    isolated = (dev == 1) & (neigh <= 2)
    return float(isolated.mean())


def _spectrum(gray: np.ndarray) -> np.ndarray:
    """Centred magnitude spectrum of the Hann-windowed, mean-removed image."""
    g = gray.astype(np.float32)
    g = g - g.mean()
    h, w = g.shape
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    return np.abs(fftshift(fft2(g * win)))


def _wave_stationarity(gray: np.ndarray, peak, half: int = 2) -> float:
    """Rebuild the spatial wave carried by ONE spectral peak (and its conjugate)
    and measure how evenly it is spread over the image (10th / 90th percentile of
    block energy).  Additive periodic noise covers the whole image (~1); the
    harmonics of regular text-line spacing live only inside the text block (~0)."""
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    F = fftshift(fft2(gray.astype(np.float32) - float(gray.mean())))
    m = np.zeros_like(F)
    dy, dx = peak
    for sy, sx in ((dy, dx), (-dy, -dx)):
        y, x = cy + sy, cx + sx
        ya, yb, xa, xb = max(0, y - half), min(h, y + half + 1), max(0, x - half), min(w, x + half + 1)
        m[ya:yb, xa:xb] = F[ya:yb, xa:xb]
    wave = np.real(ifft2(ifftshift(m)))
    bs = 8
    H, W = h // bs * bs, w // bs * bs
    e = (wave[:H, :W] ** 2).reshape(bs, H // bs, bs, W // bs).mean((1, 3))
    return float(np.percentile(e, 10) / (np.percentile(e, 90) + 1e-12))


def detect_periodic_peaks(gray: np.ndarray, cfg: Config, max_peaks: int = 8):
    """Detect sinusoidal / periodic noise as sharp, isolated spectral spikes.

    A candidate must (1) be much stronger than ALL of its neighbours 5 bins
    away (a true sinusoid is a near-delta; text structure forms ridges along
    the axes), (2) lie above `periodic_min_freq` cycles/pixel (below that is
    ordinary text structure) and (3) be spatially stationary (cover the whole
    page, including blank margins).

    Returns (peaks, score): peaks = [(row, col), ...] absolute indices in the
    centred spectrum (one per conjugate pair); score = strongest sharpness
    ratio among the candidates (reported even when nothing passes)."""
    if min(gray.shape) < 8:
        return [], 0.0
    M = _spectrum(gray)
    h, w = M.shape
    cy, cx = h // 2, w // 2
    d = 5
    nb = np.zeros_like(M)
    for dy in (-d, 0, d):
        for dx in (-d, 0, d):
            if dy or dx:
                nb = np.maximum(nb, np.roll(M, (dy, dx), (0, 1)))
    ratio = M / (nb + 1e-6)
    yy, xx = np.ogrid[:h, :w]
    fr = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
    ratio[fr < cfg.periodic_min_freq] = 0
    ratio[:cy, :] = 0                       # one half-plane (conjugate symmetry)
    ratio[cy, : cx + 1] = 0
    ratio *= (M == ndi.maximum_filter(M, size=7))
    flat = np.argsort(-ratio.ravel())[:max_peaks + 4]
    best = float(ratio.ravel()[flat[0]])
    peaks = []
    for i in flat:
        r = float(ratio.ravel()[i])
        if r < cfg.periodic_ratio_thresh or len(peaks) >= max_peaks:
            break
        y, x = np.unravel_index(i, ratio.shape)
        if _wave_stationarity(gray, (int(y - cy), int(x - cx))) >= cfg.periodic_stationarity:
            peaks.append((int(y), int(x)))
    return peaks, best


def _rotate(img, angle, border=0):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def estimate_skew(gray: np.ndarray, max_angle: float = 20.0):
    """Projection-profile skew estimation.
    Returns (rotation_to_apply_deg, confidence).  Positive = counter-clockwise.
    The angle whose row-sum profile has the highest variance (sharpest text
    lines) is the one that makes the lines horizontal."""
    h, w = gray.shape
    s = min(1.0, 800 / max(h, w))
    small = _resize(gray, s) if s < 1 else gray
    small = cv2.medianBlur(small, 3)
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    m = int(0.03 * min(bw.shape))
    bw = bw[m:-m or None, m:-m or None]
    if (bw > 0).mean() < 0.004:
        return 0.0, 0.0

    def score(a):
        rows = (_rotate(bw, a) > 0).sum(axis=1).astype(np.float64)
        return rows.var()

    coarse = np.arange(-max_angle, max_angle + 0.01, 1.0)
    cs = np.array([score(a) for a in coarse])
    best = coarse[cs.argmax()]
    lower = max(-max_angle, best - 1.0)
    upper = min(max_angle, best + 1.0)
    fine = np.linspace(lower, upper, round((upper - lower) * 10) + 1)
    fs = np.array([score(a) for a in fine])
    conf = float(fs.max() / (np.median(cs) + 1e-9))
    return float(fine[fs.argmax()]), conf


def detect_page_quad(gray: np.ndarray):
    """Find the page as the largest 4-corner blob.  Returns an array of 4
    (x, y) points in full-resolution coordinates, or None."""
    h, w = gray.shape
    s = 600 / max(h, w)
    small = _resize(gray, s)
    small = cv2.GaussianBlur(small, (7, 7), 0)
    area_img = small.shape[0] * small.shape[1]
    best, best_area = None, 0
    for flag in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, bw = cv2.threshold(small, 0, 255, flag | cv2.THRESH_OTSU)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        ratio = cv2.contourArea(c) / area_img
        if not (0.35 <= ratio <= 0.97):
            continue
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        quad = None
        for eps in np.linspace(0.01, 0.08, 15):
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                quad = approx.reshape(4, 2)
                break
        if quad is not None and ratio > best_area and _real_page_edges(small, quad):
            best, best_area = quad, ratio
    return None if best is None else (best.astype(np.float32) / s)


def _real_page_edges(small: np.ndarray, quad: np.ndarray, offset: int = 6,
                     min_contrast: float = 25.0, min_edges: int = 3) -> bool:
    """A real page boundary has a sharp brightness step across (at least 3 of)
    its 4 edges.  A smooth shadow gradient, which also splits under Otsu, does
    not -> reject it so we never crop text away."""
    q = _order_points(quad)
    centre = q.mean(0)
    hh, ww = small.shape
    good = 0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 10:
            continue
        n = np.array([d[1], -d[0]]) / L
        if np.dot(n, (a + b) / 2 - centre) < 0:
            n = -n                                  # outward normal
        diffs = []
        for t in np.linspace(0.1, 0.9, 25):
            p = a + t * d
            pi, po = p - n * offset, p + n * offset
            xi, yi = np.clip(pi, [0, 0], [ww - 1, hh - 1]).astype(int)
            xo, yo = np.clip(po, [0, 0], [ww - 1, hh - 1]).astype(int)
            diffs.append(abs(int(small[yi, xi]) - int(small[yo, xo])))
        if np.median(diffs) >= min_contrast:
            good += 1
    return good >= min_edges


def _order_points(pts):
    pts = np.asarray(pts, np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()],
                     pts[s.argmax()], pts[d.argmax()]], np.float32)  # tl,tr,br,bl


def four_point_warp(gray, quad):
    corners = _order_points(quad)
    if len(np.unique(corners, axis=0)) != 4:
        return None
    tl, tr, br, bl = corners
    W = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    H = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    if W < 100 or H < 100 or not (0.4 < W / H < 2.5):
        return None
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def estimate_orientation(gray: np.ndarray, lang: str = "eng"):
    """Detect an upside-down / sideways page.  CONSERVATIVE on purpose:
    a wrong rotation ruins an otherwise good page.

    The page is OCR-ed at 0/180 deg (and 90/270 only if nothing readable is
    found upright) on a small copy; each orientation is scored with the better
    of layout modes 3 and 6 as the number of confidently-read words.  A
    rotation is accepted only if the winner has >= 30 words AND >= 2.5x the
    upright score.  (Tesseract's own OSD was tried as a second opinion but it
    misjudged dim photos, so it is not used.)  Returns (rotate_ccw_deg, scores)."""
    import pytesseract
    s = min(1.0, 1000 / max(gray.shape))
    small = _resize(gray, s) if s < 1 else gray

    def score(k):
        im = np.ascontiguousarray(np.rot90(small, k))
        best = 0
        for psm in (3, 6):
            d = pytesseract.image_to_data(im, lang=lang, config=f"--oem 3 --psm {psm}",
                                          output_type=pytesseract.Output.DICT)
            n = sum(1 for t, c in zip(d["text"], d["conf"])
                    if float(c) >= 60 and sum(ch.isalpha() for ch in t) >= 3)
            best = max(best, n)
        return best

    scores = {0: score(0), 180: score(2)}
    if max(scores.values()) < 30:
        scores[90], scores[270] = score(1), score(3)
    best = max(scores, key=scores.get)
    if best != 0 and scores[best] >= 30 and scores[best] >= 2.5 * max(scores[0], 1):
        return best, scores
    return 0, scores


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def diagnose(gray: np.ndarray, cfg: Config | None = None) -> dict:
    """Measure every symptom the pipeline reacts to (on a luminance image)."""
    cfg = cfg or Config()
    h, w = gray.shape
    p1, p50, p99 = np.percentile(gray, [1, 50, 99])
    bg = estimate_background(gray)
    b5, b95 = np.percentile(bg, [5, 95])
    # estimators that are sensitive to impulse noise use a lightly cleaned copy
    cleaned = cv2.medianBlur(gray, 3)
    skew, skew_conf = estimate_skew(cv2.GaussianBlur(cleaned, (3, 3), 0), cfg.skew_max_deg)
    peaks, pscore = detect_periodic_peaks(gray, cfg)
    return {
        "width": w, "height": h,
        "median_brightness": float(p50),
        "contrast_range": float(p99 - p1),
        "illum_range": float((b95 - b5) / max(b95, 1)),
        "noise_sigma": estimate_gaussian_sigma(gray),
        "impulse_ratio": impulse_ratio(gray),
        "periodic_score": pscore,
        "periodic_peaks": peaks,
        "skew_deg": skew, "skew_conf": skew_conf,
        "sharpness": sharpness(gray),
    }


# --------------------------------------------------------------------------- #
# Filters
# --------------------------------------------------------------------------- #
def notch_reject(gray: np.ndarray, peaks, sigma: float = 3.0) -> np.ndarray:
    """Gaussian notch-reject filter at the given spectral peaks (and their
    conjugates).  A Gaussian notch has no sharp edges -> no ringing."""
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    F = fftshift(fft2(gray.astype(np.float32)))
    mask = np.ones((h, w), np.float32)
    r = int(4 * sigma)
    for (py, px) in peaks:
        for (y0, x0) in ((py, px), (2 * cy - py, 2 * cx - px)):
            ya, yb = max(0, y0 - r), min(h, y0 + r + 1)
            xa, xb = max(0, x0 - r), min(w, x0 + r + 1)
            Y, X = np.ogrid[ya:yb, xa:xb]
            mask[ya:yb, xa:xb] *= 1 - np.exp(-((Y - y0) ** 2 + (X - x0) ** 2) / (2 * sigma ** 2))
    out = np.real(ifft2(ifftshift(F * mask)))
    return np.clip(out, 0, 255).astype(np.uint8)


def gamma_correct(gray, gamma):
    lut = (255 * (np.arange(256) / 255.0) ** gamma).clip(0, 255).astype(np.uint8)
    return cv2.LUT(gray, lut)


def minmax_stretch(gray, lo_pct=1, hi_pct=99):
    lo, hi = np.percentile(gray, [lo_pct, hi_pct])
    if hi - lo < 1:
        return gray
    return np.clip((gray.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def clahe(gray, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


def flatten_illumination(gray):
    bg = estimate_background(gray).astype(np.float32)
    out = gray.astype(np.float32) / np.maximum(bg, 1) * 255
    return np.clip(out, 0, 255).astype(np.uint8)


def unsharp_mask(gray, sigma=1.2, amount=1.0):
    """High-boost / unsharp masking:  g + amount * (g - blur(g))."""
    blur = cv2.GaussianBlur(gray, (0, 0), sigma)
    return cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)


def sauvola(gray, window=41, k=0.2, R=128.0):
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    sq = cv2.boxFilter(g * g, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(sq - mean * mean, 0))
    th = mean * (1 + k * (std / R - 1))
    return ((g > th) * 255).astype(np.uint8)


def binarize(gray, cfg: Config):
    if cfg.binarize_method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    if cfg.binarize_method == "adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, cfg.sauvola_window | 1, 12)
    return sauvola(gray, cfg.sauvola_window, cfg.sauvola_k)


def crop_to_text(gray: np.ndarray, pad_frac: float = 0.03):
    """Crop margins: bounding box of text-sized connected components + padding.
    Returns (cropped, applied)."""
    h, w = gray.shape
    s = min(1.0, 1000 / max(h, w))
    small = _resize(gray, s) if s < 1 else gray
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 31, 15)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    sh, sw = small.shape
    keep = [i for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= 12
            and stats[i, cv2.CC_STAT_HEIGHT] < 0.2 * sh
            and stats[i, cv2.CC_STAT_WIDTH] < 0.6 * sw]
    if len(keep) < 20:
        return gray, False
    x0 = min(stats[i, cv2.CC_STAT_LEFT] for i in keep)
    y0 = min(stats[i, cv2.CC_STAT_TOP] for i in keep)
    x1 = max(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in keep)
    y1 = max(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in keep)
    px, py = int(pad_frac * sw), int(pad_frac * sh)
    x0, y0 = max(0, x0 - px), max(0, y0 - py)
    x1, y1 = min(sw, x1 + px), min(sh, y1 + py)
    if (x1 - x0) * (y1 - y0) < 0.2 * sh * sw:
        return gray, False
    x0, x1, y0, y1 = (int(v / s) for v in (x0, x1, y0, y1))
    if (x1 - x0) * (y1 - y0) > 0.97 * h * w:       # nothing to crop
        return gray, False
    return gray[y0:y1, x0:x1], True


# --------------------------------------------------------------------------- #
# The pipeline
# --------------------------------------------------------------------------- #
def _decide(cfg: Config, key: str, detected: bool) -> bool:
    return bool(cfg.force[key]) if key in cfg.force else detected


def run_pipeline(bgr: np.ndarray, cfg: Config | None = None) -> PipelineResult:
    cfg = cfg or Config()
    steps: list[Step] = []
    stages: dict[str, np.ndarray] = {}

    work = resize_to_work(bgr, cfg.work_max_side)
    gray = to_luminance(work)
    stages["0_luminance"] = gray
    diag = diagnose(gray, cfg)
    cur = gray.copy()

    # 2. periodic noise ----------------------------------------------------
    det = len(diag["periodic_peaks"]) > 0
    if _decide(cfg, "periodic", det):
        cur = notch_reject(cur, diag["periodic_peaks"])
        steps.append(Step("periodic_notch", True,
                          f"{len(diag['periodic_peaks'])} stationary spectral spike(s), sharpness x{diag['periodic_score']:.0f}"))
        stages["2_notch"] = cur
    else:
        steps.append(Step("periodic_notch", False,
                          f"no stationary spectral spikes (best sharpness x{diag['periodic_score']:.0f})"))

    # 3. impulse noise -----------------------------------------------------
    det = diag["impulse_ratio"] > cfg.impulse_thresh
    if _decide(cfg, "impulse", det):
        k = 5 if diag["impulse_ratio"] > 0.03 else 3
        cur = cv2.medianBlur(cur, k)
        steps.append(Step("median_filter", True,
                          f"isolated-impulse ratio {diag['impulse_ratio']:.4f}; median {k}x{k}"))
        stages["3_median"] = cur
    else:
        steps.append(Step("median_filter", False,
                          f"impulse ratio {diag['impulse_ratio']:.4f} <= {cfg.impulse_thresh}"))

    # 4. gaussian noise ----------------------------------------------------
    denoised = False
    sigma_now = estimate_gaussian_sigma(cur)
    det = sigma_now > cfg.gauss_sigma_thresh
    if _decide(cfg, "gaussian", det):
        if sigma_now > 8:
            # heavy grain: a plain blur would smear the strokes before it removed the
            # noise, so use non-local means (averages similar patches, keeps edges)
            h = float(min(25, 0.9 * sigma_now))
            cur = cv2.fastNlMeansDenoising(cur, None, h, 7, 21)
            steps.append(Step("gaussian_blur", True,
                              f"noise sigma~{sigma_now:.1f}; edge-preserving non-local-means denoise (h={h:.0f})"))
        else:
            k = 5 if sigma_now > 6 else 3
            cur = cv2.GaussianBlur(cur, (k, k), 0)
            steps.append(Step("gaussian_blur", True, f"noise sigma~{sigma_now:.1f}; kernel {k}x{k}"))
        denoised = True
        stages["4_gaussian"] = cur
    else:
        steps.append(Step("gaussian_blur", False,
                          f"noise sigma~{sigma_now:.1f} <= {cfg.gauss_sigma_thresh}"))

    # 5. page detection + perspective --------------------------------------
    quad = detect_page_quad(cur) if (cfg.use_perspective or cfg.force.get("perspective")) else None
    if _decide(cfg, "perspective", quad is not None) and quad is not None:
        warped = four_point_warp(cur, quad)
        if warped is not None:
            m = int(0.012 * min(warped.shape))
            cur = warped[m:-m, m:-m] if m else warped
            steps.append(Step("perspective_crop", True, "page quadrilateral found; warped to front view"))
            stages["5_perspective"] = cur
        else:
            steps.append(Step("perspective_crop", False, "quad rejected (bad size/aspect)"))
    else:
        steps.append(Step("perspective_crop", False, "no distinct page quadrilateral"))

    # 6. illumination ------------------------------------------------------
    bg = estimate_background(cur)
    b5, b95 = np.percentile(bg, [5, 95])
    illum = float((b95 - b5) / max(b95, 1))
    det = illum > cfg.illum_range_thresh
    flattened = False
    if _decide(cfg, "illumination", det):
        cur = flatten_illumination(cur)
        flattened = True
        steps.append(Step("illumination_flatten", True,
                          f"background varies {illum*100:.0f}% (shadow/uneven light); divided by background"))
        stages["6_illumination"] = cur
    else:
        steps.append(Step("illumination_flatten", False, f"background variation {illum*100:.0f}% is small"))

    # 7. contrast ----------------------------------------------------------
    p1, p50, p99 = np.percentile(cur, [1, 50, 99])
    rng = p99 - p1
    low_c = rng < cfg.low_contrast_thresh
    dark = (p50 < cfg.dark_median_thresh) and not flattened
    if _decide(cfg, "contrast", low_c or dark):
        notes = []
        if dark:
            gamma = float(np.clip(np.log(0.75) / np.log(max(p50, 1) / 255.0), 0.35, 1.0))
            cur = gamma_correct(cur, gamma)
            notes.append(f"gamma={gamma:.2f} (median {p50:.0f} too dark)")
        if low_c:
            cur = minmax_stretch(cur)
            cur = clahe(cur, 2.0, 8)
            notes.append(f"min-max stretch + CLAHE (range {rng:.0f})")
        steps.append(Step("contrast_enhance", True, "; ".join(notes)))
        stages["7_contrast"] = cur
    else:
        steps.append(Step("contrast_enhance", False, f"contrast range {rng:.0f} is fine"))

    # 8. deskew ------------------------------------------------------------
    ang, conf = estimate_skew(cur, cfg.skew_max_deg)
    det = abs(ang) >= cfg.skew_min_deg and conf >= cfg.skew_min_conf
    if _decide(cfg, "deskew", det):
        cur = _rotate(cur, ang, border=int(np.percentile(cur, 90)))
        steps.append(Step("deskew", True, f"text tilted; rotated {ang:+.1f} deg (conf {conf:.2f})"))
        stages["8_deskew"] = cur
    else:
        steps.append(Step("deskew", False, f"tilt {ang:+.1f} deg (conf {conf:.2f}) below threshold"))

    # 9. crop margins ------------------------------------------------------
    cropped, ok = crop_to_text(cur)
    if _decide(cfg, "crop", ok):
        cur = cropped
        steps.append(Step("crop_margins", True, "cropped to text area + padding"))
        stages["9_crop"] = cur
    else:
        steps.append(Step("crop_margins", False, "no useful margin to crop"))

    # 9b. orientation ------------------------------------------------------
    if cfg.orientation_check or cfg.force.get("orientation"):
        try:
            rot, sc = estimate_orientation(cur, cfg.lang)
        except Exception as e:                      # Tesseract missing etc.
            rot, sc = 0, {"error": str(e)[:60]}
        if rot and _decide(cfg, "orientation", True):
            cur = np.ascontiguousarray(np.rot90(cur, rot // 90))
            steps.append(Step("orientation_fix", True,
                              f"page was rotated; turned {rot} deg (readable words per orientation: {sc})"))
            stages["9b_orientation"] = cur
        else:
            steps.append(Step("orientation_fix", False, f"page already upright (readable words: {sc})"))

    # 10. sharpen ----------------------------------------------------------
    sharp_before = sharpness(cur)
    amount = 1.5 if sharp_before < 150 else 0.8
    if denoised:
        amount = min(amount, 0.4)      # sharpening would re-amplify the residual grain
    if _decide(cfg, "sharpen", sharp_before < 150):
        cur = unsharp_mask(cur, 1.2, amount)
        steps.append(Step("unsharp_mask", True,
                          f"stroke sharpening, amount {amount} (Laplacian var {sharp_before:.0f})"))
        stages["10_sharpen"] = cur
    else:
        steps.append(Step("unsharp_mask", False, f"Laplacian var {sharp_before:.0f} (softness threshold 150)"))
    enhanced = cur

    # 11. binarise ---------------------------------------------------------
    binary = binarize(enhanced, cfg)
    method = "global threshold" if cfg.binarize_method == "otsu" else "local threshold"
    steps.append(Step(f"binarize_{cfg.binarize_method}", True, f"separate ink from paper using a {method}"))
    stages["11_binary"] = binary

    return PipelineResult(gray, enhanced, binary, diag, steps, stages)


# --------------------------------------------------------------------------- #
# OCR + metrics
# --------------------------------------------------------------------------- #
def check_ocr(lang: str) -> None:
    """Fail early with an actionable message if the requested OCR data is missing."""
    try:
        import pytesseract
        available = set(pytesseract.get_languages())
    except ImportError as error:
        raise RuntimeError("Install pytesseract using requirements.txt.") from error
    except (OSError, pytesseract.TesseractError) as error:
        raise RuntimeError("Install the Tesseract OCR engine and put it on PATH.") from error
    missing = set(lang.split("+")) - available
    if missing:
        raise RuntimeError(f"Install Tesseract language data for: {', '.join(sorted(missing))}.")


def _ocr_once(img: np.ndarray, lang: str, psm: int) -> dict:
    import pytesseract
    data = pytesseract.image_to_data(img, lang=lang, config=f"--oem 3 --psm {psm}",
                                     output_type=pytesseract.Output.DICT)
    lines: dict[tuple, list[str]] = {}
    confs, words = [], []
    for i, t in enumerate(data["text"]):
        t = t.strip()
        c = float(data["conf"][i])
        if not t or c < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(t)
        confs.append(c)
        words.append(t)
    out, prev = [], None
    for key in sorted(lines):
        if prev is not None and key[:2] != prev[:2]:
            out.append("")
        out.append(" ".join(lines[key]))
        prev = key
    clean = [w for w in words if len(re.sub(r"[^\w]", "", w, flags=re.UNICODE)) >= 2
             and re.sub(r"[^\w]", "", w, flags=re.UNICODE).isalpha()]
    return {
        "text": "\n".join(out),
        "n_words": len(words),
        "mean_conf": float(np.mean(confs)) if confs else 0.0,
        "clean_word_ratio": (len(clean) / len(words)) if words else 0.0,
        "psm": psm,
    }


def ocr_image(img: np.ndarray, lang: str = "eng", psm: int | str = "auto") -> dict:
    """Run Tesseract and return text + confidence statistics.

    psm="auto" runs page-segmentation modes 3 (automatic layout) and 6 (single
    block) and keeps the one that yields more well-formed words.  Mode 3 is
    sometimes brittle (it can return 0 words on a readable photo of a book
    spread); the SAME rule is applied to raw and enhanced images, so the
    comparison stays fair."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if psm != "auto":
        return _ocr_once(img, lang, int(psm))
    a, b = _ocr_once(img, lang, 3), _ocr_once(img, lang, 6)
    good = lambda r: r["n_words"] * r["clean_word_ratio"]
    return b if good(b) > good(a) else a


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _lev(a, b):
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:                       # pure-python fallback
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def cer(pred: str, ref: str) -> float:
    pred, ref = _norm(pred), _norm(ref)
    return _lev(pred, ref) / max(len(ref), 1)


def wer(pred: str, ref: str) -> float:
    p, r = _norm(pred).split(), _norm(ref).split()
    return _lev(p, r) / max(len(r), 1)


def evaluate_image(path: str | Path, cfg: Config | None = None, gt_text: str | None = None) -> dict:
    """Full per-image evaluation: pipeline + OCR on raw / gray / binary."""
    cfg = cfg or Config()
    bgr = load_image(path)
    res = run_pipeline(bgr, cfg)
    raw = ocr_image(bgr, cfg.lang, cfg.psm)
    g = ocr_image(res.enhanced, cfg.lang, cfg.psm)
    b = ocr_image(res.binary, cfg.lang, cfg.psm)
    row = {"original": bgr, "result": res, "raw_ocr": raw, "gray_ocr": g, "bin_ocr": b}
    if gt_text is not None:
        row["cer"] = {k: cer(v["text"], gt_text) for k, v in
                      (("raw", raw), ("gray", g), ("binary", b))}
        row["wer"] = {k: wer(v["text"], gt_text) for k, v in
                      (("raw", raw), ("gray", g), ("binary", b))}
    return row
