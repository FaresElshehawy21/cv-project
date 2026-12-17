"""
gui_app.py - Phase 4: interactive GUI (Gradio, runs in your browser).

    pip install -r requirements.txt
    python gui_app.py            # then open the printed http://127.0.0.1:7860

Upload any book page -> the full pipeline + OCR runs -> original vs processed
images, the pipeline log (what was detected / applied and why) and the
extracted text in copyable boxes (raw OCR and enhanced OCR).
"""
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import numpy as np

from cvpipeline import Config, check_ocr, ocr_image, run_pipeline


def _textbox(label, lines=14):
    """Copy button kwarg differs between Gradio versions."""
    for kw in ({"buttons": ["copy"]}, {"show_copy_button": True}):
        try:
            return gr.Textbox(label=label, lines=lines, interactive=False, **kw)
        except TypeError:
            continue
    return gr.Textbox(label=label, lines=lines, interactive=False)


def process(image, lang, ocr_source, binarizer, auto_rotate=False):
    if image is None:
        return None, None, None, None, "", "", "Please upload an image first."
    try:
        check_ocr(lang)
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
        cfg = Config(lang=lang, ocr_input=ocr_source, binarize_method=binarizer, orientation_check=auto_rotate)
        res = run_pipeline(bgr, cfg)
        raw = ocr_image(bgr, lang, cfg.psm)
        src = res.enhanced if cfg.ocr_input == "gray" else res.binary
        enh = ocr_image(src, lang, cfg.psm)
    except (OSError, RuntimeError, cv2.error) as error:
        raise gr.Error(str(error)) from error

    # side-by-side comparison
    h = 700
    def fit(im):
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB) if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return cv2.resize(im, (max(1, round(im.shape[1] * h / im.shape[0])), h), interpolation=cv2.INTER_AREA)
    comp = np.hstack([fit(bgr), np.full((h, 8, 3), 128, np.uint8), fit(res.enhanced)])

    d = res.diagnostics
    log = ["### Symptoms measured",
           f"- size {d['width']}x{d['height']} (working resolution)",
           f"- illumination variation: {d['illum_range']*100:.0f}%   |   contrast range: {d['contrast_range']:.0f}",
           f"- Gaussian-noise sigma: {d['noise_sigma']:.1f}   |   impulse ratio: {d['impulse_ratio']:.4f}",
           f"- periodic-spike sharpness: x{d['periodic_score']:.0f}   |   skew: {d['skew_deg']:+.1f} deg",
           "", "### Pipeline steps"]
    for s in res.steps:
        log.append(f"- {'**APPLIED**' if s.applied else 'skipped'} `{s.name}` - {s.reason}")
    log += ["", "### OCR (Tesseract)",
            f"- raw image     : {raw['n_words']} words, mean confidence {raw['mean_conf']:.1f}",
            f"- processed image ({ocr_source}): {enh['n_words']} words, mean confidence {enh['mean_conf']:.1f}"]

    return (image, res.enhanced, res.binary, comp,
            raw["text"], enh["text"], "\n".join(log))


def build_ui():
    with gr.Blocks(title="Book-page enhancement + OCR") as demo:
        gr.Markdown("# Book-page enhancement and OCR\nUpload a page to compare the image and extracted text before and after enhancement.")
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Image(label="Upload page", type="numpy", image_mode="RGB", sources=["upload"])
                lang = gr.Dropdown([("English", "eng"), ("Arabic", "ara")], value="eng", label="OCR language")
                with gr.Accordion("Processing options", open=False):
                    src = gr.Radio([("Enhanced grayscale", "gray"), ("Binary", "binary")], value="gray", label="Image used for OCR")
                    binz = gr.Radio(["sauvola", "adaptive", "otsu"], value="sauvola", label="Binarisation method")
                    rot = gr.Checkbox(False, label="Detect page orientation (experimental)")
                btn = gr.Button("Run pipeline", variant="primary")
            with gr.Column(scale=2):
                comp = gr.Image(label="Original (left) and enhanced (right)", interactive=False)
        with gr.Tab("Extracted text"):
            with gr.Row():
                t_raw = _textbox("Original OCR")
                t_enh = _textbox("Processed OCR")
        with gr.Tab("Page images"):
            with gr.Row():
                o = gr.Image(label="Original", interactive=False)
                e = gr.Image(label="Enhanced grayscale", interactive=False)
                b = gr.Image(label="Binary", interactive=False)
        with gr.Tab("Pipeline details"):
            log = gr.Markdown()
        btn.click(process, [inp, lang, src, binz, rot], [o, e, b, comp, t_raw, t_enh, log])
    return demo


if __name__ == "__main__":
    build_ui().launch()
