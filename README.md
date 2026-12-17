# Book-page enhancement and OCR

The project uses OpenCV, NumPy and SciPy to enhance photographed pages, Tesseract to extract text, and Gradio to compare the original and processed page.

## Team

- Fares Ahmed
- Nourhan adel
- Soad mohamed
- Ali Yasser
- Haitham Mohamed Nour

The [technical report](Computer%20Vision%20Final%20Project%20Report%20-%20Updated.pdf) documents the pipeline, evaluation, and failure cases.

## Run the project

Install Python and Tesseract OCR with English data. Add Tesseract to your PATH and verify the installation with `tesseract --list-langs`. The Windows fallback also looks in the standard Tesseract installation folders. To use Arabic, install the `ara` language data.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe gui_app.py
```

Open the local URL printed by Gradio. Upload a page and select **Run pipeline**. The app shows the side-by-side comparison, separate grayscale and binary images, copyable OCR text and the reasons each processing step ran or was skipped.

## Run the included examples

```powershell
.venv\Scripts\python.exe batch_run.py --input test_data/images --gt test_data/ground_truth --output rerun/smoke_test
```

`test_data/` supplies nine rendered pages with reference transcripts. You can also upload those images in the GUI. The evaluation notebook requires the course dataset and the corresponding batch outputs. The report describes that evaluation and the results are summarized below.

## Course evaluation results

| Metric | Original | Enhanced grayscale | Binary |
| --- | ---: | ---: | ---: |
| Mean OCR confidence across 143 images | 57.04 | 65.36 | 59.60 |
| Mean OCR words per image | 439.5 | 514.0 | 544.1 |
| Mean CER on five reference photos | 35.64% | 11.48% | 14.69% |
| Mean WER on five reference photos | 50.47% | 21.05% | 28.62% |

Grayscale enhancement increased OCR confidence on 95 of the 143 images. No main image triggered Gaussian denoising, median denoising or notch filtering on this run. All five images in each controlled noise category triggered the corresponding filter. Those counts come from each run's `steps.csv`.
