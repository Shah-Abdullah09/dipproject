Medical Image Enhancement and Restoration (Classical DIP)

(A) Installation Steps (Windows / PowerShell)

1) Open PowerShell in the repository root (example: D:\DipProject)

2) Create and activate a virtual environment:

   python -m venv .venv
   .\.venv\Scripts\Activate.ps1

3) Install dependencies:

   pip install -r medical-image-enhancement\requirements.txt


(B) How to Run

1) Run the GUI (main deliverable):

   python medical-image-enhancement\main.py

   In the GUI:
   - Click Load Image
   - Select an Operation (Spatial / FFT / Histogram / Edges)
   - Adjust parameters (enabled sliders depend on operation)
   - Click Apply
   - Click Save Result to save the processed image

2) (Optional) Preprocess the dataset:

   python medical-image-enhancement\scripts\preprocess_dataset.py --dataset "Medical Image Dataset\Covid19-dataset" --output medical-image-enhancement\preprocessed --resize 256 --max-samples 1000

3) (Optional) Benchmark denoisers (creates CSV results):

   python medical-image-enhancement\scripts\benchmark_denoisers.py --dataset medical-image-enhancement\preprocessed\test --output medical-image-enhancement\benchmark_results --filters mean,gaussian,median,wiener,bilateral,freq_lowpass --noise-types gaussian,salt_pepper,speckle --noise-levels 10,20,30 --kernels 3 5 7 --max-images 50

4) (Optional) Generate plots from the benchmark CSV:

   python medical-image-enhancement\scripts\plot_benchmarks.py --metrics medical-image-enhancement\benchmark_results\metrics.csv --out medical-image-enhancement\graphs

5) (Optional) Generate the markdown report automatically:

   python medical-image-enhancement\scripts\generate_report.py --metrics medical-image-enhancement\benchmark_results\metrics.csv --summary medical-image-enhancement\benchmark_results\summary.csv --graphs medical-image-enhancement\graphs --output medical-image-enhancement\REPORT.md


(C) Expected Output

1) GUI outputs
- Processed images saved by the user . You choose the save location.

2) Benchmarking outputs (if you run the scripts)
- medical-image-enhancement\benchmark_results\metrics.csv
- medical-image-enhancement\benchmark_results\summary.csv
- medical-image-enhancement\benchmark_results\denoised\*.png
- medical-image-enhancement\benchmark_results\visuals\*.png

3) Graph outputs (if you run plot script)
- medical-image-enhancement\graphs\*.png

