from __future__ import annotations

import sys
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image, ImageTk

sys.path.append(str(Path(__file__).resolve().parents[1]))

from gui.widgets import LabeledCombobox, LabeledScale
from src.noise import apply_noise
from src.metrics import evaluate_pair
from src.filters import (
    adjust_brightness_contrast,
    gaussian_filter,
    mean_filter,
    median_filter,
    morphological,
    sharpen_unsharp,
)
from src.frequency_domain import apply_frequency_filter
from src.histogram import clahe, compare_contrast, contrast_stretch, equalize_hist
from src.edge_detection import canny_edges, laplacian_edges, sobel_edges
from src.utils import ensure_gray


class MedicalImageEnhancementApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Medical Image Enhancement and Analysis System")
        self.geometry("1280x840")

        self.input_path: Path | None = None
        self.original: np.ndarray | None = None
        self.processed: np.ndarray | None = None
        self.aux_view: np.ndarray | None = None
        self.last_operation: str = ""

        self._build_controls()
        self._build_views()
        self._set_param_states()

    def _build_controls(self) -> None:
        panel = ttk.Frame(self, padding=10)
        panel.pack(side=tk.TOP, fill=tk.X)

        top_row = ttk.Frame(panel)
        top_row.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top_row, text="Load Image", command=self.load_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_row, text="Apply", command=self.apply_pipeline).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_row, text="Save Result", command=self.save_output).pack(side=tk.LEFT, padx=5)

        self.operation_map: dict[str, str] = {
            # Spatial (minimum 2 required)
            "Gaussian Filter (Spatial)": "gaussian",
            "Median Filter (Spatial)": "median",
            "Mean Filter (Spatial)": "mean",
            "Morphology: Erosion": "morph_erode",
            "Morphology: Dilation": "morph_dilate",
            "Morphology: Opening": "morph_open",
            "Morphology: Closing": "morph_close",
            "Sharpen (Unsharp Mask)": "sharpen",
            "Contrast Stretching": "contrast_stretch",
            # Histogram analysis
            "Histogram Equalization": "hist_eq",
            "CLAHE (Adaptive Hist Eq)": "clahe",
            # Frequency domain (mandatory)
            "FFT Spectrum (View)": "fft_spectrum",
            "FFT Low-pass Filter": "fft_lowpass",
            "FFT Gaussian Low-pass Filter": "fft_glpf",
            "FFT High-pass Filter": "fft_highpass",
            # Edge detection (minimum 1 required)
            "Sobel Edges": "sobel",
            "Canny Edges": "canny",
            "Laplacian Edges": "laplacian",
        }

        self.operation_box = LabeledCombobox(
            top_row,
            "Operation",
            list(self.operation_map.keys()),
            "Gaussian Filter (Spatial)",
        )
        self.operation_box.pack(side=tk.LEFT, padx=10)
        self.operation_box.var.trace_add("write", lambda *_: self._set_param_states())

        self.noise_box = LabeledCombobox(
            top_row,
            "Noise",
            ["none", "gaussian", "salt_pepper", "speckle"],
            "none",
        )
        self.noise_box.pack(side=tk.LEFT, padx=10)

        bottom_row = ttk.Frame(panel)
        bottom_row.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))

        self.noise_level = LabeledScale(bottom_row, "Noise Level", 0.001, 40.0, 10.0, step=0.001)
        self.noise_level.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.kernel = LabeledScale(bottom_row, "Kernel", 3, 15, 3, step=2)
        self.kernel.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.radius = LabeledScale(bottom_row, "FFT Radius", 5, 128, 30, step=1)
        self.radius.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.amount = LabeledScale(bottom_row, "Strength", 0.0, 2.0, 1.0, step=0.05)
        self.amount.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.clip_limit = LabeledScale(bottom_row, "CLAHE Clip", 0.1, 5.0, 2.0, step=0.1)
        self.clip_limit.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        third_row = ttk.Frame(panel)
        third_row.pack(side=tk.TOP, fill=tk.X, pady=(8, 0))

        self.canny_t1 = LabeledScale(third_row, "Canny T1", 0, 255, 50, step=1)
        self.canny_t1.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.canny_t2 = LabeledScale(third_row, "Canny T2", 1, 255, 150, step=1)
        self.canny_t2.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.brightness = LabeledScale(third_row, "Brightness", -100, 100, 0, step=1)
        self.brightness.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self.contrast = LabeledScale(third_row, "Contrast", 0.5, 2.0, 1.0, step=0.05)
        self.contrast.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(panel, textvariable=self.status_var).pack(side=tk.TOP, anchor="w", pady=(8, 0))

    def _build_views(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(0, weight=3)
        root.grid_rowconfigure(1, weight=2)

        # Top: side-by-side original vs processed
        left = ttk.LabelFrame(root, text="Original")
        left.grid(row=0, column=0, sticky="nsew", padx=6, pady=6)
        right = ttk.LabelFrame(root, text="Processed / Output")
        right.grid(row=0, column=1, sticky="nsew", padx=6, pady=6)

        self.original_label = ttk.Label(left)
        self.original_label.pack(fill=tk.BOTH, expand=True)
        self.processed_label = ttk.Label(right)
        self.processed_label.pack(fill=tk.BOTH, expand=True)

        # Bottom-left: histogram comparison
        hist = ttk.LabelFrame(root, text="Histogram (Original vs Processed)")
        hist.grid(row=1, column=0, sticky="nsew", padx=6, pady=6)
        self.hist_fig = Figure(figsize=(5, 3), dpi=100)
        self.hist_ax = self.hist_fig.add_subplot(111)
        self.hist_canvas = FigureCanvasTkAgg(self.hist_fig, master=hist)
        self.hist_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Bottom-right: auxiliary (Edges or Frequency Spectrum) + metrics
        aux = ttk.LabelFrame(root, text="Edges / Frequency Spectrum")
        aux.grid(row=1, column=1, sticky="nsew", padx=6, pady=6)
        aux.grid_rowconfigure(0, weight=3)
        aux.grid_rowconfigure(1, weight=1)
        aux.grid_columnconfigure(0, weight=1)

        self.aux_label = ttk.Label(aux)
        self.aux_label.grid(row=0, column=0, sticky="nsew")

        metrics = ttk.Frame(aux)
        metrics.grid(row=1, column=0, sticky="nsew", pady=(6, 0))

        self.metric_vars = {
            "mse": tk.StringVar(value="MSE: -"),
            "psnr": tk.StringVar(value="PSNR: -"),
            "ssim": tk.StringVar(value="SSIM: -"),
            "contrast": tk.StringVar(value="Contrast (std): -"),
            "time": tk.StringVar(value="Time: -"),
        }

        for key in ["mse", "psnr", "ssim", "contrast", "time"]:
            ttk.Label(metrics, textvariable=self.metric_vars[key]).pack(side=tk.LEFT, padx=8)

    def load_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")],
        )
        if not path:
            return
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            messagebox.showerror("Error", "Could not load image")
            return
        self.input_path = Path(path)
        self.original = ensure_gray(img)
        self.processed = None
        self.aux_view = None
        self.last_operation = ""
        self.status_var.set(f"Loaded: {self.input_path.name}")
        self._show_image(self.original_label, self.original)
        self._clear_image(self.processed_label)
        self._clear_image(self.aux_label)
        self._clear_histogram()
        self._update_metrics(None, None, None, None)

    def apply_pipeline(self) -> None:
        if self.original is None:
            messagebox.showwarning("Warning", "Load an image first")
            return

        operation_label = self.operation_box.get()
        op = self.operation_map.get(operation_label, "gaussian")
        noise_type = self.noise_box.get()
        noise_level = float(self.noise_level.get())
        kernel = int(self.kernel.get())
        radius = int(self.radius.get())
        strength = float(self.amount.get())
        clip = float(self.clip_limit.get())
        t1 = int(self.canny_t1.get())
        t2 = int(self.canny_t2.get())
        brightness = float(self.brightness.get())
        contrast = float(self.contrast.get())

        # Prepare input image (optional brightness/contrast, optional synthetic noise)
        try:
            working = adjust_brightness_contrast(self.original, brightness=brightness, contrast=contrast)

            if noise_type != "none":
                if noise_type == "salt_pepper":
                    noise_level = min(max(noise_level / 100.0, 0.001), 0.5)
                elif noise_type == "speckle":
                    noise_level = min(max(noise_level / 1000.0, 0.0001), 0.2)
                working = apply_noise(working, noise_type, noise_level)

            start = time.perf_counter()
            aux: np.ndarray | None = None

            if op == "gaussian":
                out = gaussian_filter(working, ksize=kernel)
            elif op == "median":
                out = median_filter(working, ksize=kernel)
            elif op == "mean":
                out = mean_filter(working, ksize=kernel)
            elif op.startswith("morph_"):
                morph = op.replace("morph_", "")
                out = morphological(working, morph, ksize=kernel, iterations=1)
            elif op == "sharpen":
                out = sharpen_unsharp(working, ksize=max(3, kernel), amount=strength)
            elif op == "contrast_stretch":
                out = contrast_stretch(working)
            elif op == "hist_eq":
                out = equalize_hist(working)
            elif op == "clahe":
                out = clahe(working, clip_limit=clip)
            elif op == "sobel":
                out = sobel_edges(working, ksize=kernel)
                aux = out
            elif op == "canny":
                out = canny_edges(working, threshold1=t1, threshold2=t2, aperture_size=kernel)
                aux = out
            elif op == "laplacian":
                out = laplacian_edges(working, ksize=kernel)
                aux = out
            elif op == "fft_spectrum":
                out, spectrum = apply_frequency_filter(working, "spectrum", radius=radius)
                aux = spectrum
            elif op == "fft_lowpass":
                out, spectrum = apply_frequency_filter(working, "lowpass", radius=radius)
                aux = spectrum
            elif op == "fft_glpf":
                out, spectrum = apply_frequency_filter(working, "gaussian_lowpass", radius=radius)
                aux = spectrum
            elif op == "fft_highpass":
                out, spectrum = apply_frequency_filter(working, "highpass", radius=radius)
                aux = spectrum
            else:
                raise ValueError(f"Unsupported operation: {operation_label}")

            elapsed = time.perf_counter() - start
        except Exception as exc:
            messagebox.showerror("Error", str(exc))
            return

        self.processed = ensure_gray(out)
        self.aux_view = aux
        self.last_operation = op

        self._show_image(self.processed_label, self.processed)
        if self.aux_view is not None:
            self._show_image(self.aux_label, self.aux_view)
        else:
            self._clear_image(self.aux_label)

        self._update_histogram(self.original, self.processed)

        # Quantitative metrics: similarity to original (reference)
        try:
            scores = evaluate_pair(self.original, self.processed)
        except Exception:
            scores = None

        contrast_info = compare_contrast(self.original, self.processed)
        self._update_metrics(scores, contrast_info, elapsed, operation_label)
        self.status_var.set(f"Applied: {operation_label} ({elapsed:.3f}s)")

    def save_output(self) -> None:
        if self.processed is None:
            messagebox.showwarning("Warning", "No result to save")
            return

        default_name = "processed.png"
        if self.input_path is not None:
            stem = self.input_path.stem
            suffix = self.last_operation or "processed"
            default_name = f"{stem}_{suffix}.png"

        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
            initialfile=default_name,
        )
        if not path:
            return
        cv2.imwrite(path, self.processed)
        messagebox.showinfo("Saved", f"Saved output image to:\n{path}")

    def _set_param_states(self) -> None:
        """Enable/disable controls depending on selected operation."""

        op = self.operation_map.get(self.operation_box.get(), "gaussian")

        def enable(widget, on: bool) -> None:
            widget.set_state("normal" if on else "disabled")

        # Defaults
        enable(self.kernel, op not in {"fft_spectrum", "fft_lowpass", "fft_highpass"})
        enable(self.radius, op in {"fft_spectrum", "fft_lowpass", "fft_highpass"})
        enable(self.amount, op in {"sharpen"})
        enable(self.clip_limit, op in {"clahe"})
        enable(self.canny_t1, op in {"canny"})
        enable(self.canny_t2, op in {"canny"})

    @staticmethod
    def _fit_size(img: np.ndarray, max_w: int, max_h: int) -> tuple[int, int]:
        h, w = img.shape[:2]
        scale = min(max_w / max(1, w), max_h / max(1, h))
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        return new_w, new_h

    @classmethod
    def _show_image(cls, widget: ttk.Label, img: np.ndarray) -> None:
        if img is None:
            cls._clear_image(widget)
            return

        if img.ndim == 2:
            pil = Image.fromarray(img)
        else:
            bgr = img
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)

        max_w = max(200, int(widget.winfo_width() or 560))
        max_h = max(200, int(widget.winfo_height() or 420))
        new_w, new_h = cls._fit_size(np.array(pil), max_w, max_h)
        pil = pil.resize((new_w, new_h), Image.Resampling.BILINEAR)

        tk_img = ImageTk.PhotoImage(pil)
        widget.configure(image=tk_img)
        widget.image = tk_img

    @staticmethod
    def _clear_image(widget: ttk.Label) -> None:
        widget.configure(image="")
        widget.image = None

    def _clear_histogram(self) -> None:
        self.hist_ax.clear()
        self.hist_ax.set_xlabel("Pixel Value")
        self.hist_ax.set_ylabel("Count")
        self.hist_ax.grid(alpha=0.3)
        self.hist_canvas.draw_idle()

    def _update_histogram(self, original: np.ndarray, processed: np.ndarray) -> None:
        self.hist_ax.clear()
        self.hist_ax.hist(original.ravel(), bins=64, alpha=0.5, label="Original")
        self.hist_ax.hist(processed.ravel(), bins=64, alpha=0.5, label="Processed")
        self.hist_ax.set_xlabel("Pixel Value")
        self.hist_ax.set_ylabel("Count")
        self.hist_ax.legend()
        self.hist_ax.grid(alpha=0.3)
        self.hist_canvas.draw_idle()

    def _update_metrics(
        self,
        scores: dict[str, float] | None,
        contrast_info: dict[str, float] | None,
        elapsed: float | None,
        op_label: str | None,
    ) -> None:
        if scores is None:
            self.metric_vars["mse"].set("MSE: -")
            self.metric_vars["psnr"].set("PSNR: -")
            self.metric_vars["ssim"].set("SSIM: -")
        else:
            self.metric_vars["mse"].set(f"MSE: {scores['mse']:.2f}")
            self.metric_vars["psnr"].set(f"PSNR: {scores['psnr']:.2f}")
            self.metric_vars["ssim"].set(f"SSIM: {scores['ssim']:.3f}")

        if contrast_info is None:
            self.metric_vars["contrast"].set("Contrast (std): -")
        else:
            self.metric_vars["contrast"].set(
                f"Contrast std: {contrast_info['std_before']:.1f}→{contrast_info['std_after']:.1f}"
            )

        if elapsed is None:
            self.metric_vars["time"].set("Time: -")
        else:
            name = f" ({op_label})" if op_label else ""
            self.metric_vars["time"].set(f"Time{name}: {elapsed:.3f}s")


if __name__ == "__main__":
    app = MedicalImageEnhancementApp()
    app.mainloop()
