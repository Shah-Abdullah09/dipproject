from __future__ import annotations

import tkinter as tk
from tkinter import ttk


class LabeledCombobox(ttk.Frame):
    def __init__(self, master, label_text: str, values: list[str], default: str):
        super().__init__(master)
        ttk.Label(self, text=label_text).pack(side=tk.LEFT, padx=(0, 8))
        self.var = tk.StringVar(value=default)
        self.box = ttk.Combobox(self, textvariable=self.var, values=values, state="readonly", width=20)
        self.box.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def get(self) -> str:
        return self.var.get()

    def set_state(self, state: str) -> None:
        self.box.configure(state=state)


class LabeledScale(ttk.Frame):
    def __init__(self, master, label_text: str, start: float, end: float, default: float, step: float = 1.0):
        super().__init__(master)
        ttk.Label(self, text=label_text).pack(side=tk.LEFT, padx=(0, 8))
        self.var = tk.DoubleVar(value=default)
        self.scale = ttk.Scale(self, variable=self.var, from_=start, to=end)
        self.scale.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.value_label = ttk.Label(self, width=8, text=f"{default:.3f}")
        self.value_label.pack(side=tk.LEFT, padx=(8, 0))
        self.step = step
        self.var.trace_add("write", self._on_change)

    def _on_change(self, *_):
        v = round(self.var.get() / self.step) * self.step
        self.value_label.config(text=f"{v:.3f}")

    def get(self) -> float:
        return round(self.var.get() / self.step) * self.step

    def set_state(self, state: str) -> None:
        self.scale.configure(state=state)
