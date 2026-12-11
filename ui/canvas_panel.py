"""Drawing canvas panel for on-screen digit input."""

from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox
from typing import Callable, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageTk

from inference.preprocessor import segment_digits

class CanvasPanel(tk.Frame):
    """Tkinter panel with a drawing canvas for mouse/touch digit input."""

    CANVAS_SIZE = 280

    def __init__(
        self,
        parent: tk.Widget,
        on_predict: Optional[Callable] = None,
        on_sequence: Optional[Callable] = None,
        on_clear: Optional[Callable] = None,
        **kwargs,
    ):
        """
        Args:
            parent: Parent Tkinter widget.
            on_predict: Callable invoked with a PIL.Image when recognition
                        is triggered.  Signature: ``callback(image: PIL.Image)``.
            on_sequence: Callable for multi-digit parsing.
            on_clear: Callable invoked when the canvas is cleared or empty.
        """
        super().__init__(parent, bg="#0D0D10", **kwargs)
        self._on_predict = on_predict
        self._on_sequence = on_sequence
        self._on_clear = on_clear
        self._auto_recognize = tk.BooleanVar(value=True)
        self._brush_size = tk.IntVar(value=14)
        self._prev_x: Optional[int] = None
        self._prev_y: Optional[int] = None

        # PIL image backing the canvas for pixel-accurate export
        self._pil_image = Image.new("L", (self.CANVAS_SIZE, self.CANVAS_SIZE), 255)
        self._pil_draw = ImageDraw.Draw(self._pil_image)
        
        self._undo_stack: List[Tuple[Image.Image, int]] = []
        self._max_undo = 10
        self._canvas_photo: Optional[ImageTk.PhotoImage] = None
        self._stroke_count: int = 0
        self._show_grid = tk.BooleanVar(value=False)

        self._build_ui()

    # UI construction

    def _build_ui(self) -> None:
        # Controls row
        controls = tk.Frame(self, bg="#0D0D10")
        controls.pack(fill=tk.X, padx=8, pady=(8, 0))

        tk.Label(
            controls, text="Brush:", bg="#0D0D10", fg="#F3F4F6", font=("Helvetica", 10)
        ).pack(side=tk.LEFT)

        tk.Scale(
            controls,
            variable=self._brush_size,
            from_=8,
            to=24,
            orient=tk.HORIZONTAL,
            bg="#0D0D10",
            fg="#F3F4F6",
            highlightthickness=0,
            length=100,
        ).pack(side=tk.LEFT, padx=(2, 8))

        tk.Checkbutton(
            controls,
            text="Auto-recognize",
            variable=self._auto_recognize,
            bg="#0D0D10",
            fg="#F3F4F6",
            selectcolor="#26262B",
            activebackground="#0D0D10",
            font=("Helvetica", 10),
        ).pack(side=tk.LEFT)

        tk.Checkbutton(
            controls,
            text="Grid",
            variable=self._show_grid,
            command=self._toggle_grid,
            bg="#0D0D10",
            fg="#F3F4F6",
            selectcolor="#26262B",
            activebackground="#0D0D10",
            font=("Helvetica", 10),
        ).pack(side=tk.LEFT, padx=(4, 0))

        tk.Button(
            controls,
            text="Undo",
            command=self.undo_stroke,
            bg="#F59E0B",
            fg="#FFFFFF",
            relief=tk.FLAT,
            font=("Helvetica", 10, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=4)

        tk.Button(
            controls,
            text="Clear",
            command=self.clear,
            bg="#EF4444",
            fg="#FFFFFF",
            relief=tk.FLAT,
            font=("Helvetica", 10, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=4)

        tk.Button(
            controls,
            text="Recognize",
            command=self.predict_canvas,
            bg="#10B981",
            fg="#FFFFFF",
            relief=tk.FLAT,
            font=("Helvetica", 10, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=4)

        tk.Button(
            controls,
            text="Save",
            command=self.save_image,
            bg="#3B82F6",
            fg="#FFFFFF",
            relief=tk.FLAT,
            font=("Helvetica", 10, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=4)

        # Drawing canvas
        self._canvas = tk.Canvas(
            self,
            width=self.CANVAS_SIZE,
            height=self.CANVAS_SIZE,
            bg="white",
            cursor="crosshair",
            highlightthickness=2,
            highlightbackground="#26262B",
        )
        self._canvas.pack(padx=8, pady=8)

        # Bind drawing events
        self._canvas.bind("<B1-Motion>", self._on_draw)
        self._canvas.bind("<ButtonRelease-1>", self._on_release)
        self._canvas.bind("<Button-1>", self._on_press)
        self._canvas.bind("<Button-3>", self._on_press)  # right-click start
        self._canvas.bind("<B3-Motion>", self._on_erase)  # right-click = erase
        
        # Shortcut bindings
        top = self.winfo_toplevel()
        top.bind("<Control-z>", self._on_ctrl_z_event)
        top.bind("<Control-s>", self._on_ctrl_s_event)
        top.bind("<Return>", self._on_return_event)
        top.bind("<Delete>", self._on_delete_event)
        top.bind("<BackSpace>", self._on_delete_event)

        # Status bar: stroke count
        status_bar = tk.Frame(self, bg="#0D0D10")
        status_bar.pack(fill=tk.X, padx=8, pady=(0, 4))

        self._stroke_label = tk.Label(
            status_bar,
            text="Strokes: 0",
            bg="#0D0D10",
            fg="#9CA3AF",
            font=("Helvetica", 9),
        )
        self._stroke_label.pack(side=tk.LEFT)

    def _on_ctrl_z_event(self, event) -> None:
        if self.winfo_ismapped():
            self.undo_stroke()

    def _on_ctrl_s_event(self, event) -> None:
        if self.winfo_ismapped():
            self.save_image()

    def _on_return_event(self, event) -> None:
        if self.winfo_ismapped():
            self.predict_canvas()

    def _on_delete_event(self, event) -> None:
        if self.winfo_ismapped():
            self.clear()

    # Drawing event handlers

    def _push_undo(self) -> None:
        self._undo_stack.append((self._pil_image.copy(), self._stroke_count))
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)

    def _draw_segment(self, x: int, y: int, size: int, canvas_color: str, pil_color: int) -> None:
        """Draw a smooth round stroke from (_prev_x, _prev_y) to (x, y)."""
        r = size // 2
        self._canvas.create_oval(x - r, y - r, x + r, y + r, fill=canvas_color, outline="")
        self._pil_draw.ellipse([x - r, y - r, x + r, y + r], fill=pil_color)
        if self._prev_x is not None and self._prev_y is not None:
            self._canvas.create_line(
                self._prev_x, self._prev_y, x, y,
                fill=canvas_color, width=size, capstyle=tk.ROUND, smooth=True,
            )
            self._pil_draw.line(
                [(self._prev_x, self._prev_y), (x, y)],
                fill=pil_color, width=size,
            )

    def _on_press(self, event: tk.Event) -> None:
        self._push_undo()
        self._prev_x = event.x
        self._prev_y = event.y
        self._stroke_count += 1
        self._stroke_label.config(text=f"Strokes: {self._stroke_count}")

    def _on_draw(self, event: tk.Event) -> None:
        """Draw a smooth stroke following the mouse."""
        self._draw_segment(event.x, event.y, self._brush_size.get(), "black", 0)
        self._prev_x = event.x
        self._prev_y = event.y

    def _on_erase(self, event: tk.Event) -> None:
        """Erase (draw white) on right-click drag."""
        self._draw_segment(event.x, event.y, self._brush_size.get() * 2, "white", 255)
        self._prev_x = event.x
        self._prev_y = event.y

    def _on_release(self, _: tk.Event) -> None:
        self._prev_x = None
        self._prev_y = None
        if self._auto_recognize.get():
            self.predict_canvas()

    # Public API

    def clear(self) -> None:
        """Clear the canvas and reset the PIL backing image."""
        self._push_undo()

        self._canvas.delete("all")
        self._pil_image = Image.new("L", (self.CANVAS_SIZE, self.CANVAS_SIZE), 255)
        self._pil_draw = ImageDraw.Draw(self._pil_image)
        self._stroke_count = 0
        self._stroke_label.config(text="Strokes: 0")
        if self._show_grid.get():
            self._draw_grid()
        if self._on_clear is not None:
            self._on_clear()

    def get_canvas_image(self) -> Image.Image:
        """Return the current canvas content as a 280x280 grayscale PIL image."""
        return self._pil_image.copy()

    def predict_canvas(self) -> None:
        """Capture canvas content and invoke the prediction callback."""
        if self._pil_image.getextrema() == (255, 255):
            if self._on_clear is not None:
                self._on_clear()
            return

        img = self.get_canvas_image()
        rois = segment_digits(img)

        if len(rois) > 1 and self._on_sequence is not None:
            self._on_sequence(rois)
        elif self._on_predict is not None:
            self._on_predict(img)

    def save_image(self) -> None:
        """Prompt to save the current canvas drawing to a file."""
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg"), ("All Files", "*.*")],
            title="Save Image As"
        )
        if file_path:
            try:
                self.get_canvas_image().save(file_path)
                messagebox.showinfo("Success", f"Image saved to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image:\n{e}")

    def undo_stroke(self) -> None:
        """Undo the last drawing stroke."""
        if not self._undo_stack:
            return

        prev_img, prev_strokes = self._undo_stack.pop()
        self._pil_image = prev_img
        self._pil_draw = ImageDraw.Draw(self._pil_image)
        self._stroke_count = prev_strokes
        self._stroke_label.config(text=f"Strokes: {self._stroke_count}")

        self._canvas.delete("all")
        self._canvas_photo = ImageTk.PhotoImage(self._pil_image)
        self._canvas.create_image(0, 0, image=self._canvas_photo, anchor=tk.NW)
        if self._show_grid.get():
            self._draw_grid()

        if self._auto_recognize.get():
            self.predict_canvas()

    # Grid overlay helpers

    def _toggle_grid(self) -> None:
        """Show or hide the alignment grid on the canvas."""
        if self._show_grid.get():
            self._draw_grid()
        else:
            self._canvas.delete("grid_line")

    def _draw_grid(self) -> None:
        """Draw a light alignment grid on the canvas."""
        self._canvas.delete("grid_line")
        step = self.CANVAS_SIZE // 4
        color = "#D1D5DB"
        for i in range(1, 4):
            # Vertical lines
            x = i * step
            self._canvas.create_line(
                x, 0, x, self.CANVAS_SIZE, fill=color, dash=(2, 4), tags="grid_line"
            )
            # Horizontal lines
            y = i * step
            self._canvas.create_line(
                0, y, self.CANVAS_SIZE, y, fill=color, dash=(2, 4), tags="grid_line"
            )
