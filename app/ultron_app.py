"""Ultron desktop app: type a request, get pictures.

Runs the trained diffusion model (exported to ONNX by export_onnx.py) with onnxruntime,
so it needs no PyTorch and no GPU.

    python app/ultron_app.py               # open the app
    python app/ultron_app.py --selftest D  # generate a few images into folder D without the UI and exit
"""

import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ultron.prompt import match_class, parse_request  # noqa: E402

MAX_IMAGES = 200
CHUNK = 16  # images denoised at once


def find_model() -> Path:
    """Prefer an ultron.onnx next to the .exe (so a retrained model can be dropped in), else the bundled one."""
    here = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    bundled = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    for folder in (here, bundled):
        if (folder / "ultron.onnx").exists():
            return folder / "ultron.onnx"
    raise FileNotFoundError("Couldn't find ultron.onnx. Run export_onnx.py first.")


class Engine:
    """DDIM sampling with classifier-free guidance, the numpy twin of ultron/diffusion.py."""

    def __init__(self, path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = os.cpu_count() or 4
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.class_names = json.loads(meta["class_names"])
        self.image_size = int(meta["image_size"])
        self.timesteps = int(meta.get("timesteps", 1000))
        self.epochs_trained = meta.get("epochs_trained", "")

        T, s = self.timesteps, 0.008
        x = np.linspace(0, T, T + 1, dtype=np.float64)
        ab = np.cos(((x / T) + s) / (1 + s) * math.pi / 2) ** 2
        ab = ab / ab[0]
        betas = np.minimum(1 - ab[1:] / ab[:-1], 0.999)
        self.alphas_bar = np.cumprod(1 - betas).astype(np.float32)

    def sample(self, label: int, n: int, steps: int, guidance: float, rng, on_step=None, cancelled=None):
        """Returns n images as uint8 arrays of shape (H, W, 3)."""
        S = self.image_size
        x = rng.standard_normal((n, 3, S, S)).astype(np.float32)
        labels = np.concatenate([np.full(n, label), np.full(n, len(self.class_names))]).astype(np.int64)
        times = np.linspace(self.timesteps - 1, 0, steps).astype(np.int64)

        for i, t in enumerate(times):
            if cancelled and cancelled():
                return None
            t_in = np.full(2 * n, t, dtype=np.int64)
            eps = self.sess.run(None, {"x": np.concatenate([x, x]), "t": t_in, "labels": labels})[0]
            eps_cond, eps_uncond = eps[:n], eps[n:]
            eps = eps_uncond + guidance * (eps_cond - eps_uncond)

            a_t = self.alphas_bar[t]
            a_prev = self.alphas_bar[times[i + 1]] if i + 1 < steps else np.float32(1.0)
            x0 = np.clip((x - np.sqrt(1 - a_t) * eps) / np.sqrt(a_t), -1, 1)
            eps = (x - np.sqrt(a_t) * x0) / np.sqrt(1 - a_t)
            x = (np.sqrt(a_prev) * x0 + np.sqrt(1 - a_prev) * eps).astype(np.float32)
            if on_step:
                on_step()

        x = np.clip((x + 1) / 2, 0, 1)
        return [(img.transpose(1, 2, 0) * 255).round().astype(np.uint8) for img in x]


def default_output_root() -> Path:
    pictures = Path.home() / "Pictures"
    return (pictures if pictures.is_dir() else Path.home()) / "Ultron"


def save_batch(images: list[Image.Image], subject: str, root: Path) -> Path:
    out = root / f"{subject.replace(' ', '_')}_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(images, 1):
        img.save(out / f"{i:04d}.png")
    cell, cols = 128, min(10, len(images))
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (cols * cell, rows * cell), "white")
    for i, img in enumerate(images):
        grid.paste(img.resize((cell, cell), Image.LANCZOS), ((i % cols) * cell, (i // cols) * cell))
    grid.save(out / "grid.png")
    return out


def selftest(out_dir: Path) -> int:
    """Headless check used by the build: load the model, draw every subject, build the window."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "selftest.log"
    try:
        engine = Engine(find_model())
        rng = np.random.default_rng(0)
        for label, name in enumerate(engine.class_names):
            imgs = engine.sample(label, 2, steps=10, guidance=3.0, rng=rng)
            for j, a in enumerate(imgs):
                Image.fromarray(a).save(out_dir / f"{name}_{j}.png")
        name = engine.class_names[-1]
        req = parse_request(f"Generate me 3 {name} pictures please")
        assert (req.count, match_class(req.subject, engine.class_names)) == (3, name), req
        import tkinter as tk

        root = tk.Tk()
        App(root, engine)
        root.update()
        root.destroy()
        log.write_text(f"OK: {len(engine.class_names)} subjects, model trained {engine.epochs_trained} epochs\n")
        return 0
    except Exception as e:  # noqa: BLE001
        import traceback

        log.write_text("FAILED\n" + traceback.format_exc())
        if sys.stderr:  # None in a windowed .exe
            print(traceback.format_exc(), file=sys.stderr)
        return 1


# ----------------------------------------------------------------------------- UI

BG, PANEL, TEXT, MUTED, ACCENT = "#14161c", "#1e212b", "#e8e9ee", "#9aa0b0", "#7c6cff"


class App:
    def __init__(self, root, engine: Engine):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root, self.engine = root, engine
        self.events = queue.Queue()
        self.photos = []  # keep references so Tk doesn't garbage-collect the images
        self.images: list[Image.Image] = []
        self.last_dir: Path | None = None
        self.busy = False
        self.cancel_flag = False

        root.title("Ultron – image generator")
        root.configure(bg=BG)
        root.geometry("980x720")
        root.minsize(640, 480)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, fieldbackground=PANEL, font=("Segoe UI", 10))
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=BG, foreground=MUTED)
        style.configure("Panel.TLabel", background=PANEL, foreground=MUTED)
        style.configure("Title.TLabel", background=BG, foreground=TEXT, font=("Segoe UI Semibold", 20))
        style.configure("TButton", background=PANEL, foreground=TEXT, borderwidth=0, padding=(12, 6))
        style.map("TButton", background=[("active", "#2a2e3b"), ("disabled", BG)],
                  foreground=[("disabled", "#555a68")])
        style.configure("Accent.TButton", background=ACCENT, foreground="white", font=("Segoe UI Semibold", 11),
                        padding=(18, 8))
        style.map("Accent.TButton", background=[("active", "#6a5af0"), ("disabled", "#3b3570")])
        style.configure("Chip.TButton", background=PANEL, foreground=TEXT, padding=(10, 3))
        style.configure("TEntry", fieldbackground=PANEL, foreground=TEXT, insertcolor=TEXT, padding=8)
        style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL, borderwidth=0)
        style.configure("Horizontal.TScale", background=BG, troughcolor=PANEL)
        style.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=TEXT, arrowcolor=TEXT)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", TEXT)],
                  selectbackground=[("readonly", PANEL)], selectforeground=[("readonly", TEXT)])
        style.configure("Vertical.TScrollbar", background="#2a2e3b", troughcolor=PANEL, arrowcolor=MUTED,
                        borderwidth=0)

        outer = ttk.Frame(root, padding=16)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Ultron", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="Describe what you want, e.g. “Generate me 20 star pictures”.",
                  style="Muted.TLabel").pack(anchor="w", pady=(0, 10))

        row = ttk.Frame(outer)
        row.pack(fill="x")
        self.prompt = tk.StringVar(value=f"Generate me 20 {engine.class_names[0]} pictures")
        entry = ttk.Entry(row, textvariable=self.prompt, font=("Segoe UI", 12))
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", lambda e: self.generate())
        entry.focus_set()
        self.go = ttk.Button(row, text="Generate", style="Accent.TButton", command=self.generate)
        self.go.pack(side="left", padx=(8, 0))

        chips = ttk.Frame(outer)
        chips.pack(fill="x", pady=(8, 0))
        ttk.Label(chips, text="Knows how to draw:", style="Muted.TLabel").pack(side="left", padx=(0, 6))
        for name in engine.class_names:
            ttk.Button(chips, text=name, style="Chip.TButton",
                       command=lambda n=name: self.pick(n)).pack(side="left", padx=2)

        opts = ttk.Frame(outer)
        opts.pack(fill="x", pady=(10, 0))
        self.steps = tk.IntVar(value=50)
        self.guidance = tk.DoubleVar(value=3.0)
        self.seed = tk.StringVar(value="")
        self.zoom = tk.IntVar(value=128)
        self._slider(opts, "Quality (steps)", self.steps, 10, 100, lambda v: f"{int(float(v))}")
        self._slider(opts, "Follow the prompt", self.guidance, 1.0, 7.0, lambda v: f"{float(v):.1f}")
        ttk.Label(opts, text="Seed").pack(side="left", padx=(12, 4))
        ttk.Entry(opts, textvariable=self.seed, width=8).pack(side="left")
        ttk.Label(opts, text="Size").pack(side="left", padx=(16, 4))
        size = ttk.Combobox(opts, values=[64, 96, 128, 192, 256], width=5, state="readonly", textvariable=self.zoom)
        size.pack(side="left")
        size.bind("<<ComboboxSelected>>", lambda e: self.show_gallery())

        prog = ttk.Frame(outer)
        prog.pack(fill="x", pady=(12, 6))
        self.bar = ttk.Progressbar(prog, mode="determinate")
        self.bar.pack(side="left", fill="x", expand=True)
        self.cancel_btn = ttk.Button(prog, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=(8, 0))
        self.status = tk.StringVar(value=f"Ready. Model trained for {engine.epochs_trained} epochs.")
        ttk.Label(outer, textvariable=self.status, style="Muted.TLabel").pack(anchor="w")

        gal = ttk.Frame(outer, style="Panel.TFrame")
        gal.pack(fill="both", expand=True, pady=(8, 8))
        self.canvas = tk.Canvas(gal, bg=PANEL, highlightthickness=0)
        scroll = ttk.Scrollbar(gal, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.show_gallery())
        self.canvas.bind_all("<MouseWheel>", lambda e: self.canvas.yview_scroll(int(-e.delta / 120), "units"))
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))
        self.canvas.bind("<Button-1>", self.on_click)

        bottom = ttk.Frame(outer)
        bottom.pack(fill="x")
        self.open_btn = ttk.Button(bottom, text="Open output folder", command=self.open_folder, state="disabled")
        self.open_btn.pack(side="left")
        self.save_btn = ttk.Button(bottom, text="Save all to…", command=self.save_all, state="disabled")
        self.save_btn.pack(side="left", padx=8)
        ttk.Label(bottom, text="Click a picture to save just that one.", style="Muted.TLabel").pack(side="right")

        self.root.after(50, self.poll)

    def _slider(self, parent, label, var, lo, hi, fmt):
        ttk = self.ttk
        ttk.Label(parent, text=label).pack(side="left", padx=(0, 4))
        shown = ttk.Label(parent, text=fmt(var.get()), width=4, style="Muted.TLabel")
        ttk.Scale(parent, from_=lo, to=hi, variable=var, length=120,
                  command=lambda v: shown.configure(text=fmt(v))).pack(side="left")
        shown.pack(side="left", padx=(4, 12))

    def pick(self, name):
        self.prompt.set(f"Generate me 20 {name} pictures")
        self.generate()

    # --------------------------------------------------------------- generation

    def generate(self):
        from tkinter import messagebox

        if self.busy:
            return
        try:
            req = parse_request(self.prompt.get())
        except ValueError:
            messagebox.showinfo("Ultron", "Tell me what to draw, e.g. “Generate me 10 heart pictures”.")
            return
        name = match_class(req.subject, self.engine.class_names)
        if name is None:
            messagebox.showinfo(
                "Ultron",
                f"Ultron hasn't learned to draw “{req.subject}” yet.\n\n"
                f"It knows: {', '.join(self.engine.class_names)}.")
            return
        count = min(req.count, MAX_IMAGES)
        seed_text = self.seed.get().strip()
        try:
            seed = int(seed_text) if seed_text else None
        except ValueError:
            messagebox.showinfo("Ultron", "The seed must be a whole number (or leave it empty for random).")
            return
        steps = int(self.steps.get())
        guidance = float(self.guidance.get())

        self.busy, self.cancel_flag = True, False
        self.images, self.photos = [], []
        self.canvas.delete("all")
        self.go.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        self.save_btn.configure(state="disabled")
        self.open_btn.configure(state="disabled")
        self.bar.configure(maximum=steps * math.ceil(count / CHUNK), value=0)
        capped = f" (capped at {MAX_IMAGES})" if count < req.count else ""
        self.status.set(f"Drawing {count} {name} picture(s){capped}…")
        threading.Thread(target=self.worker, args=(name, count, steps, guidance, seed), daemon=True).start()

    def worker(self, name, count, steps, guidance, seed):
        try:
            rng = np.random.default_rng(seed)
            label = self.engine.class_names.index(name)
            done = 0
            while done < count:
                n = min(CHUNK, count - done)
                imgs = self.engine.sample(label, n, steps, guidance, rng,
                                          on_step=lambda: self.events.put(("step",)),
                                          cancelled=lambda: self.cancel_flag)
                if imgs is None:
                    self.events.put(("cancelled",))
                    return
                done += n
                self.events.put(("images", [Image.fromarray(a) for a in imgs]))
            self.events.put(("done", name))
        except Exception as e:  # noqa: BLE001
            self.events.put(("error", str(e)))

    def poll(self):
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "step":
                    self.bar.configure(value=min(self.bar["value"] + 1, self.bar["maximum"] - 0.01))
                elif kind == "images":
                    self.images.extend(ev[1])
                    self.show_gallery()
                elif kind == "done":
                    self.bar.configure(value=self.bar["maximum"])
                    self.last_dir = save_batch(self.images, ev[1], default_output_root())
                    self.status.set(f"Done! {len(self.images)} picture(s) saved to {self.last_dir}")
                    self.finish()
                elif kind == "cancelled":
                    self.status.set(f"Cancelled. {len(self.images)} picture(s) finished (not saved).")
                    self.finish()
                elif kind == "error":
                    self.status.set(f"Something went wrong: {ev[1]}")
                    self.finish()
        except queue.Empty:
            pass
        self.root.after(50, self.poll)

    def finish(self):
        self.busy = False
        self.go.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        if self.images:
            self.save_btn.configure(state="normal")
        if self.last_dir:
            self.open_btn.configure(state="normal")

    def cancel(self):
        self.cancel_flag = True

    # --------------------------------------------------------------- gallery

    def show_gallery(self):
        from PIL import ImageTk

        self.canvas.delete("all")
        self.photos = []
        cell, gap = int(self.zoom.get()), 8
        cols = max(1, (self.canvas.winfo_width() - gap) // (cell + gap))
        self._layout = (cell, gap, cols)
        for i, img in enumerate(self.images):
            photo = ImageTk.PhotoImage(img.resize((cell, cell), Image.LANCZOS))
            self.photos.append(photo)
            r, c = divmod(i, cols)
            self.canvas.create_image(gap + c * (cell + gap), gap + r * (cell + gap), image=photo, anchor="nw")
        rows = math.ceil(len(self.images) / cols) if self.images else 0
        self.canvas.configure(scrollregion=(0, 0, cols * (cell + gap) + gap, rows * (cell + gap) + gap))

    def on_click(self, event):
        from tkinter import filedialog

        if not self.images or self.busy:
            return
        cell, gap, cols = self._layout
        x, y = self.canvas.canvasx(event.x) - gap, self.canvas.canvasy(event.y) - gap
        c, r = int(x // (cell + gap)), int(y // (cell + gap))
        i = r * cols + c
        if x < 0 or y < 0 or c >= cols or i >= len(self.images):
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile=f"ultron_{i + 1:04d}.png",
                                            filetypes=[("PNG image", "*.png")])
        if path:
            self.images[i].save(path)
            self.status.set(f"Saved {path}")

    def save_all(self):
        from tkinter import filedialog

        folder = filedialog.askdirectory(title="Save all pictures to…")
        if folder:
            for i, img in enumerate(self.images, 1):
                img.save(Path(folder) / f"ultron_{i:04d}.png")
            self.status.set(f"Saved {len(self.images)} picture(s) to {folder}")

    def open_folder(self):
        if not self.last_dir:
            return
        if sys.platform == "win32":
            os.startfile(self.last_dir)  # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.last_dir)])


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        sys.exit(selftest(Path(sys.argv[2])))

    if sys.platform == "win32":
        try:  # crisp text on high-DPI screens
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001
            pass

    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    try:
        engine = Engine(find_model())
    except Exception as e:  # noqa: BLE001
        root.withdraw()
        messagebox.showerror("Ultron", f"Couldn't load the model:\n{e}")
        return
    App(root, engine)
    root.mainloop()


if __name__ == "__main__":
    main()
