from __future__ import annotations

import contextlib
import queue
import threading
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import filedialog, messagebox, ttk
from typing import Any

from .config import CACHE_PATH, load_config, save_config
from .errors import SubtitleStudioError
from .log import get_log_path, get_logger
from .media import (
    extract_audio_chunks,
    extract_ocr_frames,
    extract_preview_frame,
    extract_subtitle_stream,
    probe_media,
    temporary_workspace,
)
from .models import MediaInfo, SubtitleCue, SubtitleStream
from .recognition import (
    recognize_ocr_frames,
    scene_ocr_device_label,
    transcribe_audio_chunks,
)
from .region_selector import RegionSelector
from .settings_dialog import SettingsDialog
from .srt import (
    ms_to_timestamp,
    read_subtitle_file,
    timestamp_to_ms,
    write_srt_file,
)
from .translation import LANGUAGE_HINTS, TranslationCache, translate_cues

logger = get_logger("subtitle_studio.ui")
BG = "#f3f6f5"
SURFACE = "#ffffff"
TEXT = "#18312f"
MUTED = "#637572"
BORDER = "#d5dfdd"
PRIMARY = "#0d9488"
PRIMARY_DARK = "#0f766e"
ACCENT = "#f97316"
DANGER = "#c2413b"


class SubtitleStudioApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("字幕工坊")
        self.root.geometry("1180x760")
        self.root.minsize(1024, 720)
        self.root.configure(bg=BG)

        self.config = load_config()
        if self.config.window_geometry:
            with contextlib.suppress(tk.TclError):
                self.root.geometry(self.config.window_geometry)

        self.cues: list[SubtitleCue] = []
        self.media_info: MediaInfo | None = None
        self.media_path: Path | None = None
        self.streams_by_name: dict[str, SubtitleStream] = {}
        self.current_selection: int | None = None
        self.cancel_event = threading.Event()
        self.event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self.task_done: Callable[[Any], None] | None = None
        self.preview_workspace: TemporaryDirectory[str] | None = None

        self.mode_var = tk.StringVar(value="embedded")
        self.stream_var = tk.StringVar()
        self.source_language_var = tk.StringVar(value=self.config.source_language)
        self.target_language_var = tk.StringVar(value=self.config.target_language)
        self.ocr_scope_var = tk.StringVar(
            value="整屏随机文字" if self.config.ocr_scope == "fullscreen" else "字幕区域"
        )
        self.ocr_interval_var = tk.StringVar(value=str(self.config.ocr_interval_seconds))
        self.ocr_preview_var = tk.StringVar(value=str(self.config.ocr_preview_seconds))
        self.status_var = tk.StringVar(value="就绪")
        self.media_label_var = tk.StringVar(value="尚未选择视频")
        self.count_var = tk.StringVar(value="0 条字幕")

        self._configure_styles()
        self._build_ui()
        self._bind_shortcuts()
        self._show_mode_options()
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def run(self) -> None:
        self.root.mainloop()

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        self.root.option_add("*Font", ("Microsoft YaHei UI", 10))
        style.configure(".", background=BG, foreground=TEXT, font=("Microsoft YaHei UI", 10))
        style.configure("TFrame", background=BG)
        style.configure("Surface.TFrame", background=SURFACE)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Surface.TLabel", background=SURFACE, foreground=TEXT)
        style.configure(
            "Muted.TLabel",
            background=BG,
            foreground=MUTED,
            font=("Microsoft YaHei UI", 9),
        )
        style.configure("SurfaceMuted.TLabel", background=SURFACE, foreground=MUTED)
        style.configure("Section.TLabel", font=("Microsoft YaHei UI", 11, "bold"), foreground=TEXT)
        style.configure(
            "TButton",
            padding=(12, 8),
            borderwidth=1,
            relief="flat",
            background=SURFACE,
            foreground=TEXT,
        )
        style.map(
            "TButton",
            background=[("active", "#edf2f1"), ("disabled", "#e8edec")],
            foreground=[("disabled", "#98a5a3")],
        )
        style.configure(
            "Accent.TButton",
            background=PRIMARY,
            foreground="#ffffff",
            bordercolor=PRIMARY,
            padding=(14, 9),
        )
        style.map(
            "Accent.TButton",
            background=[("active", PRIMARY_DARK), ("disabled", "#91bdb8")],
            foreground=[("disabled", "#eef7f6")],
        )
        style.configure(
            "Danger.TButton",
            background=SURFACE,
            foreground=DANGER,
            bordercolor="#e4c3c0",
        )
        style.map("Danger.TButton", background=[("active", "#fff2f1")])
        style.configure(
            "Segment.TRadiobutton",
            background="#e9efee",
            foreground=MUTED,
            indicatorcolor="#e9efee",
            padding=(10, 9),
            borderwidth=0,
            anchor="center",
        )
        style.map(
            "Segment.TRadiobutton",
            background=[("selected", SURFACE), ("active", "#dde8e6")],
            foreground=[("selected", PRIMARY_DARK)],
        )
        style.configure(
            "Treeview",
            background=SURFACE,
            fieldbackground=SURFACE,
            foreground=TEXT,
            rowheight=44,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading",
            background="#edf2f1",
            foreground=MUTED,
            relief="flat",
            padding=(8, 9),
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        style.map(
            "Treeview",
            background=[("selected", "#d8efec")],
            foreground=[("selected", TEXT)],
        )
        style.configure(
            "Horizontal.TProgressbar",
            background=PRIMARY,
            troughcolor="#dfe8e6",
            borderwidth=0,
            thickness=6,
        )
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 9), background="#e7eeec")
        style.map("TNotebook.Tab", background=[("selected", SURFACE)])

    def _build_ui(self) -> None:
        self.root.grid_rowconfigure(1, weight=1)
        self.root.grid_columnconfigure(0, weight=1)
        self._build_header()

        workspace = ttk.Panedwindow(self.root, orient="horizontal")
        workspace.grid(row=1, column=0, sticky="nsew", padx=16, pady=(14, 10))
        sidebar = ttk.Frame(workspace, style="Surface.TFrame", padding=14, width=310)
        editor = ttk.Frame(workspace, style="Surface.TFrame")
        workspace.add(sidebar, weight=0)
        workspace.add(editor, weight=1)
        self._build_sidebar(sidebar)
        self._build_editor(editor)
        self._build_statusbar()

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=SURFACE, padx=20, pady=12, height=68)
        header.grid(row=0, column=0, sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        brand = tk.Label(
            header,
            text="S",
            width=3,
            height=1,
            bg=PRIMARY,
            fg="#ffffff",
            font=("Segoe UI", 16, "bold"),
        )
        brand.grid(row=0, column=0, rowspan=2, padx=(0, 12))
        tk.Label(
            header,
            text="字幕工坊",
            bg=SURFACE,
            fg=TEXT,
            font=("Microsoft YaHei UI", 15, "bold"),
        ).grid(row=0, column=1, sticky="sw")
        tk.Label(
            header,
            text="Windows 视频字幕提取与翻译",
            bg=SURFACE,
            fg=MUTED,
            font=("Microsoft YaHei UI", 9),
        ).grid(row=1, column=1, sticky="nw")

        ttk.Button(header, text="打开字幕", command=self._open_subtitle).grid(
            row=0, column=2, rowspan=2, padx=4
        )
        ttk.Button(header, text="打开视频", style="Accent.TButton", command=self._open_video).grid(
            row=0, column=3, rowspan=2, padx=4
        )
        ttk.Button(header, text="设置", command=self._open_settings).grid(
            row=0, column=4, rowspan=2, padx=(4, 0)
        )

    def _build_sidebar(self, parent: ttk.Frame) -> None:
        parent.pack_propagate(False)
        ttk.Label(parent, text="当前素材", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            parent,
            textvariable=self.media_label_var,
            style="SurfaceMuted.TLabel",
            wraplength=268,
        ).pack(anchor="w", fill="x", pady=(4, 12))

        ttk.Label(parent, text="提取方式", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        segment = tk.Frame(parent, bg="#e9efee")
        segment.pack(fill="x", pady=(0, 10))
        for label, value in (
            ("内嵌字幕", "embedded"),
            ("语音识别", "audio"),
            ("画面 OCR", "ocr"),
        ):
            ttk.Radiobutton(
                segment,
                text=label,
                value=value,
                variable=self.mode_var,
                style="Segment.TRadiobutton",
                command=self._show_mode_options,
            ).pack(side="left", fill="x", expand=True, padx=1, pady=1)

        self.embedded_options = ttk.Frame(parent, style="Surface.TFrame")
        ttk.Label(self.embedded_options, text="字幕轨", style="Surface.TLabel").pack(anchor="w")
        self.stream_combo = ttk.Combobox(
            self.embedded_options,
            textvariable=self.stream_var,
            state="readonly",
        )
        self.stream_combo.pack(fill="x", pady=(5, 2))

        self.audio_options = ttk.Frame(parent, style="Surface.TFrame")
        ttk.Label(
            self.audio_options,
            text="语音模型",
            style="Surface.TLabel",
        ).pack(anchor="w")
        self.audio_model_label = ttk.Label(
            self.audio_options,
            text=self.config.transcription_model,
            style="SurfaceMuted.TLabel",
        )
        self.audio_model_label.pack(anchor="w", pady=(5, 2))

        self.ocr_options = ttk.Frame(parent, style="Surface.TFrame")
        scope_row = ttk.Frame(self.ocr_options, style="Surface.TFrame")
        scope_row.pack(fill="x", pady=(0, 6))
        ttk.Label(scope_row, text="识别范围", style="Surface.TLabel").pack(side="left")
        scope_combo = ttk.Combobox(
            scope_row,
            textvariable=self.ocr_scope_var,
            values=("字幕区域", "整屏随机文字"),
            state="readonly",
            width=13,
        )
        scope_combo.pack(side="right")
        scope_combo.bind("<<ComboboxSelected>>", self._ocr_scope_changed)
        ocr_top = ttk.Frame(self.ocr_options, style="Surface.TFrame")
        ocr_top.pack(fill="x")
        ttk.Label(ocr_top, text="字幕区域", style="Surface.TLabel").pack(side="left")
        self.region_label = ttk.Label(
            ocr_top,
            text=self._region_summary(),
            style="SurfaceMuted.TLabel",
        )
        self.region_label.pack(side="right")
        region_actions = ttk.Frame(self.ocr_options, style="Surface.TFrame")
        region_actions.pack(fill="x", pady=(4, 8))
        ttk.Button(
            region_actions,
            text="框选区域",
            command=self._select_region,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))
        ttk.Button(
            region_actions,
            text="重置底部",
            command=self._reset_ocr_region,
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))
        preview_row = ttk.Frame(self.ocr_options, style="Surface.TFrame")
        preview_row.pack(fill="x", pady=(0, 6))
        ttk.Label(preview_row, text="预览时刻（秒）", style="Surface.TLabel").pack(side="left")
        ttk.Spinbox(
            preview_row,
            from_=0,
            to=999999,
            increment=5,
            width=7,
            textvariable=self.ocr_preview_var,
        ).pack(side="right")
        interval_row = ttk.Frame(self.ocr_options, style="Surface.TFrame")
        interval_row.pack(fill="x")
        ttk.Label(interval_row, text="采样间隔（秒）", style="Surface.TLabel").pack(side="left")
        ttk.Spinbox(
            interval_row,
            from_=0.2,
            to=10,
            increment=0.2,
            width=7,
            textvariable=self.ocr_interval_var,
        ).pack(side="right")
        self.ocr_engine_label = ttk.Label(
            self.ocr_options,
            text=self._ocr_engine_summary(),
            style="SurfaceMuted.TLabel",
        )
        self.ocr_engine_label.pack(anchor="w", pady=(6, 0))

        ttk.Separator(parent).pack(fill="x", pady=12)
        ttk.Label(parent, text="翻译语言", style="Section.TLabel").pack(anchor="w", pady=(0, 6))
        language_row = ttk.Frame(parent, style="Surface.TFrame")
        language_row.pack(fill="x")
        languages = tuple(LANGUAGE_HINTS.keys())
        ttk.Combobox(
            language_row,
            textvariable=self.source_language_var,
            values=languages,
            state="readonly",
            width=11,
        ).pack(side="left", fill="x", expand=True)
        ttk.Label(language_row, text="→", style="Surface.TLabel").pack(side="left", padx=6)
        ttk.Combobox(
            language_row,
            textvariable=self.target_language_var,
            values=languages[1:],
            state="readonly",
            width=11,
        ).pack(side="left", fill="x", expand=True)

        actions = ttk.Frame(parent, style="Surface.TFrame")
        actions.pack(side="bottom", fill="x", pady=(10, 0))
        self.extract_button = ttk.Button(
            actions,
            text="开始提取",
            style="Accent.TButton",
            command=self._extract,
        )
        self.extract_button.pack(fill="x")
        self.translate_button = ttk.Button(
            actions,
            text="翻译全部字幕",
            command=self._translate,
        )
        self.translate_button.pack(fill="x", pady=(8, 0))

    def _build_editor(self, parent: ttk.Frame) -> None:
        parent.grid_rowconfigure(1, weight=1)
        parent.grid_columnconfigure(0, weight=1)

        toolbar = tk.Frame(parent, bg=SURFACE, padx=18, pady=13)
        toolbar.grid(row=0, column=0, sticky="ew")
        toolbar.grid_columnconfigure(1, weight=1)
        tk.Label(
            toolbar,
            text="字幕编辑",
            bg=SURFACE,
            fg=TEXT,
            font=("Microsoft YaHei UI", 13, "bold"),
        ).grid(row=0, column=0, sticky="w")
        tk.Label(
            toolbar,
            textvariable=self.count_var,
            bg=SURFACE,
            fg=MUTED,
            font=("Microsoft YaHei UI", 9),
        ).grid(row=0, column=1, sticky="w", padx=10)
        ttk.Button(toolbar, text="新增", command=self._add_cue).grid(row=0, column=2, padx=3)
        ttk.Button(toolbar, text="删除", style="Danger.TButton", command=self._delete_cue).grid(
            row=0, column=3, padx=3
        )
        ttk.Button(toolbar, text="导出 SRT", command=self._export).grid(
            row=0, column=4, padx=(3, 0)
        )

        table_frame = ttk.Frame(parent, style="Surface.TFrame")
        table_frame.grid(row=1, column=0, sticky="nsew", padx=18)
        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            table_frame,
            columns=("number", "time", "source", "translation"),
            show="headings",
            selectmode="browse",
            height=7,
        )
        self.tree.heading("number", text="#")
        self.tree.heading("time", text="时间")
        self.tree.heading("source", text="原文")
        self.tree.heading("translation", text="译文")
        self.tree.column("number", width=44, minwidth=44, stretch=False, anchor="center")
        self.tree.column("time", width=175, minwidth=150, stretch=False)
        self.tree.column("source", width=300, minwidth=180)
        self.tree.column("translation", width=300, minwidth=180)
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.tree.bind("<Double-1>", lambda _event: self.source_editor.focus_set())

        edit_panel = tk.Frame(parent, bg="#edf2f1", padx=18, pady=12)
        edit_panel.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        edit_panel.grid_columnconfigure(1, weight=1)
        edit_panel.grid_columnconfigure(3, weight=1)
        tk.Label(edit_panel, text="开始", bg="#edf2f1", fg=MUTED).grid(row=0, column=0, sticky="w")
        self.start_entry = ttk.Entry(edit_panel, width=15)
        self.start_entry.grid(row=0, column=1, sticky="w", padx=(6, 16))
        tk.Label(edit_panel, text="结束", bg="#edf2f1", fg=MUTED).grid(row=0, column=2, sticky="w")
        self.end_entry = ttk.Entry(edit_panel, width=15)
        self.end_entry.grid(row=0, column=3, sticky="w", padx=(6, 0))

        tk.Label(edit_panel, text="原文", bg="#edf2f1", fg=MUTED).grid(
            row=1, column=0, sticky="nw", pady=(10, 0)
        )
        self.source_editor = tk.Text(
            edit_panel,
            width=1,
            height=3,
            wrap="word",
            relief="solid",
            borderwidth=1,
            highlightthickness=0,
            font=("Microsoft YaHei UI", 10),
            fg=TEXT,
            bg=SURFACE,
            padx=8,
            pady=6,
        )
        self.source_editor.grid(row=1, column=1, sticky="ew", padx=(6, 16), pady=(10, 0))
        tk.Label(edit_panel, text="译文", bg="#edf2f1", fg=MUTED).grid(
            row=1, column=2, sticky="nw", pady=(10, 0)
        )
        self.translation_editor = tk.Text(
            edit_panel,
            width=1,
            height=3,
            wrap="word",
            relief="solid",
            borderwidth=1,
            highlightthickness=0,
            font=("Microsoft YaHei UI", 10),
            fg=TEXT,
            bg=SURFACE,
            padx=8,
            pady=6,
        )
        self.translation_editor.grid(row=1, column=3, sticky="ew", padx=(6, 0), pady=(10, 0))
        ttk.Button(edit_panel, text="应用修改", command=self._apply_editor).grid(
            row=2, column=3, sticky="e", pady=(9, 0)
        )

    def _build_statusbar(self) -> None:
        status = tk.Frame(self.root, bg=SURFACE, padx=18, pady=9)
        status.grid(row=2, column=0, sticky="ew")
        status.grid_columnconfigure(1, weight=1)
        tk.Label(
            status,
            textvariable=self.status_var,
            bg=SURFACE,
            fg=MUTED,
            anchor="w",
            font=("Microsoft YaHei UI", 9),
        ).grid(row=0, column=0, sticky="w", padx=(0, 14))
        self.progress = ttk.Progressbar(status, mode="determinate", maximum=100)
        self.progress.grid(row=0, column=1, sticky="ew")
        self.cancel_button = ttk.Button(status, text="取消任务", command=self._cancel_task)
        self.cancel_button.grid(row=0, column=2, padx=(12, 0))
        self.cancel_button.state(["disabled"])

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Control-o>", lambda _event: self._open_video())
        self.root.bind("<Control-Shift-O>", lambda _event: self._open_subtitle())
        self.root.bind("<Control-s>", lambda _event: self._export())
        self.tree.bind("<Delete>", lambda _event: self._delete_cue())

    def _show_mode_options(self) -> None:
        for panel in (self.embedded_options, self.audio_options, self.ocr_options):
            panel.pack_forget()
        panel = {
            "embedded": self.embedded_options,
            "audio": self.audio_options,
            "ocr": self.ocr_options,
        }[self.mode_var.get()]
        panel.pack(fill="x", after=panel.master.winfo_children()[3])

    def _region_summary(self) -> str:
        area = self.config.ocr_region_width * self.config.ocr_region_height
        if self.config.ocr_scope == "fullscreen" and area >= 0.999:
            return "100% × 100%"
        return (
            f"{round(self.config.ocr_region_width * 100)}% × "
            f"{round(self.config.ocr_region_height * 100)}%"
        )

    def _ocr_engine_summary(self) -> str:
        device = scene_ocr_device_label(self.config.ocr_device)
        if self.config.ocr_mode == "smart_vision":
            return f"模式：智能视觉（推荐） · {self.config.vision_model}"
        if self.config.ocr_mode == "vision":
            return f"模式：纯视觉 · {self.config.vision_model}"
        if self.config.ocr_engine == "easyocr":
            return f"模式：本地 OCR · EasyOCR · {device}"
        if self.config.ocr_scope == "fullscreen" and self.config.ocr_engine == "tesseract":
            return f"模式：本地 OCR · Tesseract（整屏优先 EasyOCR）· {device}"
        return "模式：本地 OCR · Tesseract"

    def _ocr_scope_changed(self, _event: tk.Event | None = None) -> None:
        if self.ocr_scope_var.get() == "整屏随机文字":
            self.config.ocr_scope = "fullscreen"
            self.config.ocr_region_x = 0.0
            self.config.ocr_region_y = 0.0
            self.config.ocr_region_width = 1.0
            self.config.ocr_region_height = 1.0
            self.status_var.set("已启用整屏随机文字识别")
        else:
            self.config.ocr_scope = "region"
            self.config.ocr_region_x = 0.05
            self.config.ocr_region_y = 0.65
            self.config.ocr_region_width = 0.90
            self.config.ocr_region_height = 0.30
            self.status_var.set("已切换到固定字幕区域识别")
        save_config(self.config)
        self.region_label.configure(text=self._region_summary())
        self.ocr_engine_label.configure(text=self._ocr_engine_summary())

    def _reset_ocr_region(self) -> None:
        self.config.ocr_scope = "region"
        self.ocr_scope_var.set("字幕区域")
        self.config.ocr_region_x = 0.05
        self.config.ocr_region_y = 0.65
        self.config.ocr_region_width = 0.90
        self.config.ocr_region_height = 0.30
        save_config(self.config)
        self.region_label.configure(text=self._region_summary())
        self.ocr_engine_label.configure(text=self._ocr_engine_summary())
        self.status_var.set("字幕区域已重置为画面底部")

    def _open_video(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="选择视频",
            filetypes=[
                ("视频文件", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.ts *.flv"),
                ("所有文件", "*.*"),
            ],
        )
        if not selected:
            return
        path = Path(selected)
        self.media_label_var.set(path.name)
        self.status_var.set("正在读取视频信息")

        def work() -> MediaInfo:
            return probe_media(path, self.config.ffprobe_path, self.cancel_event)

        self._start_task(work, lambda info: self._video_loaded(path, info))

    def _video_loaded(self, path: Path, info: MediaInfo) -> None:
        self.media_path = path
        self.media_info = info
        duration = ms_to_timestamp(info.duration_ms).split(",")[0]
        self.media_label_var.set(f"{path.name}\n{info.width}×{info.height} · {duration}")
        self.streams_by_name = {stream.display_name: stream for stream in info.subtitle_streams}
        names = list(self.streams_by_name)
        self.stream_combo.configure(values=names)
        if names:
            default = next(
                (
                    stream.display_name
                    for stream in info.subtitle_streams
                    if stream.disposition_default
                ),
                names[0],
            )
            self.stream_var.set(default)
            self.mode_var.set("embedded")
            self.status_var.set(f"检测到 {len(names)} 条内嵌字幕轨")
        else:
            self.stream_var.set("")
            self.mode_var.set("audio")
            self.status_var.set("未检测到内嵌字幕，可使用语音识别或画面 OCR")
        self._show_mode_options()

    def _open_subtitle(self) -> None:
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="打开字幕",
            filetypes=[("SRT 字幕", "*.srt"), ("所有文件", "*.*")],
        )
        if not selected:
            return
        try:
            cues = read_subtitle_file(selected)
            if not cues:
                raise ValueError("文件中没有可读取的字幕段。")
        except (OSError, ValueError) as error:
            messagebox.showerror("无法打开字幕", str(error), parent=self.root)
            return
        self.current_selection = None
        self.cues = cues
        self.media_label_var.set(Path(selected).name)
        self._refresh_tree(select_first=True)
        self.status_var.set(f"已载入 {len(cues)} 条字幕")

    def _select_region(self) -> None:
        if not self.media_path or not self.media_info:
            messagebox.showinfo("尚未选择视频", "请先打开一个视频。", parent=self.root)
            return
        if self.preview_workspace is not None:
            self.preview_workspace.cleanup()
        self.preview_workspace = temporary_workspace()
        try:
            requested_position = max(0.0, float(self.ocr_preview_var.get()))
        except ValueError:
            messagebox.showerror("参数错误", "预览时刻必须是数字。", parent=self.root)
            return
        duration_seconds = max(0.0, self.media_info.duration_ms / 1000)
        position = min(requested_position, max(0.0, duration_seconds - 0.05))
        self.config.ocr_preview_seconds = position
        self.ocr_preview_var.set(f"{position:g}")
        save_config(self.config)
        output = Path(self.preview_workspace.name) / "preview.png"

        def work() -> Path:
            return extract_preview_frame(
                self.media_path,
                output,
                position,
                self.config.ffmpeg_path,
                self.cancel_event,
            )

        self._start_task(work, self._open_region_selector)

    def _open_region_selector(self, image_path: Path) -> None:
        initial = (
            self.config.ocr_region_x,
            self.config.ocr_region_y,
            self.config.ocr_region_width,
            self.config.ocr_region_height,
        )

        def confirmed(region: tuple[float, float, float, float]) -> None:
            (
                self.config.ocr_region_x,
                self.config.ocr_region_y,
                self.config.ocr_region_width,
                self.config.ocr_region_height,
            ) = region
            is_full = region[2] * region[3] >= 0.999
            self.config.ocr_scope = "fullscreen" if is_full else "region"
            self.ocr_scope_var.set("整屏随机文字" if is_full else "字幕区域")
            save_config(self.config)
            self.region_label.configure(text=self._region_summary())
            self.ocr_engine_label.configure(text=self._ocr_engine_summary())
            self.status_var.set("画面字幕区域已更新")
            if self.preview_workspace is not None:
                self.preview_workspace.cleanup()
                self.preview_workspace = None

        RegionSelector(
            self.root,
            image_path,
            initial,
            confirmed,
            allow_fullscreen=self.config.ocr_scope == "fullscreen",
        )

    def _extract(self) -> None:
        if not self.media_path:
            messagebox.showinfo("尚未选择视频", "请先打开一个视频。", parent=self.root)
            return
        mode = self.mode_var.get()
        try:
            interval = max(0.2, float(self.ocr_interval_var.get()))
        except ValueError:
            messagebox.showerror("参数错误", "采样间隔必须是数字。", parent=self.root)
            return

        if mode == "embedded":
            stream = self.streams_by_name.get(self.stream_var.get())
            if stream is None:
                messagebox.showinfo("没有字幕轨", "请选择可提取的内嵌字幕轨。", parent=self.root)
                return
            if not stream.can_extract_as_text:
                messagebox.showinfo(
                    "图像字幕轨",
                    "该字幕轨是图像格式，请改用画面 OCR。",
                    parent=self.root,
                )
                self.mode_var.set("ocr")
                self._show_mode_options()
                return
        elif mode == "audio" and not self.config.transcription_api_key.strip():
            messagebox.showinfo(
                "需要识别服务",
                "请先在设置中填写语音识别 API Key。",
                parent=self.root,
            )
            self._open_settings()
            return
        elif mode == "ocr":
            region_area = self.config.ocr_region_width * self.config.ocr_region_height
            if self.config.ocr_scope != "fullscreen" and (
                self.config.ocr_region_height > 0.55 or region_area > 0.55
            ):
                messagebox.showwarning(
                    "请重新框选字幕区域",
                    "当前区域覆盖了大部分视频画面，背景会被误识别成乱码。\n\n"
                    "请点击“框选区域”，只框住英文字幕出现的位置；"
                    "也可以先点击“重置底部”。",
                    parent=self.root,
                )
                return
            if self.config.ocr_mode == "smart_vision" and interval > 0.25:
                interval = 0.25
                self.ocr_interval_var.set("0.25")
            estimated_frames = max(
                1,
                round((self.media_info.duration_ms if self.media_info else 0) / 1000 / interval),
            )
            if (
                self.config.ocr_mode in {"smart_vision", "vision"}
                and not self.config.vision_api_key.strip()
            ):
                messagebox.showinfo(
                    "需要视觉服务",
                    "请先在设置中填写视觉识别 API Key。",
                    parent=self.root,
                )
                self._open_settings()
                return
            if self.config.ocr_mode == "smart_vision":
                if not messagebox.askyesno(
                    "确认智能视觉任务",
                    f"预计本地分析约 {estimated_frames} 帧画面，"
                    "仅对有文字的关键帧进行批量视觉识别（每批最多 5 张）。\n\n"
                    "是否继续？",
                    parent=self.root,
                ):
                    return
            elif self.config.ocr_mode == "vision":
                if not messagebox.askyesno(
                    "确认视觉识别任务",
                    f"预计识别约 {estimated_frames} 帧画面，每帧会调用一次视觉 API。\n\n"
                    "建议先增大采样间隔或截取短视频测试。是否继续？",
                    parent=self.root,
                ):
                    return
            elif estimated_frames > 10000 and not messagebox.askyesno(
                "确认长时间 OCR 任务",
                f"预计需要识别约 {estimated_frames} 帧画面，可能耗时较长。是否继续？",
                parent=self.root,
            ):
                return

        self.config.source_language = self.source_language_var.get()
        self.config.target_language = self.target_language_var.get()
        self.config.ocr_interval_seconds = interval
        save_config(self.config)

        def work() -> list[SubtitleCue]:
            with temporary_workspace() as directory:
                if mode == "embedded":
                    selected_stream = self.streams_by_name[self.stream_var.get()]
                    path = Path(directory) / "extracted.srt"
                    self._report_progress(0, 1, "正在提取内嵌字幕")
                    extract_subtitle_stream(
                        self.media_path,
                        selected_stream.index,
                        path,
                        self.config.ffmpeg_path,
                        self.cancel_event,
                    )
                    return read_subtitle_file(path)
                if mode == "audio":
                    self._report_progress(0, 1, "正在提取并切分音频")
                    chunks = extract_audio_chunks(
                        self.media_path,
                        directory,
                        self.config.ffmpeg_path,
                        self.cancel_event,
                    )
                    return transcribe_audio_chunks(
                        chunks,
                        self.config.transcription_base_url,
                        self.config.transcription_api_key,
                        self.config.transcription_model,
                        self.config.transcription_language,
                        self.cancel_event,
                        self._report_progress,
                    )
                self._report_progress(0, 1, "正在采样字幕画面")
                region = (
                    self.config.ocr_region_x,
                    self.config.ocr_region_y,
                    self.config.ocr_region_width,
                    self.config.ocr_region_height,
                )
                frames = extract_ocr_frames(
                    self.media_path,
                    directory,
                    region,
                    interval,
                    self.config.ffmpeg_path,
                    self.cancel_event,
                    enhance=self.config.ocr_scope != "fullscreen",
                    grayscale=(
                        self.config.ocr_mode == "local"
                        and self.config.ocr_engine == "tesseract"
                    ),
                )
                recognition_engine = (
                    self.config.ocr_engine
                    if self.config.ocr_mode == "local"
                    else self.config.ocr_mode
                )
                return recognize_ocr_frames(
                    frames,
                    interval,
                    recognition_engine,
                    self.cancel_event,
                    self._report_progress,
                    tesseract_path=self.config.tesseract_path,
                    ocr_language=self.config.ocr_language,
                    vision_base_url=self.config.vision_base_url,
                    vision_api_key=self.config.vision_api_key,
                    vision_model=self.config.vision_model,
                    ocr_scope=self.config.ocr_scope,
                    ocr_device=self.config.ocr_device,
                )

        self._start_task(work, self._extraction_finished)

    def _extraction_finished(self, cues: list[SubtitleCue]) -> None:
        if not cues:
            messagebox.showwarning(
                "没有识别到字幕",
                "当前方式没有生成字幕，请检查轨道、识别服务或画面框选区域。",
                parent=self.root,
            )
            return
        self.current_selection = None
        self.cues = cues
        self._refresh_tree(select_first=True)
        self.status_var.set(f"提取完成，共 {len(cues)} 条字幕")

    def _translate(self) -> None:
        if not self.cues:
            messagebox.showinfo("没有字幕", "请先提取或打开字幕。", parent=self.root)
            return
        if not self._apply_editor():
            return
        self.config.source_language = self.source_language_var.get()
        self.config.target_language = self.target_language_var.get()
        save_config(self.config)

        def work() -> list[SubtitleCue]:
            translate_cues(
                self.cues,
                source_language=self.config.source_language,
                target_language=self.config.target_language,
                base_url=self.config.translation_base_url,
                api_key=self.config.translation_api_key,
                model=self.config.translation_model,
                batch_size=self.config.translation_batch_size,
                cache=TranslationCache(CACHE_PATH),
                cancel_event=self.cancel_event,
                progress=self._report_progress,
                enable_review=self.config.enable_review_agent,
                enable_term_memory=self.config.enable_term_memory,
            )
            return self.cues

        self._start_task(work, self._translation_finished)

    def _translation_finished(self, _cues: list[SubtitleCue]) -> None:
        self._refresh_tree()
        self.status_var.set(f"翻译完成，共 {len(self.cues)} 条字幕")

    def _refresh_tree(self, select_first: bool = False) -> None:
        selected = self.current_selection
        self.tree.delete(*self.tree.get_children())
        for position, cue in enumerate(self.cues):
            source = " ".join(cue.source.split())
            translation = " ".join(cue.translation.split())
            self.tree.insert(
                "",
                "end",
                iid=str(position),
                values=(
                    position + 1,
                    f"{ms_to_timestamp(cue.start_ms)}  →  {ms_to_timestamp(cue.end_ms)}",
                    source,
                    translation,
                ),
            )
        self.count_var.set(f"{len(self.cues)} 条字幕")
        if self.cues and (select_first or selected is not None):
            target = 0 if select_first else min(selected or 0, len(self.cues) - 1)
            self.tree.selection_set(str(target))
            self.tree.focus(str(target))
            self.tree.see(str(target))
        elif not self.cues:
            self._clear_editor()

    def _on_tree_select(self, _event: tk.Event | None = None) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        position = int(selection[0])
        if not 0 <= position < len(self.cues):
            return
        previous = self.current_selection
        if (
            previous is not None
            and previous != position
            and not self._store_editor_values(previous, silent=False)
        ):
            self.tree.selection_set(str(previous))
            self.tree.focus(str(previous))
            return
        self.current_selection = position
        cue = self.cues[position]
        self._set_entry(self.start_entry, ms_to_timestamp(cue.start_ms))
        self._set_entry(self.end_entry, ms_to_timestamp(cue.end_ms))
        self._set_text(self.source_editor, cue.source)
        self._set_text(self.translation_editor, cue.translation)

    @staticmethod
    def _set_entry(entry: ttk.Entry, value: str) -> None:
        entry.delete(0, "end")
        entry.insert(0, value)

    @staticmethod
    def _set_text(widget: tk.Text, value: str) -> None:
        widget.delete("1.0", "end")
        widget.insert("1.0", value)

    def _clear_editor(self) -> None:
        self.current_selection = None
        self._set_entry(self.start_entry, "")
        self._set_entry(self.end_entry, "")
        self._set_text(self.source_editor, "")
        self._set_text(self.translation_editor, "")

    def _apply_editor(self, silent: bool = False) -> bool:
        if self.current_selection is None or not self.cues:
            return True
        if not self._store_editor_values(self.current_selection, silent):
            return False
        self._refresh_tree()
        if not silent:
            self.status_var.set(f"第 {self.current_selection + 1} 条字幕已更新")
        return True

    def _store_editor_values(self, position: int, silent: bool = False) -> bool:
        try:
            start_ms = timestamp_to_ms(self.start_entry.get())
            end_ms = timestamp_to_ms(self.end_entry.get())
            if end_ms <= start_ms:
                raise ValueError("结束时间必须晚于开始时间。")
            source = self.source_editor.get("1.0", "end-1c").strip()
            translation = self.translation_editor.get("1.0", "end-1c").strip()
            if not source:
                raise ValueError("原文不能为空。")
        except (ValueError, IndexError) as error:
            if not silent:
                messagebox.showerror("字幕内容错误", str(error), parent=self.root)
            return False
        cue = self.cues[position]
        cue.start_ms = start_ms
        cue.end_ms = end_ms
        cue.source = source
        cue.translation = translation
        return True

    def _add_cue(self) -> None:
        self._apply_editor(silent=True)
        start = self.cues[-1].end_ms + 300 if self.cues else 0
        self.cues.append(
            SubtitleCue(
                index=len(self.cues) + 1,
                start_ms=start,
                end_ms=start + 2000,
                source="新字幕",
            )
        )
        self.current_selection = len(self.cues) - 1
        self._refresh_tree()
        self.source_editor.focus_set()
        self.source_editor.tag_add("sel", "1.0", "end-1c")

    def _delete_cue(self) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        position = int(selection[0])
        del self.cues[position]
        for index, cue in enumerate(self.cues, start=1):
            cue.index = index
        self.current_selection = min(position, len(self.cues) - 1) if self.cues else None
        self._refresh_tree()
        self.status_var.set("字幕已删除")

    def _export(self) -> None:
        if not self.cues:
            messagebox.showinfo("没有字幕", "当前没有可导出的字幕。", parent=self.root)
            return
        if not self._apply_editor():
            return
        default_name = (
            f"{self.media_path.stem}.zh.srt" if self.media_path else "translated.srt"
        )
        selected = filedialog.asksaveasfilename(
            parent=self.root,
            title="导出字幕",
            defaultextension=".srt",
            initialfile=default_name,
            filetypes=[("SRT 字幕", "*.srt")],
        )
        if not selected:
            return
        mode_labels = {
            "translated": "译文",
            "bilingual": "双语",
            "source": "原文",
        }
        mode = self.config.export_mode
        write_srt_file(selected, self.cues, mode)
        self.status_var.set(f"已导出{mode_labels.get(mode, '译文')}字幕：{Path(selected).name}")

    def _open_settings(self) -> None:
        SettingsDialog(self.root, self.config, self._settings_saved)

    def _settings_saved(self) -> None:
        self.audio_model_label.configure(text=self.config.transcription_model)
        self.ocr_engine_label.configure(text=self._ocr_engine_summary())
        self.status_var.set("设置已保存")

    def _start_task(
        self,
        function: Callable[[], Any],
        done: Callable[[Any], None],
    ) -> None:
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("任务进行中", "请等待当前任务完成或先取消。", parent=self.root)
            return
        self.cancel_event.clear()
        self.task_done = done
        self._set_busy(True)
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)

        def runner() -> None:
            try:
                result = function()
                self.event_queue.put(("done", result))
            except Exception as error:
                logger.exception("后台任务失败")
                self.event_queue.put(("error", error))

        self.worker = threading.Thread(target=runner, daemon=True)
        self.worker.start()
        self.root.after(80, self._poll_events)

    def _report_progress(self, current: int, total: int, text: str) -> None:
        self.event_queue.put(("progress", (current, total, text)))

    def _poll_events(self) -> None:
        terminal = False
        try:
            while True:
                event, payload = self.event_queue.get_nowait()
                if event == "progress":
                    current, total, text = payload
                    self.status_var.set(text)
                    if total > 0:
                        self.progress.stop()
                        self.progress.configure(mode="determinate", maximum=total)
                        self.progress["value"] = current
                elif event == "done":
                    terminal = True
                    self._set_busy(False)
                    callback = self.task_done
                    self.task_done = None
                    if callback:
                        callback(payload)
                elif event == "error":
                    terminal = True
                    self._set_busy(False)
                    self.task_done = None
                    self.status_var.set("任务未完成")
                    self._show_task_error(payload)
        except queue.Empty:
            pass
        if not terminal and self.worker and self.worker.is_alive():
            self.root.after(80, self._poll_events)
        elif not terminal:
            self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        if busy:
            self.extract_button.state(["disabled"])
            self.translate_button.state(["disabled"])
            self.cancel_button.state(["!disabled"])
        else:
            self.progress.stop()
            self.progress.configure(mode="determinate", maximum=100)
            self.progress["value"] = 0
            self.extract_button.state(["!disabled"])
            self.translate_button.state(["!disabled"])
            self.cancel_button.state(["disabled"])

    def _cancel_task(self) -> None:
        self.cancel_event.set()
        self.status_var.set("正在取消任务")
        self.cancel_button.state(["disabled"])

    def _close(self) -> None:
        self.cancel_event.set()
        self.config.window_geometry = self.root.geometry()
        self.config.source_language = self.source_language_var.get()
        self.config.target_language = self.target_language_var.get()
        try:
            self.config.ocr_interval_seconds = float(self.ocr_interval_var.get())
            self.config.ocr_preview_seconds = float(self.ocr_preview_var.get())
        except ValueError:
            pass
        save_config(self.config)
        if self.preview_workspace is not None:
            self.preview_workspace.cleanup()
        self.root.destroy()

    def _show_task_error(self, error: Exception) -> None:
        if isinstance(error, SubtitleStudioError):
            message = str(error)  # 业务错误：直接展示
        else:
            logger.error("未知错误，堆栈已记录：%r", error)
            message = f"发生未知错误，详细信息已写入日志：\n{get_log_path()}"
        messagebox.showerror("任务失败", message, parent=self.root)
