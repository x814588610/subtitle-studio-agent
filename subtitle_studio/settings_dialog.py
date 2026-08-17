from __future__ import annotations

import importlib.util
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .config import AppConfig, save_config
from .tools import TOOL_KINDS, discover_all_tools, discover_tool, easyocr_status_text


class SettingsDialog(tk.Toplevel):
    def __init__(
        self,
        parent: tk.Misc,
        config: AppConfig,
        on_saved: Callable[[], None],
    ) -> None:
        super().__init__(parent)
        self.title("设置")
        self.geometry("720x820")
        self.minsize(680, 760)
        self.configure(bg="#f4f7f7")
        self.transient(parent)
        self.config_data = config
        self.on_saved = on_saved
        self.variables: dict[str, tk.StringVar | tk.BooleanVar] = {}
        self._build()
        self.grab_set()

    def _var(self, name: str) -> tk.StringVar:
        value = getattr(self.config_data, name)
        if name == "export_mode":
            value = {
                "translated": "译文",
                "bilingual": "双语",
                "source": "原文",
            }.get(str(value), "译文")
        elif name == "ocr_device":
            value = {
                "auto": "自动选择",
                "gpu": "GPU",
                "cpu": "CPU",
            }.get(str(value), "自动选择")
        elif name == "ocr_mode":
            value = {
                "local": "本地 OCR",
                "smart_vision": "智能视觉（推荐）",
                "vision": "纯视觉",
            }.get(str(value), "本地 OCR")
        elif name == "ocr_engine":
            value = {
                "tesseract": "Tesseract",
                "easyocr": "EasyOCR",
            }.get(str(value), "Tesseract")
        variable = tk.StringVar(value=str(value))
        self.variables[name] = variable
        return variable

    def _build(self) -> None:
        header = tk.Frame(self, bg="#f4f7f7", padx=24, pady=20)
        header.pack(fill="x")
        tk.Label(
            header,
            text="应用设置",
            bg="#f4f7f7",
            fg="#173f3b",
            font=("Microsoft YaHei UI", 16, "bold"),
        ).pack(anchor="w")

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=24)

        tools = ttk.Frame(notebook, padding=20)
        recognition = ttk.Frame(notebook, padding=20)
        translation = ttk.Frame(notebook, padding=20)
        notebook.add(tools, text="本地工具")
        notebook.add(recognition, text="识别服务")
        notebook.add(translation, text="翻译服务")

        self._path_row(tools, 0, "FFmpeg", "ffmpeg_path")
        self._path_row(tools, 1, "FFprobe", "ffprobe_path")
        self._path_row(tools, 2, "Tesseract OCR", "tesseract_path")
        self._easyocr_row(tools, 3)
        self._prefill_tools()
        ttk.Label(
            tools,
            text=(
                "FFmpeg/FFprobe 用于读取视频；Tesseract、EasyOCR 用于本地画面识别。\n"
                "打开本页时会自动检测本机工具，找不到时可点下方按钮重试或手动浏览。"
            ),
            style="Muted.TLabel",
            wraplength=540,
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(10, 0))
        ttk.Button(
            tools,
            text="自动检测本机工具",
            command=self._auto_detect,
        ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(12, 0))

        self._section_label(recognition, 0, "语音识别")
        self._entry_row(recognition, 1, "API 地址", "transcription_base_url")
        self._entry_row(recognition, 2, "API Key", "transcription_api_key", secret=True)
        self._entry_row(recognition, 3, "模型", "transcription_model")
        self._entry_row(recognition, 4, "语言代码", "transcription_language")


        self._section_label(recognition, 5, "画面识别", top=22)
        easyocr_available = importlib.util.find_spec("easyocr") is not None
        ttk.Label(recognition, text="识别模式").grid(row=6, column=0, sticky="w", pady=7)
        ttk.Combobox(
            recognition,
            textvariable=self._var("ocr_mode"),
            values=("本地 OCR", "智能视觉（推荐）", "纯视觉"),
            state="readonly",
        ).grid(row=6, column=1, sticky="ew", pady=7)
        ttk.Label(recognition, text="本地 OCR 引擎").grid(
            row=7, column=0, sticky="w", pady=7
        )
        engine_variable = self._var("ocr_engine")
        if not easyocr_available:
            engine_variable.set("Tesseract")
        ttk.Combobox(
            recognition,
            textvariable=engine_variable,
            values=("Tesseract", "EasyOCR") if easyocr_available else ("Tesseract",),
            state="readonly",
        ).grid(row=7, column=1, sticky="ew", pady=7)
        ttk.Label(
            recognition,
            text=(
                "OCR 计算设备"
                if easyocr_available
                else "OCR 计算设备（精简版仅 CPU）"
            ),
        ).grid(row=8, column=0, sticky="w", pady=7)
        device_box = ttk.Combobox(
            recognition,
            textvariable=self._var("ocr_device"),
            values=("自动选择", "GPU", "CPU") if easyocr_available else ("CPU",),
            state="readonly",
        )
        if not easyocr_available:
            device_box.configure(state="disabled")
            self.variables["ocr_device"].set("CPU")
        device_box.grid(row=8, column=1, sticky="ew", pady=7)
        self._entry_row(recognition, 9, "Tesseract 语言", "ocr_language")
        self._entry_row(recognition, 10, "视觉 API 地址", "vision_base_url")
        self._entry_row(recognition, 11, "视觉 API Key", "vision_api_key", secret=True)
        self._entry_row(recognition, 12, "视觉模型", "vision_model")
        recognition.columnconfigure(1, weight=1)

        self._entry_row(translation, 0, "API 地址", "translation_base_url")
        self._entry_row(translation, 1, "API Key", "translation_api_key", secret=True)
        self._entry_row(translation, 2, "模型", "translation_model")
        self._entry_row(translation, 3, "每批字幕数", "translation_batch_size")
        ttk.Label(translation, text="默认导出").grid(
            row=4, column=0, sticky="w", pady=7, padx=(0, 16)
        )
        ttk.Combobox(
            translation,
            textvariable=self._var("export_mode"),
            values=("译文", "双语", "原文"),
            state="readonly",
        ).grid(row=4, column=1, sticky="ew", pady=7)
        self._check_row(translation, 5, "启用审校 Agent", "enable_review_agent")
        self._check_row(translation, 6, "启用术语记忆", "enable_term_memory")

        ttk.Label(
            translation,
            text="兼容 OpenAI Chat Completions 的服务均可使用。",
            style="Muted.TLabel",
            wraplength=430,
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=(10, 0))
        translation.columnconfigure(1, weight=1)

        footer = tk.Frame(self, bg="#f4f7f7", padx=24, pady=20)
        footer.pack(fill="x")
        ttk.Button(footer, text="取消", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(
            footer,
            text="保存设置",
            style="Accent.TButton",
            command=self._save,
        ).pack(side="right")

    def _section_label(
        self, parent: ttk.Frame, row: int, text: str, top: int = 0
    ) -> None:
        ttk.Label(parent, text=text, style="Section.TLabel").grid(
            row=row, column=0, columnspan=2, sticky="w", pady=(top, 8)
        )

    def _entry_row(
        self,
        parent: ttk.Frame,
        row: int,
        label: str,
        name: str,
        secret: bool = False,
    ) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=7, padx=(0, 16))
        ttk.Entry(
            parent,
            textvariable=self._var(name),
            show="*" if secret else "",
        ).grid(row=row, column=1, sticky="ew", pady=7)
        parent.columnconfigure(1, weight=1)

    def _check_row(self, parent: ttk.Frame, row: int, label: str, name: str) -> None:
        variable = tk.BooleanVar(value=bool(getattr(self.config_data, name)))
        self.variables[name] = variable
        ttk.Checkbutton(
            parent, text=label, variable=variable,
        ).grid(row=row, column=0, columnspan=2, sticky="w", pady=7)


    def _path_row(self, parent: ttk.Frame, row: int, label: str, name: str) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=7, padx=(0, 16))
        ttk.Entry(parent, textvariable=self._var(name), width=42).grid(
            row=row, column=1, sticky="ew", pady=7
        )
        ttk.Button(
            parent,
            text="浏览",
            command=lambda key=name: self._browse(key),
        ).grid(row=row, column=2, padx=(8, 0), pady=7)
        parent.columnconfigure(1, weight=1)

    def _easyocr_row(self, parent: ttk.Frame, row: int) -> None:
        """EasyOCR 是 Python 库，只显示安装状态，不参与路径保存。"""
        ttk.Label(parent, text="EasyOCR").grid(
            row=row, column=0, sticky="w", pady=7, padx=(0, 16)
        )
        variable = tk.StringVar(value="正在检测…")
        self.variables["easyocr_path"] = variable
        ttk.Entry(parent, textvariable=variable, state="readonly", width=42).grid(
            row=row, column=1, sticky="ew", pady=7
        )
        ttk.Label(
            parent,
            text="EasyOCR 是 Python 库，无需选路径，只显示安装状态。",
            style="Muted.TLabel",
        ).grid(row=row + 1, column=0, columnspan=3, sticky="w", pady=(0, 4))
        parent.columnconfigure(1, weight=1)

    def _browse(self, name: str) -> None:
        selected = filedialog.askopenfilename(
            parent=self,
            title="选择可执行文件",
            filetypes=[("可执行文件", "*.exe"), ("所有文件", "*.*")],
        )
        if selected:
            self.variables[name].set(selected)

    def _prefill_tools(self) -> None:
        """打开设置时，当前路径无效则自动填入探寻到的完整路径。"""
        for name in ("ffmpeg", "ffprobe", "tesseract"):
            variable = self.variables[f"{name}_path"]
            current = str(variable.get()).strip()
            if current and Path(current).expanduser().is_file():
                continue
            found = discover_tool(name)
            if found:
                variable.set(found)
        self.variables["easyocr_path"].set(easyocr_status_text())

    def _auto_detect(self) -> None:
        found = discover_all_tools()
        for name, path in found.items():
            self.variables[f"{name}_path"].set(path)
        self.variables["easyocr_path"].set(easyocr_status_text())
        missing = [name for name in TOOL_KINDS if name not in found]
        if missing:
            messagebox.showinfo(
                "自动检测",
                "已找到：" + "、".join(found.values()) + "\n未找到：" + "、".join(missing),
                parent=self,
            )
        else:
            messagebox.showinfo("自动检测", "已自动找到全部工具。", parent=self)

    def _save(self) -> None:
        try:
            for name, variable in self.variables.items():
                if name == "easyocr_path":
                    continue
                if isinstance(variable, tk.BooleanVar):
                    setattr(self.config_data, name, bool(variable.get()))
                    continue
                value: str | int = variable.get().strip()
                if name == "translation_batch_size":
                    value = max(1, min(50, int(value)))
                elif name == "export_mode":
                    value = {"译文": "translated", "双语": "bilingual", "原文": "source"}[value]
                elif name == "ocr_device":
                    value = {"自动选择": "auto", "GPU": "gpu", "CPU": "cpu"}[value]
                elif name == "ocr_mode":
                    value = {
                        "本地 OCR": "local",
                        "智能视觉（推荐）": "smart_vision",
                        "纯视觉": "vision",
                    }[value]
                elif name == "ocr_engine":
                    value = {"Tesseract": "tesseract", "EasyOCR": "easyocr"}[value]
                setattr(self.config_data, name, value)
            save_config(self.config_data)
        except ValueError:
            messagebox.showerror("设置错误", "每批字幕数必须是 1 到 50 的整数。", parent=self)
            return
        self.on_saved()
        self.destroy()
