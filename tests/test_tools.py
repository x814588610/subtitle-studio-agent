import unittest

from subtitle_studio.tools import TOOL_KINDS, discover_all_tools, discover_tool, easyocr_status_text


class ToolsDiscoveryTests(unittest.TestCase):
    def test_discover_tool_returns_path_or_none(self) -> None:
        for kind in TOOL_KINDS:
            result = discover_tool(kind)
            self.assertTrue(result is None or isinstance(result, str))

    def test_discover_all_tools_returns_only_found_tools(self) -> None:
        found = discover_all_tools()
        self.assertIsInstance(found, dict)
        for kind, path in found.items():
            self.assertIn(kind, TOOL_KINDS)
            self.assertIsInstance(path, str)
            self.assertTrue(path.endswith((".exe", kind)))

    def test_easyocr_status_text_is_always_a_string(self) -> None:
        self.assertIsInstance(easyocr_status_text(), str)


if __name__ == "__main__":
    unittest.main()


class SettingsDialogBuildTests(unittest.TestCase):
    def test_dialog_builds_all_tabs_and_footer(self) -> None:
        """打开设置框必须完整构建：工具变量、三块主结构和底部按钮都在。"""
        import tkinter as tk

        from subtitle_studio.config import AppConfig
        from subtitle_studio.settings_dialog import SettingsDialog

        SettingsDialog.grab_set = lambda self: None  # 测试环境不需要抢焦点
        root = tk.Tk()
        root.withdraw()
        try:
            dialog = SettingsDialog(root, AppConfig(), lambda: None)
            dialog.withdraw()
            try:
                dialog.update_idletasks()
                self.assertIn("ffmpeg_path", dialog.variables)
                self.assertIn("ffprobe_path", dialog.variables)
                self.assertIn("tesseract_path", dialog.variables)
                self.assertIn("easyocr_path", dialog.variables)
                self.assertGreaterEqual(len(dialog.winfo_children()), 3)
            finally:
                dialog.destroy()
        finally:
            root.destroy()

    def test_engine_combo_includes_easyocr_when_available(self) -> None:
        import importlib.util
        import tkinter as tk
        from tkinter import ttk

        from subtitle_studio.config import AppConfig
        from subtitle_studio.settings_dialog import SettingsDialog

        SettingsDialog.grab_set = lambda self: None  # 测试环境不需要抢焦点
        root = tk.Tk()
        root.withdraw()
        try:
            dialog = SettingsDialog(root, AppConfig(), lambda: None)
            dialog.withdraw()
            try:
                dialog.update_idletasks()
                boxes: list[ttk.Combobox] = []
                pending = list(dialog.winfo_children())
                while pending:
                    widget = pending.pop()
                    if isinstance(widget, ttk.Combobox):
                        boxes.append(widget)
                    pending.extend(widget.winfo_children())
                values = {value for box in boxes for value in box.cget("values")}
                expected = importlib.util.find_spec("easyocr") is not None
                self.assertEqual("EasyOCR" in values, expected)
                self.assertIn("智能视觉（推荐）", values)
                self.assertIn("纯视觉", values)
            finally:
                dialog.destroy()
        finally:
            root.destroy()
