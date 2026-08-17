# 字幕工坊 Agent 版（Subtitle Studio Agent）

面向 Windows 的桌面字幕提取与翻译工具。项目将视频字幕识别、OpenAI 兼容接口、
Chroma 术语记忆、多 Agent 翻译审校、LangGraph 编排和自动化评估整合为一条完整流水线。

## 核心能力

- 三条识别路径：视频内嵌文本字幕轨、OpenAI 兼容语音识别接口、画面 OCR。
- 三种画面 OCR 模式：
  - 本地 OCR：Tesseract 或 EasyOCR，不消耗视觉 API。
  - 智能视觉：本地分段和文字筛选后，将关键帧交给视觉模型批量识别。
  - 纯视觉：逐帧调用兼容视觉接口，精度优先但耗时和调用量更高。
- Agent 翻译：术语检索、翻译、审校和带反馈重译由 LangGraph 编排，最多审校两轮。
- Chroma 术语记忆：精确匹配用于生产注入，语义检索用于术语查询，数据跨会话保存。
- 回归评估：固定考卷、程序规则、LLM-as-judge 和裁判区分度检查。
- 桌面工作流：视频预览、OCR 区域框选、工具自动检测、任务取消和 SRT 导出。
- 本地安全：API Key 使用 Windows DPAPI 加密，日志不会记录密钥。

## 处理流程

```mermaid
flowchart LR
    A["视频文件"] --> B{"识别路径"}
    B --> C["字幕轨提取"]
    B --> D["语音识别"]
    B --> E["本地 OCR / 智能视觉 / 纯视觉"]
    C --> F["统一字幕片段"]
    D --> F
    E --> F
    F --> G["Chroma 术语检索"]
    G --> H["翻译 Agent"]
    H --> I["审校 Agent"]
    I --> J{"通过或达到两轮"}
    J -->|否| H
    J -->|是| K["SRT 导出"]
```

## 技术栈

| 模块 | 技术 |
|---|---|
| 桌面界面 | Python、Tkinter |
| 媒体处理 | FFmpeg、FFprobe |
| 本地 OCR | Tesseract、EasyOCR、OpenCV |
| 模型接口 | OpenAI 兼容的翻译、语音和视觉 API |
| Agent 编排 | LangGraph |
| 术语记忆 | ChromaDB、FastEmbed、ONNX Runtime |
| 测试与质量 | unittest、Ruff、LLM-as-judge |
| 打包 | PyInstaller onedir |

## 环境要求

- Windows 10/11。
- Python 3.10 或更高版本。
- FFmpeg 和 FFprobe：处理视频时必需，程序可自动检测常见安装位置。
- Tesseract：选择 Tesseract 本地 OCR 时需要，可在设置中指定路径。
- EasyOCR：由 Python 依赖安装，首次使用可能下载识别模型。

## 快速开始

```bat
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

也可以在依赖安装完成后双击 `run.bat`，它会使用系统中的 Python 3 启动应用。

首次启动后，在“设置”中配置所需接口。翻译、语音识别和视觉识别均使用
OpenAI 兼容地址；只使用字幕轨或本地 OCR 时，不需要视觉 API。

应用配置、翻译缓存和术语库默认保存在：

```text
%LOCALAPPDATA%\SubtitleStudioAgent\
```

也可以通过 `SUBTITLE_STUDIO_DATA_DIR` 环境变量覆盖该目录。

## 测试与评估

```bat
py -3 -m unittest discover -v
py -3 -m ruff check .
py -3 eval_regression.py
```

媒体集成测试需要 `ffmpeg` 和 `ffprobe` 位于 PATH。`eval_regression.py` 会调用翻译
模型，可读取应用配置中的密钥，或读取 `DEEPSEEK_API_KEY` 环境变量。

## 项目结构

```text
subtitle_studio/
  api.py              OpenAI 兼容 HTTP 客户端
  media.py            视频探测、抽帧、音频和字幕轨处理
  recognition.py      Tesseract、EasyOCR 与视觉识别
  translation.py      LangGraph 翻译和审校流程
  terms.py            Chroma 术语记忆
  settings_dialog.py  设置界面
  ui.py               主窗口与后台任务调度
tests/                 单元测试和小型媒体 fixture
eval_regression.py     固定评估集与 LLM 裁判
build.py               PyInstaller 精简版构建脚本
```

## 打包

```bat
py -3 -m pip install -r requirements-dev.txt
build.bat
```

当前 `build.py` 构建精简版 onedir 包，并排除 EasyOCR、Torch 等大型依赖。
PyInstaller 构建会收集 ChromaDB，但不会自动打包 FFmpeg、Tesseract 或 tessdata；
发布时需要单独提供这些工具，或让用户通过设置页自动检测本机安装。

## 已知限制

- 花体、描边复杂、尺寸过小或停留时间很短的字幕仍可能被本地 OCR 漏识别。
- 云端视觉服务可能执行内容审核、限制图片数量或触发速率限制，这些限制无法由客户端解除。
- 智能视觉每批最多提交 5 张关键帧并最多并行 2 批；不同服务的多图限制可能不同。
- EasyOCR 和 FastEmbed 首次使用时需要下载模型，耗时取决于网络环境。

## 数据与隐私

- API Key 使用 Windows DPAPI 加密后保存在本机。
- 视频、字幕、日志、缓存、术语库和模型文件均被 Git 忽略。
- 选择云端语音或视觉模式时，相应的音频或关键帧会发送给用户配置的服务商。

## License

MIT
