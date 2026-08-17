"""One-click build script for SubtitleStudio.

Workaround for Python 3.10.0: dis._unpack_opargs has a bug that makes
PyInstaller crash while analyzing rich/color.py with
"IndexError: tuple index out of range". We patch it before running.
"""

import dis
import sys


def _fixed_unpack_opargs(code):
    extended_arg = 0
    for i in range(0, len(code), 2):
        op = code[i]
        if op >= dis.HAVE_ARGUMENT:
            arg = code[i + 1] | extended_arg
            extended_arg = (arg << 8) if op == dis.EXTENDED_ARG else 0
        else:
            arg = None
            extended_arg = 0
        yield (i, op, arg)


dis._unpack_opargs = _fixed_unpack_opargs

from PyInstaller.__main__ import run  # noqa: E402

sys.argv = [
    "pyinstaller",
    "--noconfirm",
    "--clean",
    "--windowed",
    "--name", "SubtitleStudio",
    "--onedir",
    "--collect-all", "chromadb",
    "--exclude-module", "torch",
    "--exclude-module", "torchvision",
    "--exclude-module", "easyocr",
    "--exclude-module", "matplotlib",
    "--exclude-module", "pandas",
    "--exclude-module", "scipy",
    "--exclude-module", "scikit-image",
    "--exclude-module", "scikit-learn",
    "--exclude-module", "modelscope",
    "--exclude-module", "kubernetes",
    "--exclude-module", "mlxtend",
    "--exclude-module", "aistudio-sdk",
    "app.py",
]

run()
