# -*- mode: python ; coding: utf-8 -*-
"""Agrista GUI PyInstaller spesifikasyonu (onedir, pencere modu)."""
from pathlib import Path
import re
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

_pyproject = Path(SPECPATH).parent / "pyproject.toml"
_m = re.search(r'^version\s*=\s*"([^"]+)"', _pyproject.read_text(encoding="utf-8"), re.M)
_SURUM = _m.group(1) if _m else "1.0.0"

a = Analysis(
    ["../agrista/gui/main.py"],
    pathex=[".."],
    hiddenimports=collect_submodules("agrista") + ["openpyxl"],
    datas=collect_data_files("matplotlib"),
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True,
    name="Agrista", console=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Agrista")

if sys.platform == "darwin":
    BUNDLE(
        coll, name="Agrista.app",
        bundle_identifier="com.agrista.desktop",
        info_plist={"CFBundleShortVersionString": _SURUM,
                    "NSHighResolutionCapable": True},
    )
