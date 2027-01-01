# PyInstaller recipe for the Windows app: python packaging/licences.py windows defectvision/web/licences.txt
#                                         pyinstaller packaging/defectvision.spec
import sys
from pathlib import Path

root = Path(SPECPATH).parent
sys.path.insert(0, str(root))
datas = [(str(root / a), b) for a, b in (
    ("config.yaml", "."), ("LICENSE", "."), ("THIRD_PARTY.md", "."), ("samples", "samples"), ("defectvision/web", "defectvision/web"),
    ("models/yolo_defects.onnx", "models"), ("models/unet_defects.onnx", "models"))]

a = Analysis([str(root / "packaging" / "launcher.py")], pathex=[str(root)], datas=datas,
             hiddenimports=["webview.platforms.winforms", "webview.platforms.edgechromium"],
             excludes=["torch", "torchvision", "ultralytics", "ultralytics_platform", "skimage", "scipy", "sympy", "networkx", "onnx",
                       "onnxscript", "matplotlib", "pandas", "tkinter", "pytest", "IPython"])
a.binaries = [b for b in a.binaries if "videoio_ffmpeg" not in b[0]]  # only photos are opened, never video
pyz = PYZ(a.pure)
icon, version = str(root / "packaging" / "defectvision.ico"), str(root / "build" / "version.txt")
window = EXE(pyz, a.scripts, exclude_binaries=True, name="DefectVision", console=False, icon=icon, version=version)
console = EXE(pyz, a.scripts, exclude_binaries=True, name="defectvision-cli", console=True, icon=icon, version=version)
COLLECT(window, console, a.binaries, a.datas, name="DefectVision")
