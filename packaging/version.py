"""Write build/version.txt, the details Windows shows for the exe files. Prints the version."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from defectvision import __version__  # noqa: E402

numbers = tuple(int(v) for v in __version__.split(".")) + (0,)
strings = {"CompanyName": "Aeint Kyi Pyar Soe", "FileDescription": "DefectVision", "FileVersion": __version__, "ProductName": "DefectVision",
           "ProductVersion": __version__, "LegalCopyright": "AGPL-3.0-or-later", "OriginalFilename": "DefectVision.exe"}
(root / "build").mkdir(exist_ok=True)
(root / "build" / "version.txt").write_text(f"""VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}),
  kids=[StringFileInfo([StringTable('040904B0', [{', '.join(f'StringStruct({k!r}, {v!r})' for k, v in strings.items())}])]),
        VarFileInfo([VarStruct('Translation', [1033, 1200])])])
""", encoding="utf-8")
print(__version__)
