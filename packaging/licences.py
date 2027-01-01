"""Collect the licence texts of everything inside an app: python packaging/licences.py windows|android OUT"""
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# What ends up inside each app. The Android libraries are built from the same projects as these Python packages.
ANDROID = ["opencv-python", "onnxruntime"]


def needed(names):
    """The packages in requirements.txt and everything they need themselves."""
    from packaging.requirements import Requirement
    found, todo = {}, list(names)
    while todo:
        name = todo.pop().lower().replace("_", "-")
        if name in found:
            continue
        try:
            found[name] = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue  # only needed on another system
        for line in found[name].requires or []:
            r = Requirement(line)
            if r.marker is None or r.marker.evaluate({"extra": ""}):
                todo.append(r.name)
    return [found[k] for k in sorted(found)]


def texts(dist):
    for f in dist.files or []:
        if any(w in f.name.upper() for w in ("LICENSE", "LICENCE", "COPYING", "NOTICE")) and f.suffix.lower() in ("", ".txt", ".md", ".rst"):
            path = Path(dist.locate_file(f))
            if path.exists():
                yield f.name, path.read_text(encoding="utf-8", errors="replace").strip()


def main(kind, out):
    from packaging.requirements import Requirement
    lines = [x.split("#")[0].strip() for x in (ROOT / "requirements.txt").read_text().splitlines()]
    names = ANDROID if kind == "android" else [Requirement(x).name for x in lines if x] + ["pyinstaller"]
    parts = ["DefectVision is free software under the GNU Affero General Public License, version 3 or later.\n"
             "It contains the work of others, listed here with their licences.",
             (ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8").strip()]
    dists = [metadata.distribution(n) for n in names] if kind == "android" else needed(names)
    for d in dists:
        found = list(texts(d))
        licence = d.metadata.get("License-Expression") or d.metadata.get("License") or "see its web page"
        parts.append(f"{d.metadata['Name']} {d.version}\n" + "\n\n".join(t for _, t in found) if found
                     else f"{d.metadata['Name']} {d.version}\nLicence: {licence[:300]}")
    if kind == "windows":
        python = Path(sys.base_prefix) / "LICENSE.txt"
        parts.append(f"Python {sys.version.split()[0]}\n" + (python.read_text(encoding="utf-8") if python.exists() else "PSF-2.0, https://docs.python.org/3/license.html"))
    parts.append((ROOT / "LICENSE").read_text(encoding="utf-8"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(("\n\n" + "=" * 90 + "\n\n").join(parts), encoding="utf-8")
    print(f"{out}: {len(dists)} packages, {out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
