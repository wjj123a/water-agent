"""Build a fresh Windows onedir distribution with the locked bundle dependency group."""

import hashlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import tomllib
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path("water_agent/coding_agent/modes/gui/static")
APP = "WaterAgent"
ARCHIVE = "WaterAgent-Windows-x64.zip"
PRIVATE = {
    ".water_agent", ".git", ".venv", ".idea", ".env", "auth.json", "providers.json", "gui.json",
    "model-preferences.json", "trust.json", "settings.json", "sessions", "tests", "examples", "__pycache__",
}


def package(folder: Path, output: Path) -> Path:
    """Only package the onedir tree. Reject personal data, links and incomplete builds."""
    assets = folder / "_internal" / STATIC
    required = [folder / f"{APP}.exe", *(assets / name for name in ("index.html", "css/app.css", "js/app.js"))]
    if not all(p.is_file() for p in required):
        raise ValueError("Missing executable or GUI resources")
    files = []
    for item in sorted(folder.rglob("*")):
        parts = [p.lower() for p in item.relative_to(folder).parts]
        if (item.is_symlink() or item.is_junction() or not item.resolve().is_relative_to(folder.resolve())
                or PRIVATE.intersection(parts) or parts[-1].startswith(".env.")
                or item.suffix.lower() in {".jsonl", ".log", ".key", ".p12", ".pfx", ".db"}):
            raise ValueError(f"Excluded path in distribution: {item.relative_to(folder)}")
        if item.is_file():
            files.append(item)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / ARCHIVE
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=6) as bundle:
        for item in files:
            bundle.write(item, APP + "/" + item.relative_to(folder).as_posix())
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    (output / "SHA256SUMS.txt").write_text(f"{digest}  {archive.name}\n", encoding="ascii", newline="\n")
    return archive


def icon(target: Path) -> None:
    """Use the same water drop as the GUI, including the gradient."""
    from PIL import Image
    from resvg_py import svg_to_bytes

    html = (ROOT / STATIC / "index.html").read_text(encoding="utf-8")
    mark = html.split('<symbol id="mark"', 1)[1].split(">", 1)[1].split("</symbol>", 1)[0]
    gradient = html.split("<defs>", 1)[1].split("<symbol", 1)[0]
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 0 40 40" width="256" height="256">'
           f'<defs>{gradient}</defs>{mark}</svg>')
    with Image.open(io.BytesIO(svg_to_bytes(svg_string=svg))) as image:
        image.save(target, sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])


def notices(folder: Path) -> None:
    dest = folder / "licenses"
    for dist in metadata.distributions():
        name = re.sub(r"[^A-Za-z0-9_.-]", "-", dist.name)
        for entry in dist.files or ():
            if ".dist-info/" not in str(entry) or not entry.name.lower().startswith(("license", "notice", "copying")):
                continue
            target = dest / name / entry.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(entry.locate().read_bytes())
    (dest / "python.txt").write_bytes((Path(sys.base_prefix) / "LICENSE.txt").read_bytes())


def bundle_packages(folder: Path) -> None:
    """只复制随应用提供的可选示例，不带项目设置、用户数据或缓存。"""
    samples = {
        ROOT / "packages/ecommerce": ("extensions/shop.py", "prompts/shop-report.md",
                                      "skills/shop-analysis/SKILL.md", "data/daily.csv", "data/products.csv"),
        ROOT / "examples/package_demo/study": ("extensions/lesson.py", "prompts/teach.md",
                                              "skills/trace-code/SKILL.md", "themes/ocean.json"),
    }
    for root, files in samples.items():
        for name in ("water-package.json", *files):
            source = root / name
            if not source.is_file() or source.resolve() != source:
                raise ValueError(f"Invalid sample resource: {source}")
            target = folder / "_internal/bundled-packs" / root.name / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def build(output: Path | None = None) -> None:
    if sys.platform != "win32" or platform.machine().upper() != "AMD64" or sys.maxsize <= 2**32:
        raise SystemExit("Build on Windows x64 with 64-bit Python")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    (ROOT / "build").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "build") as tmp:
        stage = Path(tmp)
        icon(stage / "app.ico")
        # Only explicitly shipped GUI assets are copied alongside analyzed Python code.
        args = [
            sys.executable, "-I", "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed", "--noupx",
            "--name", APP, "--icon", str(stage / "app.ico"), "--paths", str(ROOT),
            "--specpath", str(stage), "--workpath", str(stage / "work"), "--distpath", str(stage / "out"),
            "--add-data", f"{ROOT / STATIC}:{STATIC.as_posix()}",
            "--hidden-import", "webview.platforms.edgechromium", "--hidden-import", "win32crypt",
            "--collect-data", "jsonschema_specifications", "--copy-metadata", "openai",
            "--exclude-module", "tests", "--exclude-module", "examples", "--exclude-module", "mypy",
            str(ROOT / "scripts/windows/launcher.py"),
        ]
        env = {name: val for name, val in os.environ.items()
               if not name.upper().endswith(("_KEY", "_TOKEN", "_PASSWORD", "_SECRET"))}
        subprocess.run(args, cwd=stage, env=env, check=True)
        folder = stage / "out" / APP
        bundle_packages(folder)
        notices(folder)
        guide = (ROOT / "scripts/windows/README.txt").read_text(encoding="utf-8")
        (folder / "README.txt").write_text(guide.replace("{version}", version), encoding="utf-8-sig")
        print(package(folder, output or ROOT / "dist" / f"v{version}"))


if __name__ == "__main__":
    build()
