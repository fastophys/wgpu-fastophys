"""
Copies the browser version into one folder, ready to upload to a static web server with HTTPS, in the layout of the
repository: the page of js/ (index.html, src/ and vendor/) without the documentation, the tests and the npm files of
js/, the WGSL kernels of kernels/ that src/core/gpu.js loads from ../../../kernels/, and the files that js/index.html
loads from js/node_modules/ with the modules that they import and the licenses of their packages. At the top and in
every other folder without one, an index.html that opens js/, so that no web server lists the files of a folder: only
the page of js/ can be browsed. The files that the page loads stay public, as a browser must load them.

Usage: python js/build_site.py [destination], from anywhere; the destination is site/ in the repository by default.
The destination of an earlier run is replaced, any other one must be new or empty.
"""

import os
import re
import shutil
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
# the folder of the page
PAGE = REPOSITORY / "js"
# the modules that a JavaScript module imports by a relative path: import ... from "./x.js", export ... from "./x.js",
# import "./x.js"
RELATIVE_IMPORT = re.compile(r"""\b(?:from|import)\s*["'](\.\.?/[^"']+)["']""")


def get_redirect(url: str) -> str:
    """an HTML page that opens url"""
    return f"""<!doctype html>
<meta charset="utf-8" />
<title>masknmf demixing</title>
<meta http-equiv="refresh" content="0; url={url}" />
<a href="{url}">masknmf demixing</a>
"""


def copy(source: Path, destination: Path):
    """copies source to its place in the repository's layout under destination"""
    target = destination / source.relative_to(REPOSITORY)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def copy_module(source: Path, destination: Path, copied: set[Path]):
    """
    copies a JavaScript file and the modules that it imports by relative paths, recursively, their paths without . and
    .. but with their symbolic links, so that they stay in the repository
    """
    if source in copied:
        return
    copied.add(source)
    copy(source, destination)
    for path in RELATIVE_IMPORT.findall(source.read_text(encoding="utf-8")):
        copy_module(Path(os.path.normpath(source.parent / path)), destination, copied)


def main():
    destination = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else REPOSITORY / "site"
    # the index.html at the top marks a destination of an earlier run
    top = destination / "index.html"
    if top.exists() and top.read_text(encoding="utf-8") == get_redirect("js/"):
        shutil.rmtree(destination)
    elif destination.exists() and any(destination.iterdir()):
        sys.exit(f"{destination} is not empty and not from build_site.py, choose a new or empty folder")
    destination.mkdir(parents=True, exist_ok=True)

    # the page, its modules and the bundle of vendor/; the documentation, the tests and the npm files of js/ must not
    # be public
    copy(PAGE / "index.html", destination)
    for folder in ("src", "vendor"):
        shutil.copytree(PAGE / folder, destination / "js" / folder)
    for source in (REPOSITORY / "kernels").glob("*.wgsl"):
        copy(source, destination)

    # the scripts and modules of index.html in node_modules, and the licenses of their packages
    html = (PAGE / "index.html").read_text(encoding="utf-8")
    copied = set()
    packages = set()
    for path in sorted(set(re.findall(r"""["']\./(node_modules/[^"']+)""", html))):
        copy_module(PAGE / path, destination, copied)
        parts = Path(path).parts
        packages.add(Path(*parts[: 3 if parts[1].startswith("@") else 2]))
    for package in sorted(packages):
        for license_file in (PAGE / package).glob("LICENSE*"):
            copy(license_file, destination)

    # an index.html that opens js/ in every folder without one, the top included: no folder lists its files
    for folder in [destination, *(path for path in destination.rglob("*") if path.is_dir())]:
        if not (folder / "index.html").exists():
            url = Path(os.path.relpath(destination / "js", folder)).as_posix()
            (folder / "index.html").write_text(get_redirect(f"{url}/"), encoding="utf-8")
    n_files = sum(1 for path in destination.rglob("*") if path.is_file())
    n_bytes = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
    print(f"{destination}: {n_files} files, {n_bytes / 2**20:.1f} MiB, open js/ or the top of the site")


if __name__ == "__main__":
    main()
