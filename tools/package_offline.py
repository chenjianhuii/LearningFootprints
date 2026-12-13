"""Build a double-clickable copy without changing the GitHub Pages source.

Usage: python tools/package_offline.py ../LearningFootprints-offline
"""

import argparse
import base64
import json
import re
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

DOCS = Path(__file__).resolve().parents[1] / "docs"
# File URLs typically prohibit fetch() and external module graphs. The offline
# edition loads the equivalent data as classic scripts, one response at a time.
LOADER = """
function offlineData(path) {
  return new Promise((resolve, reject) => {
    const file = document.createElement('script')
    file.src = path + '.js'
    file.receive = data => {
      file.remove()
      if (path.endsWith('.bin')) {
        resolve(Uint8Array.from(atob(data), c => c.charCodeAt(0)).buffer)
      } else resolve(JSON.parse(data))
    }
    file.onerror = () => reject(Error('Missing file ' + path))
    document.head.append(file)
  })
}
"""


def bundle_article():
    # The entry module imports the figure renderers, which all use shared.js.
    parts = [LOADER]
    article = DOCS / "article"
    for name in ["shared", "results", "geometry", "training", "units", "film", "story"]:
        text = (article / (name + ".js")).read_text()
        text = re.sub(
            r"""^import\s*\{[^}]+\}\s*from\s*["'][^'"]+['"]\s*$""", "", text, flags=re.MULTILINE
        )
        text = re.sub("^export ", "", text, flags=re.MULTILINE)
        if name == "shared":
            start = text.index("    files.set(url, fetch(")
            end = text.index("  return files.get(url)", start)
            text = (
                text[:start]
                + """    files.set(url, offlineData('article/' + url))
  }
"""
                + text[end:]
            )
        parts.append(text)
    return "(() => {\n'use strict'\n" + "\n".join(parts) + "\n})()\n"


def bundle_explorer():
    source = (DOCS / "app.js").read_text()
    start = source.index("    const promise = fetch(")
    end = source.index("    cache.set(path, promise);", start)
    return (
        LOADER
        + source[:start]
        + '    const promise = offlineData("data/" + path);\n'
        + source[end:]
    )


def build(dest):
    if dest.is_relative_to(DOCS):
        raise ValueError("Choose a directory outside the website.")
    for path in DOCS.rglob("*"):
        if not path.is_file() or (path.suffix == ".js" and path.name != "katex.min.js"):
            continue
        file = dest / path.relative_to(DOCS)
        file.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in [".json", ".bin"]:
            data = (
                path.read_text()
                if path.suffix == ".json"
                else base64.b64encode(path.read_bytes()).decode()
            )
            file.with_name(file.name + ".js").write_text(
                "document.currentScript.receive(" + json.dumps(data) + ")"
            )
            if file.parent.name in ["article", "data"] and path.suffix == ".json":
                copyfile(path, file)
        elif path.suffix == ".html":
            content = path.read_text().replace('type="module"', "defer")
            content = re.sub('<link rel="preload"[^>]*>', "", content)
            content = content.replace('href="./"', 'href="./index.html"')
            content = content.replace('href="../"', 'href="../index.html"').replace(
                'href="../#', 'href="../index.html#'
            )
            content = content.replace(
                "https://github.com/chenjianhuii/LearningFootprints/blob/main/tools/", "../tools/"
            )
            file.write_text(content)
        else:
            copyfile(path, file)
    (dest / "article/story.js").write_text(bundle_article())
    (dest / "app.js").write_text(bundle_explorer())
    (dest / "tools").mkdir(exist_ok=True)
    for name in ["build_article.py", "check_repeatability.py", "compare_directions.py"]:
        copyfile(DOCS.parent / "tools" / name, dest / "tools" / name)
    copyfile(DOCS.parent / "LICENSE", dest / "LICENSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(exist_ok=False)
    build(folder)
    archive = folder.with_name(folder.name + ".zip")
    with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=5) as out:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                out.write(path, path.relative_to(folder.parent))
    print(archive)
