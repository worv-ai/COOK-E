"""Download asset archives from the pinned RoboCasa release's upstream registry.

No RoboCasa import or training environment is needed. ZIPs are cached outside
Git; extraction merges archive members without deleting existing asset trees.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {"kitchen": ("textures", "fixtures", "fixtures_lightwheel"), "objaverse": ("objaverse",)}


def extract(archive, destination):
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        bad = zipped.testzip()
        if bad:
            raise ValueError(f"Corrupt archive member: {bad}")
        zipped.extractall(destination)


def download_asset(key, url, assets, cache):
    parent = assets / "objects" if key == "objaverse" else assets
    archive = cache / f"{key}.zip"
    marker = cache / f"{key}.complete.json"
    target = parent / ("fixtures" if key.startswith("fixtures") else key)
    if marker.is_file():
        previous = json.loads(marker.read_text())
        if previous.get("url") != url:
            raise ValueError(f"Cached {key} is from a different URL; remove {archive} and {marker} before retrying.")
        if target.is_dir() and previous.get("asset_root") == str(assets.resolve()):
            print(f"Already extracted {key}; run --smoke-test to verify required assets.", flush=True)
            return
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {key} (large asset archive): {url}", flush=True)
    if not archive.is_file():
        partial = archive.with_suffix(".zip.part")
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-", "--output", str(partial), url],
            check=True,
        )
        partial.rename(archive)
    with tempfile.TemporaryDirectory(prefix="extract_", dir=cache) as temp:
        extract(archive, Path(temp))
        expected = Path(temp) / target.name
        if not expected.is_dir():
            raise ValueError(f"Unexpected archive layout in {archive}; expected {target.name}/")
        shutil.copytree(expected, target, dirs_exist_ok=True)
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    marker.write_text(
        json.dumps({"url": url, "asset_root": str(assets.resolve()), "sha256": digest.hexdigest()}, indent=2)
    )
    print(f"Extracted {key} into {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robocasa-root", type=Path, default=ROOT / "third_party/robocasa")
    parser.add_argument("--type", nargs="+", choices=GROUPS, default=["kitchen"])
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "downloads/kitchen")
    args = parser.parse_args()
    assets = args.robocasa_root.resolve() / "robocasa/models/assets"
    registry = assets / "box_links/box_links_assets.json"
    if not registry.is_file():
        parser.error("RoboCasa sources are missing. Run bash scripts/tools/setup_kitchen.sh first.")
    links = json.loads(registry.read_text())
    for group in dict.fromkeys(args.type):
        for key in GROUPS[group]:
            shared = links[key].rstrip("/")
            base, identifier = shared.rsplit("/s/", 1)
            url = f"{base}/shared/static/{identifier}.zip"
            download_asset(key, url, assets, args.cache_dir)


if __name__ == "__main__":
    main()
