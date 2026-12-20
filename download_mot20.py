"""Download the two official MOT20 training previews and their labels."""

from pathlib import Path
import hashlib
import json
import requests

ROOT = Path(__file__).parent
SOURCES = {
    "MOT20-02-preview.mp4": "https://motchallenge.net/sequenceVideos/MOT20-02-raw.mp4",
    "MOT20-03-preview.mp4": "https://motchallenge.net/sequenceVideos/MOT20-03-raw.mp4",
    "MOT20Labels.zip": "https://motchallenge.net/data/MOT20Labels.zip",
}

manifest = {}
for name, url in SOURCES.items():
    path = ROOT / name
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".part")
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        output.write(chunk)
        temporary.replace(path)
    digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    manifest[name] = {"source_url": url, "bytes": path.stat().st_size, "sha256": digest}
    print(f"{name}: {path.stat().st_size / 1_000_000:.1f} MB, SHA256 {digest}", flush=True)

(ROOT / "mot20_download_manifest.json").write_text(json.dumps(manifest, indent=2))
