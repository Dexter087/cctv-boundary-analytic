"""Fetch only the selected UA-DETRAC folders from a public ZIP mirror.

The remote ZIP supports HTTP byte ranges. Each sequence occupies one contiguous
span, so this avoids downloading the full 5.6 GB archive.
"""

from pathlib import Path
from remotezip import RemoteZip
import requests
import struct
import zlib


ROOT = Path(__file__).parent
OUT = ROOT / "data" / "ua_detrac"
URL = "https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/main/ua_detrac_training_set.zip"
SELECTED = (
    "MVI_41063", "MVI_40752", "MVI_63521",
    "MVI_40243", "MVI_40181", "MVI_40981", "MVI_63525",
)


def extract_member(span, start, info, destination):
    offset = info.header_offset - start
    with span.open("rb") as source:
        source.seek(offset)
        header = source.read(30)
        signature, _, _, method, _, _, _, _, _, name_len, extra_len = struct.unpack("<IHHHHHIIIHH", header)
        if signature != 0x04034B50:
            raise ValueError(f"Invalid ZIP member header: {info.filename}")
        source.seek(name_len + extra_len, 1)
        compressed = source.read(info.compress_size)
    if method == 0:
        data = compressed
    elif method == 8:
        data = zlib.decompress(compressed, -15)
    else:
        raise ValueError(f"Unsupported compression method {method}: {info.filename}")
    if len(data) != info.file_size or (zlib.crc32(data) & 0xFFFFFFFF) != info.CRC:
        raise ValueError(f"CRC or size mismatch: {info.filename}")
    destination.write_bytes(data)


OUT.mkdir(parents=True, exist_ok=True)
with RemoteZip(URL) as archive:
    all_info = archive.infolist()
    for sequence in SELECTED:
        matching_indices = [i for i, info in enumerate(all_info) if f"_{sequence}/" in info.filename]
        if not matching_indices or matching_indices != list(range(matching_indices[0], matching_indices[-1] + 1)):
            raise ValueError(f"Sequence {sequence} is absent or not contiguous")
        sequence_info = all_info[matching_indices[0] : matching_indices[-1] + 1]
        first = sequence_info[0]
        last_index = matching_indices[-1]
        if last_index + 1 >= len(all_info):
            raise ValueError("Cannot determine end of sequence span")
        start = first.header_offset
        end = all_info[last_index + 1].header_offset - 1
        span_size = end - start + 1
        span = OUT / f"{sequence}.span"
        sequence_dir = OUT / sequence
        sequence_dir.mkdir(exist_ok=True)
        expected_images = sum(info.filename.endswith(".jpg") for info in sequence_info)
        if len(list(sequence_dir.glob("image*.jpg"))) == expected_images:
            print(f"{sequence}: {expected_images} images already present", flush=True)
            continue
        print(f"{sequence}: requesting {span_size / 1_000_000:.1f} MB", flush=True)
        if not span.exists() or span.stat().st_size != span_size:
            with requests.get(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}, stream=True, timeout=120) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(f"Range request was not honored: HTTP {response.status_code}")
                expected = f"bytes {start}-{end}/"
                if not response.headers.get("Content-Range", "").startswith(expected):
                    raise RuntimeError(f"Unexpected Content-Range: {response.headers.get('Content-Range')}")
                with span.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
            if span.stat().st_size != span_size:
                raise RuntimeError(f"Incomplete span for {sequence}")
        count = 0
        for info in sequence_info:
            if not info.filename.endswith(".jpg"):
                continue
            destination = sequence_dir / Path(info.filename).name
            if not destination.exists():
                extract_member(span, start, info, destination)
            count += 1
        span.unlink()
        print(f"{sequence}: verified {count} images", flush=True)
