from pathlib import Path
import shutil
import time
import zipfile

import requests


record_id = 15318946
out_dir = Path("zenodo_data")
out_dir.mkdir(exist_ok=True)

api = f"https://zenodo.org/api/records/{record_id}"
headers = {"User-Agent": "Python dataset downloader"}

response = requests.get(api, headers=headers, timeout=30)
response.raise_for_status()
files = response.json()["files"]

for index, file in enumerate(files, start=1):
    name = file["key"]
    links = file["links"]
    url = links.get("content") or links.get("download") or links.get("self")
    if not url:
        raise ValueError(f"No download URL for {name}: {links}")

    size = file.get("size", 0)
    target = out_dir / Path(name).name
    partial = target.with_name(target.name + ".part")
    print(f"[{index}/{len(files)}] {name} ({size / 1e6:.1f} MB)")

    if size and target.exists() and target.stat().st_size == size:
        print("  Already downloaded")
        continue
    if size and target.exists() and not partial.exists() and target.stat().st_size < size:
        target.replace(partial)

    for attempt in range(1, 6):
        offset = partial.stat().st_size if partial.exists() else 0
        if size and offset == size:
            partial.replace(target)
            print("  Done")
            break

        request_headers = headers.copy()
        if offset:
            request_headers["Range"] = f"bytes={offset}-"

        try:
            with requests.get(url, headers=request_headers, stream=True, timeout=(15, 60)) as r:
                r.raise_for_status()
                if offset and r.status_code == 206:
                    content_range = r.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError(f"Unexpected Content-Range: {content_range}")
                    mode = "ab"
                    print(f"  Resuming from {offset / 1e6:.1f} MB")
                else:
                    # If Zenodo ignores Range, restart this file to avoid corrupting it.
                    offset = 0
                    mode = "wb"

                downloaded = offset
                started = time.monotonic()
                with partial.open(mode) as output:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        output.write(chunk)
                        downloaded += len(chunk)
                        elapsed = max(time.monotonic() - started, 0.001)
                        progress = f"{downloaded / 1e6:.1f}/{size / 1e6:.1f} MB"
                        if size:
                            progress += f" ({downloaded / size:.1%})"
                        speed = (downloaded - offset) / elapsed / 1e6
                        print(f"\r  {progress} | {speed:.2f} MB/s", end="", flush=True)

            print()
            if size and downloaded != size:
                raise IOError(f"Incomplete download: {downloaded} of {size} bytes")
            partial.replace(target)
            print("  Done")
            break
        except (requests.RequestException, OSError) as exc:
            print(f"\n  Attempt {attempt}/5 failed: {exc}")
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 15))


def extract(archive: Path) -> Path:
    """Unzip archive into out_dir/<archive stem>/, skipping if already done."""
    target = archive.parent / archive.stem
    marker = target / ".extracted"
    if marker.exists():
        print(f"  Already extracted: {target}")
        return target

    tmp = archive.parent / (archive.stem + ".extracting")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"  Extracting to {target} ...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(tmp)

    # Most archives wrap everything in one top folder; unwrap it.
    entries = list(tmp.iterdir())
    source = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp

    shutil.rmtree(target, ignore_errors=True)  # leftover from an interrupted run
    source.replace(target)
    shutil.rmtree(tmp, ignore_errors=True)
    marker.touch()
    print("  Done")
    return target


for file in files:
    archive = out_dir / Path(file["key"]).name
    if archive.suffix.lower() == ".zip":
        extract(archive)
