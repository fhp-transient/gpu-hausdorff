"""Download one Thingi10K source mesh and its model-specific metadata."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import Request, urlopen


API_BASE = "https://ten-thousand-models.appspot.com/api/v2/model"
USER_AGENT = "gpu-hausdorff-data-preparation/1.0"


def fetch_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request) as response:  # nosec B310: URL is fixed to the public API above.
        return json.load(response)


def download(url: str, destination: Path) -> None:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    temporary = destination.with_name(destination.name + ".part")
    try:
        with urlopen(request) as response, temporary.open("wb") as output:  # nosec B310: URL is supplied by official metadata.
            shutil.copyfileobj(response, output)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file_id", type=int, help="Thingi10K model file ID")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the raw mesh and metadata")
    parser.add_argument("--force", action="store_true", help="Allow replacing files already in the output directory")
    args = parser.parse_args()

    metadata = fetch_json(f"{API_BASE}/{args.file_id}")
    download_url = metadata.get("link")
    if not download_url:
        raise RuntimeError(f"Thingi10K metadata for {args.file_id} did not contain a source-mesh link.")

    parsed_path = unquote(urlparse(download_url).path)
    file_name = Path(parsed_path).name or f"{args.file_id}.mesh"
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = output_dir / file_name
    metadata_path = output_dir / f"{args.file_id}.metadata.json"

    existing = [path for path in (mesh_path, metadata_path) if path.exists()]
    if existing and not args.force:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing file(s): {names}. Re-run with --force to replace them.")

    download(download_url, mesh_path)
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Downloaded {mesh_path}")
    print(f"Wrote {metadata_path}")


if __name__ == "__main__":
    main()
