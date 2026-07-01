"""Download helpers for public NHANES assets."""

from pathlib import Path
from urllib.request import urlretrieve


def download_file(url: str, output_path: str | Path, overwrite: bool = True) -> Path:
    """Download a file from a URL to a local path."""
    destination = Path(output_path)
    if destination.exists() and not overwrite:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, destination)
    return destination
