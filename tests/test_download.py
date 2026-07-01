from pathlib import Path

from physio_coupling.download import download_file


def test_download_file_supports_file_url_and_creates_parent_directory(tmp_path: Path):
    source = tmp_path / "source.txt"
    source.write_text("nhanes payload", encoding="utf-8")
    destination = tmp_path / "nested" / "downloaded.txt"

    result = download_file(source.as_uri(), destination)

    assert result == destination
    assert destination.read_text(encoding="utf-8") == "nhanes payload"


def test_download_file_skips_existing_file_when_not_overwriting(tmp_path: Path):
    source = tmp_path / "source.txt"
    source.write_text("new payload", encoding="utf-8")
    destination = tmp_path / "downloaded.txt"
    destination.write_text("existing payload", encoding="utf-8")

    result = download_file(source.as_uri(), destination, overwrite=False)

    assert result == destination
    assert destination.read_text(encoding="utf-8") == "existing payload"
