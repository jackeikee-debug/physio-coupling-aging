"""Download configured NHANES source files."""

from pathlib import Path

from physio_coupling.download import download_file
from physio_coupling.utils import load_yaml


def main() -> None:
    manifest = load_yaml("config/download_manifest.yml")
    for dataset_name, dataset in manifest["datasets"].items():
        raw_dir = Path(dataset["raw_dir"])
        for file_config in dataset["files"]:
            output_path = raw_dir / file_config["path"]
            download_file(file_config["url"], output_path, overwrite=False)
            print(f"{dataset_name}: {file_config['name']} -> {output_path}")


if __name__ == "__main__":
    main()
