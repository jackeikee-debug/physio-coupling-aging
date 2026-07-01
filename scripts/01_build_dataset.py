"""Build first-pass data inventory tables."""

from pathlib import Path

import pandas as pd

from physio_coupling.biomarkers import load_system_mapping
from physio_coupling.datasets import build_continuous_starter_dataset, build_nhanes3_starter_dataset
from physio_coupling.inventory import (
    biomarker_systems_from_mapping,
    build_biomarker_missingness,
    build_cohort_inventory,
    build_data_availability,
    discover_data_files,
    read_tabular_data,
)
from physio_coupling.utils import load_yaml


def main() -> None:
    interim_dir = Path("data/interim")
    manifest = load_yaml("config/download_manifest.yml")
    for dataset_name, dataset in manifest["datasets"].items():
        raw_dir = Path(dataset["raw_dir"])
        if dataset_name == "nhanes3" and raw_dir.exists():
            required_paths = [raw_dir / item["path"] for item in dataset["files"]]
            if not all(path.exists() for path in required_paths):
                continue
            starter = build_nhanes3_starter_dataset(raw_dir)
            interim_dir.mkdir(parents=True, exist_ok=True)
            starter.to_csv(interim_dir / f"{dataset_name}.csv", index=False)
            continue

        xpt_files = [item["path"] for item in dataset["files"] if item["type"] == "xpt"]
        mortality_files = [item["path"] for item in dataset["files"] if item["type"] == "mortality_dat"]
        if raw_dir.exists() and xpt_files and mortality_files:
            starter = build_continuous_starter_dataset(raw_dir, xpt_files, mortality_files[0])
            interim_dir.mkdir(parents=True, exist_ok=True)
            starter.to_csv(interim_dir / f"{dataset_name}.csv", index=False)

    search_dirs = [Path("data/processed"), Path("data/interim"), Path("data/raw")]
    output_dir = Path("results/tables")
    output_dir.mkdir(parents=True, exist_ok=True)

    data_files = discover_data_files(search_dirs)
    availability = build_data_availability(data_files, search_dirs)
    availability.to_csv(output_dir / "data_availability.csv", index=False)

    if not data_files:
        print("No supported local data files found. Wrote results/tables/data_availability.csv")
        return

    mapping = load_system_mapping()
    biomarker_systems = biomarker_systems_from_mapping(mapping)
    inventories = []
    adult_inventories = []
    missingness_tables = []
    adult_missingness_tables = []

    for data_file in data_files:
        dataframe = read_tabular_data(data_file)
        cohort_name = data_file.stem
        inventories.append(build_cohort_inventory(dataframe, cohort_name=cohort_name))
        missingness = build_biomarker_missingness(dataframe, biomarker_systems)
        missingness.insert(0, "cohort", cohort_name)
        missingness_tables.append(missingness)

        if "age" in dataframe.columns:
            adults = dataframe.loc[dataframe["age"] >= 20].copy()
            adult_inventories.append(
                build_cohort_inventory(adults, cohort_name=f"{cohort_name}_adults_20plus")
            )
            adult_missingness = build_biomarker_missingness(adults, biomarker_systems)
            adult_missingness.insert(0, "cohort", f"{cohort_name}_adults_20plus")
            adult_missingness_tables.append(adult_missingness)

    pd.concat(inventories, ignore_index=True).to_csv(output_dir / "cohort_inventory.csv", index=False)
    pd.concat(missingness_tables, ignore_index=True).to_csv(
        output_dir / "biomarker_missingness.csv", index=False
    )
    if adult_inventories:
        pd.concat(adult_inventories, ignore_index=True).to_csv(
            output_dir / "cohort_inventory_adults_20plus.csv", index=False
        )
    if adult_missingness_tables:
        pd.concat(adult_missingness_tables, ignore_index=True).to_csv(
            output_dir / "biomarker_missingness_adults_20plus.csv", index=False
        )
    print("Wrote inventory tables to results/tables")


if __name__ == "__main__":
    main()
