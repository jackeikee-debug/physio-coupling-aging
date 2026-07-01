from pathlib import Path

import yaml


def test_system_mapping_contains_required_systems():
    mapping_path = Path("config/system_mapping.yml")
    mapping = yaml.safe_load(mapping_path.read_text())

    assert set(mapping["systems"]) == {
        "metabolic",
        "liver",
        "kidney",
        "immune",
        "hematological",
        "cardiovascular",
    }


def test_each_system_has_biomarkers_with_aliases():
    mapping = yaml.safe_load(Path("config/system_mapping.yml").read_text())

    for system in mapping["systems"].values():
        assert system["biomarkers"]
        for biomarker in system["biomarkers"].values():
            assert "nhanes_aliases" in biomarker
            assert "nhanes3" in biomarker["nhanes_aliases"]
            assert "continuous" in biomarker["nhanes_aliases"]
