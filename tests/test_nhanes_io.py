from pathlib import Path

import pandas as pd
import pytest

from physio_coupling.nhanes_io import (
    load_mortality_file,
    merge_by_seqn,
    parse_sas_input_columns,
    read_sas_fixed_width,
    standardize_column_names,
)


def test_standardize_column_names_lowercases_and_normalizes_whitespace():
    df = pd.DataFrame({" SEQN ": [1], "Body Mass Index": [25.0], "LBX-GLU": [90]})

    result = standardize_column_names(df)

    assert list(result.columns) == ["seqn", "body_mass_index", "lbx_glu"]


def test_merge_by_seqn_standardizes_seqn_and_outer_joins():
    demographics = pd.DataFrame({"SEQN": [1, 2], "age": [31, 72]})
    labs = pd.DataFrame({" seqn ": [2, 3], "glucose": [100, 110]})

    result = merge_by_seqn([demographics, labs]).sort_values("seqn").reset_index(drop=True)

    assert result["seqn"].tolist() == [1, 2, 3]
    assert result.loc[result["seqn"] == 2, "age"].item() == 72
    assert result.loc[result["seqn"] == 2, "glucose"].item() == 100


def test_merge_by_seqn_rejects_duplicate_non_key_columns():
    demographics = pd.DataFrame({"seqn": [1], "age": [31]})
    exam = pd.DataFrame({"seqn": [1], "age": [32]})

    with pytest.raises(ValueError, match="duplicate non-key columns"):
        merge_by_seqn([demographics, exam])


def test_merge_by_seqn_rejects_missing_seqn():
    with pytest.raises(ValueError, match="seqn"):
        merge_by_seqn([pd.DataFrame({"age": [31]})])


def test_load_mortality_file_reads_fixed_width_public_use_file(tmp_path: Path):
    mortality_path = tmp_path / "mortality.dat"
    mortality_path.write_text(
        "00001         2.   ..                     .  .\n"
        "00002         1100600                     177177\n",
        encoding="utf-8",
    )

    result = load_mortality_file(mortality_path)

    assert list(result.columns) == [
        "seqn",
        "eligstat",
        "mortstat",
        "ucod_leading",
        "diabetes",
        "hypertension",
        "permth_int",
        "permth_exm",
    ]
    assert result["seqn"].tolist() == [1, 2]
    assert pd.isna(result.loc[0, "mortstat"])
    assert result.loc[1, "mortstat"] == 1
    assert result.loc[1, "permth_exm"] == 177


def test_parse_sas_input_columns_reads_nhanes3_range_colspecs():
    sas_text = """
    LENGTH
      SEQN 7
      HSAGEIR 3
    ;
    INPUT
      SEQN     1-5
      HSAGEIR  18-19
      PHPSNTI  1649-1653
    ;
    """

    columns = parse_sas_input_columns(sas_text)

    assert columns[:3] == [
        ("seqn", 0, 5),
        ("hsageir", 17, 19),
        ("phpsnti", 1648, 1653),
    ]


def test_read_sas_fixed_width_uses_input_colspecs_and_standardized_names(tmp_path: Path):
    sas_path = tmp_path / "adult.sas"
    dat_path = tmp_path / "adult.dat"
    sas_path.write_text(
        """
        INPUT
          SEQN     1-5
          HSSEX    6
          HSAGEIR  7-8
        ;
        """,
        encoding="utf-8",
    )
    dat_path.write_text("00001142\n00002270\n", encoding="utf-8")

    result = read_sas_fixed_width(dat_path, sas_path)

    assert list(result.columns) == ["seqn", "hssex", "hsageir"]
    assert result.to_dict(orient="list") == {
        "seqn": [1, 2],
        "hssex": [1, 2],
        "hsageir": [42, 70],
    }


def test_read_sas_fixed_width_can_limit_to_selected_columns(tmp_path: Path):
    sas_path = tmp_path / "lab.sas"
    dat_path = tmp_path / "lab.dat"
    sas_path.write_text(
        """
        INPUT
          SEQN 1-5
          TCP  6-8
          TGP  9-11
        ;
        """,
        encoding="utf-8",
    )
    dat_path.write_text("00001180250\n", encoding="utf-8")

    result = read_sas_fixed_width(dat_path, sas_path, use_columns=["SEQN", "TGP"])

    assert list(result.columns) == ["seqn", "tgp"]
    assert result.to_dict(orient="records") == [{"seqn": 1, "tgp": 250}]
