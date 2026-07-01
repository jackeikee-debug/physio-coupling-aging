import importlib.util
from pathlib import Path


def _load_survey_design_script():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "06_survey_design_feasibility.py"
    spec = importlib.util.spec_from_file_location("survey_design_feasibility_script", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_write_r_template_does_not_overwrite_existing_template(tmp_path: Path) -> None:
    module = _load_survey_design_script()
    template_path = tmp_path / "survey_cox_template.R"
    template_path.write_text("existing grid script", encoding="utf-8")

    module._write_r_template(template_path)

    assert template_path.read_text(encoding="utf-8") == "existing grid script"
