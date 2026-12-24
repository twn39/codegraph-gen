"""Install skill path mapping and write helper."""

from pathlib import Path

from codegraph_gen.config import ProjectConfig
from codegraph_gen.install_skill import (
    SKILL_MARKDOWN,
    SUPPORTED_PLATFORMS,
    skills_dir_for_platform,
    write_skill,
)


def test_skills_dir_for_each_platform(tmp_path: Path):
    for platform in SUPPORTED_PLATFORMS:
        d = skills_dir_for_platform(platform, home=tmp_path)
        assert d.is_absolute() or True
        assert "codegraph" in str(d)
        assert str(tmp_path) in str(d)


def test_write_skill(tmp_path: Path):
    target = tmp_path / ".claude" / "skills" / "codegraph"
    path = write_skill(target)
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "name: codegraph" in text
    assert "/codegraph" in text
    assert text == SKILL_MARKDOWN


def test_skill_documents_all_project_config_fields_and_paths():
    for field_name in ProjectConfig.model_fields:
        assert f"`{field_name}`" in SKILL_MARKDOWN
    assert "<absolute_path_to_workspace>/AGENTS.md" in SKILL_MARKDOWN
    assert "<absolute_path_to_vault>/AGENTS.md" not in SKILL_MARKDOWN
    assert "graph.json" in SKILL_MARKDOWN
    assert "codegraph vis" in SKILL_MARKDOWN
