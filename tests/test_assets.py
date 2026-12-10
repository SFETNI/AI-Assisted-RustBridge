import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_skill_copies():
    subprocess.run([sys.executable, str(ROOT / 'scripts/sync_skills.py'), '--check'], check=True)
    skills = sorted((ROOT / 'skills').glob('*/SKILL.md'))
    assert len(skills) == 10
    for p in skills:
        text = p.read_text()
        assert text.startswith(f'---\nname: {p.parent.name}\ndescription: ')


def test_rule_registry():
    rules = json.loads((ROOT / 'rules/registry.json').read_text())['rules']
    assert len({r['id'] for r in rules}) == len(rules) == 14


def test_json_assets_parse():
    for folder in ('schemas', 'mappings', 'rules', 'benchmarks'):
        for path in (ROOT / folder).glob('*.json'):
            assert json.loads(path.read_text())
