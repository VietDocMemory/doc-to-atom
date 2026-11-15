from pathlib import Path

import pytest

from scripts.run_atom_text_evaluation import evaluation_command


def test_compiled_regression_exercises_cli_default_by_omitting_reader_flag():
    command = evaluation_command(Path("/repo"),Path("/result"),reader_mode="compiled")
    assert "--reader-mode" not in command
    assert "--checkpoint" in command


def test_reader_harness_rejects_unknown_reader_mode():
    with pytest.raises(ValueError):
        evaluation_command(Path("/repo"),Path("/result"),reader_mode="typo")
