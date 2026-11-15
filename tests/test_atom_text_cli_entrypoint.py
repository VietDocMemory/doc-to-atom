from pathlib import Path
import subprocess

from scripts.run_atom_text_evaluation import evaluation_command


def test_atom_text_evaluation_command_uses_console_entrypoint():
    command = evaluation_command(Path("/repo"), Path("/result"), python="project-python")
    assert command[:2] == ["project-python", "-c"]
    assert "main()" in command[2]
    assert command[command.index("--reader-mode")+1] == "atom_text"
    assert command[command.index("--wandb-mode")+1] == "disabled"


def test_atom_text_entrypoint_really_runs_argument_parser():
    command = evaluation_command(Path("."), Path("unused"))
    result = subprocess.run(command[:3]+["--help"], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0
    assert "--reader-mode" in result.stdout
    assert "atom_text" in result.stdout
