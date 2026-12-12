"""Launcher script to start the Sai Bot Streamlit web UI in your browser."""

from pathlib import Path
import shlex
import subprocess
import sys


PROJECT_DIR = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_DIR / ".venv" / "bin" / "python"
APP_SCRIPT = PROJECT_DIR / "app.py"


def get_python_executable() -> str:
    """Use the project virtual environment Python when available."""
    if VENV_PYTHON.exists():
        return str(VENV_PYTHON)
    return sys.executable


def launch_in_mac_terminal(python_exe: str) -> None:
    """Open macOS Terminal and start the Streamlit web UI."""
    shell_cmd = (
        f"cd {shlex.quote(str(PROJECT_DIR))} && "
        f"{shlex.quote(python_exe)} -m streamlit run {shlex.quote(str(APP_SCRIPT))}"
    )
    applescript = f'tell application "Terminal"\nactivate\ndo script {shlex.quote(shell_cmd)}\nend tell'
    subprocess.run(["osascript", "-e", applescript], check=True)


def main() -> None:
    python_exe = get_python_executable()
    if sys.stdin.isatty():
        subprocess.run(
            [python_exe, "-m", "streamlit", "run", str(APP_SCRIPT)],
            cwd=PROJECT_DIR,
            check=False,
        )
    elif sys.platform == "darwin":
        launch_in_mac_terminal(python_exe)
    else:
        subprocess.run(
            [python_exe, "-m", "streamlit", "run", str(APP_SCRIPT)],
            cwd=PROJECT_DIR,
            check=False,
        )


if __name__ == "__main__":
    main()
