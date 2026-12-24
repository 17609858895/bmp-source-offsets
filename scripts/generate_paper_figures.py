"""Regenerate the main figures (Fig. 1-7) and the supplementary figures (Fig. S1-S10).

Each figure is written as PNG and PDF together with independently rendered panels in subfigures/.

    python scripts/generate_paper_figures.py            # all figures
    python scripts/generate_paper_figures.py 3 5 S1     # selected figures
Set FIG_DPI=110 for a quick preview without subfigures.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(selected):
    for n in selected or [str(i) for i in range(1, 8)] + [f"S{i}" for i in range(1, 11)]:
        cmd = ["make_figSI.py", n] if n.startswith("S") else [f"make_fig{n}.py"]
        subprocess.run([sys.executable, *cmd], cwd=HERE, check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
