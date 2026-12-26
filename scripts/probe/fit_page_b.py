"""fit_page once more, on a runner of its own."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name("fit_page.py")), run_name="__main__")
