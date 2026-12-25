import os, runpy
from pathlib import Path
os.environ["CASES"] = "output-plain output-encrypted"; runpy.run_path(str(Path(__file__).with_name("refuse.py")), run_name="__main__")
