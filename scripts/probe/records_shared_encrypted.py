import os, runpy
from pathlib import Path
os.environ.update(KIND="encrypted"); runpy.run_path(str(Path(__file__).with_name("records_shared.py")), run_name="__main__")
