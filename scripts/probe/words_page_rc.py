import os, runpy
from pathlib import Path
os.environ.update(SIDE="rc"); runpy.run_path(str(Path(__file__).with_name("words_page.py")), run_name="__main__")
