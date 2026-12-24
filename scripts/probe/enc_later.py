import os, runpy, sys
from pathlib import Path
os.environ.update(KINDS="full cut", REPEATS="20", SIDES="rc", LATER="mine"); runpy.run_path(str(Path(__file__).with_name("enc_many.py")), run_name="__main__")
