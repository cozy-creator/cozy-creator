import os, runpy, sys
from pathlib import Path
os.environ.update(KINDS="full", REPEATS="14", SIDES="mine", OUTSIDE="1"); runpy.run_path(str(Path(__file__).with_name("enc_many.py")), run_name="__main__")
