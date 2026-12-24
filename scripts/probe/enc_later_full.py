import os, runpy, sys
from pathlib import Path
os.environ.update(KINDS="full", REPEATS="12", SIDES="rc", LATER="mine", CHANGE="1"); runpy.run_path(str(Path(__file__).with_name("enc_many.py")), run_name="__main__")
