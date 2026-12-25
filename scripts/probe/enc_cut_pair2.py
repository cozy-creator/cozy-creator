import os, runpy, sys
from pathlib import Path
os.environ.update(KINDS="cut", REPEATS="45", SIDES="rc mine", SEED="2"); runpy.run_path(str(Path(__file__).with_name("enc_many.py")), run_name="__main__")
