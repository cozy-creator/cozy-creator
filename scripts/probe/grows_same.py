"""grows_turns with the RC as both builds: what differs here is noise."""
import os, runpy
from pathlib import Path
os.environ["COZY_MINE"] = os.environ["COZY_RC"]
runpy.run_path(str(Path(__file__).with_name("grows_turns.py")), run_name="__main__")
