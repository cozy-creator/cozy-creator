"""card.sh as root, with only the part of card.py that has two runs with large outputs."""
import os, pathlib, sys
os.environ["SH_ONLY"] = "1"; os.environ["CARD_ARGS"] = "--rounds rc,records --parts large"
os.execv(sys.executable, [sys.executable, str(pathlib.Path(__file__).with_name("card_try.py"))])
