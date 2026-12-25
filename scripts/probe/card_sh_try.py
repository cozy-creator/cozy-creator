"""The second half of card_try.py alone: card.sh as root, with card.py as the user it makes."""
import os, pathlib, sys
os.environ["SH_ONLY"] = "1"
os.execv(sys.executable, [sys.executable, str(pathlib.Path(__file__).with_name("card_try.py"))])
