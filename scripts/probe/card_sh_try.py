"""The second half of card_try.py alone: card.sh as root, with card.py as the user it makes."""
import os, pathlib; os.environ["SH_ONLY"] = "1"; f = pathlib.Path(__file__).with_name("card_try.py"); exec(compile(f.read_text(), str(f), "exec"))
