from pathlib import Path
exec((Path(__file__).with_name("floor_both.py")).read_text().replace("link(150); ", ""))
