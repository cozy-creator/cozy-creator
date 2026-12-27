from pathlib import Path
exec((Path(__file__).with_name("floor_ahead.py")).read_text().replace("link(70); ", "").replace("time.sleep(90)", "time.sleep(20)"))
