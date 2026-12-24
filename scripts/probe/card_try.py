"""card.py without a card, to try it: the package that only says words stands for the model. `damaged_runs` may name a run with #5660's build."""
import os; os.environ["ONLY"] = "chat"
from lib import *
exec((HERE / "words_chat.py").read_text().split("from playwright.sync_api")[0].split("from lib import *")[1].split("class Reader")[0])
exec("from playwright.sync_api import sync_playwright\n" + "def installed" + (HERE / "records_shared.py").read_text().split("def installed")[1].split("def most")[0])
installed(h, Project(h, "first", True)); h.kill(signal.SIGTERM)
bins = T / "bins"; bins.mkdir(); top = Path(os.environ["RUNNER_TEMP"]) / "bin"
for name, f in {"rc": top / "cozy-rc/cozy", "words": top / "cozy-mine/cozy", **{"records": f for f in top.glob("more-*/cozy-mine/cozy")}}.items(): shutil.copy(f, bins / name); (bins / name).chmod(0o755)
p = subprocess.run([sys.executable, str(HERE / "card.py"), str(bins), str(T / "damaged"), "--stand-in", "--tool", TOOL], env=h.env()); say("card.py's exit", p.returncode)
for f in (T / "damaged").glob("cozy*"): f.unlink()
check("card.py ran to its end", (T / "damaged/card.md").exists()); finish()
