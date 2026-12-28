import os
os.environ["COZY_MINE"] = os.environ["COZY_RC"]
from ahead_page import go
go("rc", True)
