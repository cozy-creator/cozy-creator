"""cl-1799 with a prompt that's rewritten first: the rewrite goes to the new rental, which never comes."""
import os
from pathlib import Path
os.environ["REWRITER"] = "qwen4"
at = Path(__file__).resolve().parent / "never_came.py"
exec(compile(at.read_text(), str(at), "exec"))
