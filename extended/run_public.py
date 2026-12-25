"""Runs the pipeline without the stages that need the restricted manuscript file."""
import sys
import run as R
SKIP = {"check_zero", "tables", "validate"}
original = R.run
def run(script, *args, **kwargs):
    if script in SKIP:
        print("SKIP", script)
        return
    original(script, *args, **kwargs)
    print("OK", script)
R.run = run
sys.argv = ["run.py", "--prepared"]
try:
    R.main()
except FileNotFoundError as err:
    if "summary.json" not in str(err):
        raise
