"""Run the core latent-genre pipeline end to end (steps 1-6).

Usage: python run_all.py
Extras (compare_leiden.py, interactive_map.py, community_view.py) are optional and run
separately -- see README.md.

Progress: a live status line is written to ../data/_run_status.txt before and after every
step (with wall-clock time + elapsed seconds), so you can `cat` that file at any moment to see
which step is running and how long it has been going -- even while stdout is buffered.
"""

import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATUS = HERE.parent / "data" / "_run_status.txt"
STEPS = ["build_graph.py", "project_films.py", "communities.py",
         "resolution_tuning.py", "name_communities.py", "embedding_node2vec.py"]


def status(line):
    """Append one timestamped line to the status file AND stdout (both flushed)."""
    stamp = f"[{datetime.now():%H:%M:%S}] {line}"
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(stamp + "\n")
    print(stamp, flush=True)


STATUS.write_text("")                                   # fresh status file each run
t0 = time.time()
status(f"PIPELINE START  ({len(STEPS)} steps)")

for i, step in enumerate(STEPS, 1):
    print(f"\n{'=' * 64}\n  RUN  {step}\n{'=' * 64}", flush=True)
    status(f"--> step {i}/{len(STEPS)}  START  {step}")
    t = time.time()
    if subprocess.run([sys.executable, "-u", str(HERE / step)]).returncode != 0:
        status(f"FAILED at {step}")
        sys.exit(f"\nFAILED at {step}")
    status(f"    step {i}/{len(STEPS)}  DONE   {step}  ({time.time() - t:.0f}s)")

status(f"PIPELINE COMPLETE  (total {time.time() - t0:.0f}s)")
print("\nOptional extras: compare_leiden.py, interactive_map.py, community_view.py")
