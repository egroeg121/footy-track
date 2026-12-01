"""Submit a ``player_label`` job for frames that still need player boxes (see ``labeller/player_label_select.py``).

python -m footy_track.scripts.player_label_job --dataset nottinghamforest --limit 60 --key my-branch/pl-1
"""

from __future__ import annotations

from footy_track.labeller.player_label_select import main

if __name__ == "__main__":
    raise SystemExit(main())
