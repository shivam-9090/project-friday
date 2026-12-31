"""Entry point: python run.py [path/to/config.yaml]"""
import sys

# windows consoles default to cp1252 and crash on the model's unicode (curly
# quotes etc). make stdout/stderr utf-8 and never crash on a stray glyph.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from friday.assistant import main
from friday.singleton import acquire

if __name__ == "__main__":
    if not acquire():
        print("[friday] another FRIDAY is already running — close that window and use "
              "just ONE (this is what was loading whisper twice and filling your VRAM).")
        sys.exit(1)
    main(sys.argv[1] if len(sys.argv) > 1 else None)
