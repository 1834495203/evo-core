"""Allow `python -m evo_core ...`."""

from .interfaces.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
