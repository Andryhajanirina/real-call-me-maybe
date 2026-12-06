"""Public package interface for Call Me Maybe."""

from __future__ import annotations

import sys


def main() -> None:
    """Run the command-line application and handle user interruption."""
    try:
        from .main import main as run

        run()
    except KeyboardInterrupt:
        print(
            "\n\033[33m"
            "🛑 Interruption requested by the user.\n"
            "👋 Stopping the program..."
            "\033[0m",
            file=sys.stderr,
        )
        raise SystemExit(130) from None


__all__ = ["main"]
