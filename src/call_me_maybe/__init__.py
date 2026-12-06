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
            "🛑 Interruption demandée par l’utilisateur.\n"
            "👋 Arrêt du programme..."
            "\033[0m",
            file=sys.stderr,
        )
        raise SystemExit(130) from None


__all__ = ["main"]
