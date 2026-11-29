"""Public package interface for Call Me Maybe."""

from __future__ import annotations


def main() -> None:
    """Run the command-line application."""
    from .main import main as run

    run()


__all__ = ["main"]
