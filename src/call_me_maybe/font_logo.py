"""Optional terminal logo rendering utilities."""

from __future__ import annotations

from typing import cast
import shutil

import pyfiglet


class LogoGenerator:
    """Render centered ASCII-art text with ANSI terminal colors."""

    COLORS = {
        "red": "\033[31m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "blue": "\033[34m",
        "magenta": "\033[35m",
        "cyan": "\033[36m",
        "white": "\033[37m",
        "default": "\033[0m",
    }

    @classmethod
    def print_logo(
        cls,
        text: str,
        color: str = "cyan",
        font: str = "standard",
    ) -> None:
        """Print one colored ASCII-art logo."""
        try:
            art = pyfiglet.figlet_format(
                text,
                font=font,
                width=100,
                justify="center",
            )
        except Exception:
            art = pyfiglet.figlet_format(
                text,
                font="standard",
                width=100,
                justify="center",
            )

        color_code = cls.COLORS.get(color.lower(), cls.COLORS["white"])
        print(f"{color_code}{art}{cls.COLORS['default']}")

    @classmethod
    def _get_cleaned_lines(cls, text: str, font: str) -> list[str]:
        """Render text and remove empty lines around the ASCII art."""
        try:
            art = pyfiglet.figlet_format(text, font=font)
        except Exception:
            art = pyfiglet.figlet_format(text, font="standard")

        lines = art.splitlines()
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        return cast(list[str], lines)

    @classmethod
    def print_two_tone_logo(
        cls,
        first_text: str,
        first_color: str,
        second_text: str,
        second_color: str,
        font: str = "standard",
        margin_top: int = 0,
        width: int | None = None,
    ) -> None:
        """Print two adjacent text segments using separate colors."""
        terminal_width = width or shutil.get_terminal_size(
            (80, 24)
        ).columns
        selected_font = font
        first_lines = cls._get_cleaned_lines(first_text, selected_font)
        second_lines = cls._get_cleaned_lines(second_text, selected_font)

        first_width = max((len(line) for line in first_lines), default=0)
        second_width = max((len(line) for line in second_lines), default=0)
        if first_width + second_width > terminal_width:
            selected_font = "small"
            first_lines = cls._get_cleaned_lines(first_text, selected_font)
            second_lines = cls._get_cleaned_lines(second_text, selected_font)
            first_width = max(
                (len(line) for line in first_lines),
                default=0,
            )
            second_width = max(
                (len(line) for line in second_lines),
                default=0,
            )
        if first_width + second_width > terminal_width:
            selected_font = "mini"
            first_lines = cls._get_cleaned_lines(first_text, selected_font)
            second_lines = cls._get_cleaned_lines(second_text, selected_font)
            first_width = max(
                (len(line) for line in first_lines),
                default=0,
            )
            second_width = max(
                (len(line) for line in second_lines),
                default=0,
            )

        height = max(len(first_lines), len(second_lines))

        first_lines.extend(
            [" " * first_width] * (height - len(first_lines))
        )
        second_lines.extend(
            [" " * second_width] * (height - len(second_lines))
        )

        color_a = cls.COLORS.get(
            first_color.lower(),
            cls.COLORS["white"],
        )
        color_b = cls.COLORS.get(
            second_color.lower(),
            cls.COLORS["cyan"],
        )
        reset = cls.COLORS["default"]
        left_padding = " " * max(
            0,
            (terminal_width - first_width - second_width) // 2,
        )

        output = [
            f"{left_padding}{color_a}{left.ljust(first_width)}"
            f"{color_b}{right}{reset}"
            for left, right in zip(first_lines, second_lines)
        ]
        print("\n" * max(0, margin_top) + "\n".join(output))
