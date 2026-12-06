#!/usr/bin/env python3
"""Constrained function selection and argument generation."""
import copy
import json
import logging
import re
import sys
import time
import unicodedata
import regex as regex_engine
from pathlib import Path
from typing import Any

from llm_sdk import Small_LLM_Model
from pydantic import ValidationError

from .font_logo import LogoGenerator
from .function_schema import FunctionSchema
from .json_state import JSONState
from .models import FunctionCallResult, TestInput, ParameterType
from .parsing import load_json_file, parse_args
from .token_constraints import TokenConstraints


LOGGER = logging.getLogger(__name__)

TERMINAL_COLORS = {
    "reset": "\033[0m",
    "yellow": "\033[33m",
    "cyan": "\033[36m",
    "green": "\033[32m",
    "magenta": "\033[35m",
    "red": "\033[31m",
    "white": "\033[37m",
}


def colorize_json(response: str) -> str:
    """Add terminal colors to JSON keys, values, and punctuation."""
    token_pattern = re.compile(
        r'"(?:\\.|[^"\\])*"|'
        r'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|'
        r'true|false|null|[{}\[\],:]'
    )
    parts: list[str] = []
    position = 0

    for match in token_pattern.finditer(response):
        parts.append(response[position:match.start()])
        token = match.group(0)

        if token.startswith('"'):
            is_key = response[match.end():].lstrip().startswith(":")
            color = "cyan" if is_key else "green"
        elif token in ("true", "false", "null"):
            color = "magenta"
        elif token[0] in "-0123456789":
            color = "yellow"
        else:
            color = "white"

        parts.append(
            f"{TERMINAL_COLORS[color]}{token}{TERMINAL_COLORS['reset']}"
        )
        position = match.end()

    parts.append(response[position:])
    return "".join(parts)


NUMBER_PATTERN = re.compile(
    r"(?<![\w.])[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?(?![\w.])"
)

NUMBER_WORD_VALUES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
NUMBER_SCALE_VALUES = {
    "hundred": 100, "thousand": 1_000, "million": 1_000_000,
}
NUMBER_WORD_PATTERN = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
    r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million|and|minus|negative|"
    r"plus|positive)\b",
    re.IGNORECASE,
)


def load_prompts(path: str) -> list[TestInput]:
    """Load and validate prompts from a JSON file."""
    data = load_json_file(path, "Function calling input file")

    if not isinstance(data, list):
        raise ValueError(
            f"Function calling input file must contain a JSON list: {path}"
        )

    try:
        return [TestInput.model_validate(item) for item in data]
    except ValidationError as error:
        raise ValueError(
            f"Invalid prompt data in function calling input file: "
            f"{path}: {error}"
        ) from error


def _get_tokens_by_text(
    constraints: TokenConstraints,
    target_text: str,
    strip: bool = False,
) -> set[int]:
    """Return all token IDs whose text matches exactly."""
    return constraints.get_tokens_by_text(
        target_text,
        strip=strip,
    )


def identify_function(
    model: Small_LLM_Model,
    prompt: str,
    constraints: TokenConstraints,
    functions_description: str,
    max_new_tokens: int | None = None,
) -> str:
    """Identify a function using constrained token generation."""

    encoded_names = constraints.encoded_function_names

    if not encoded_names:
        raise ValueError("No function is available.")

    # Derive the generation limit from the longest available function name.
    # This keeps the limit valid when the function definitions change.
    if max_new_tokens is None:
        max_new_tokens = max(
            len(token_ids) for token_ids in encoded_names.values()
        )

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be greater than zero.")

    # Reject ambiguous function names where one is a prefix of another.
    for name, token_ids in encoded_names.items():
        for other_name, other_ids in encoded_names.items():
            if (
                name != other_name
                and len(other_ids) > len(token_ids)
                and other_ids[:len(token_ids)] == token_ids
            ):
                raise ValueError(
                    f"Ambiguous function names: {name} and {other_name}"
                )

    instruction = (
        "Select the function matching the request.\n"
        "Return only its exact name.\n\n"
        f"Functions:\n{functions_description}\n\n"
        f"Request: {prompt}\n"
        "Function:"
    )

    input_ids = constraints.tokenizer.encode(instruction)
    generated_tokens: list[int] = []

    # Performance measurements.
    model_time = 0.0
    constraints_time = 0.0
    tokens_generated = 0

    for _ in range(max_new_tokens):

        # Measure model inference time.
        start = time.perf_counter()
        logits = model.get_logits_from_input_ids(input_ids)
        inference_time = time.perf_counter() - start
        model_time += inference_time
        LOGGER.debug(
            "Function selection token %d: inference=%.4fs input_tokens=%d",
            len(generated_tokens) + 1,
            inference_time,
            len(input_ids),
        )

        # Measure token-constraint processing time.
        start = time.perf_counter()

        if not generated_tokens:
            allowed = constraints.get_allowed_first_function_tokens()
        else:
            allowed = constraints.get_allowed_next_tokens(
                generated_tokens
            )

        allowed = {
            token_id
            for token_id in allowed
            if 0 <= token_id < len(logits)
        }

        constraints_time += time.perf_counter() - start

        if not allowed:
            raise ValueError(
                "No valid token available for function identification."
            )

        next_id = max(
            allowed,
            key=lambda token_id: logits[token_id],
        )

        generated_tokens.append(next_id)
        input_ids.append(next_id)
        tokens_generated += 1

        if constraints.is_complete_function_name(generated_tokens):
            function_name = constraints.get_function_name_from_tokens(
                generated_tokens
            )

            if function_name is None:
                raise ValueError("Unable to retrieve the function name.")

            LOGGER.debug(
                "Selected %s after %d tokens (model=%.4fs constraints=%.4fs)",
                function_name,
                tokens_generated,
                model_time,
                constraints_time,
            )

            return function_name

    raise ValueError(
        "Function identification incomplete: "
        f"{len(generated_tokens)}/{max_new_tokens} tokens generated."
    )


def identify_function_and_parameters(
    model: Small_LLM_Model,
    prompt: str,
    constraints: TokenConstraints,
    functions_description: str,
    schema: FunctionSchema,
) -> tuple[str, list[tuple[str, ParameterType]]]:
    """Identify the function and retrieve its parameters."""

    function_name = identify_function(
        model,
        prompt,
        constraints,
        functions_description,
    )

    parameters = schema.get_function_parameters(function_name)

    return function_name, parameters


def extract_numeric_values(prompt: str) -> list[str]:
    """Extract explicit numeric expressions in their original order.

    Values are used as constrained candidates only when their count matches
    the number of numeric parameters in the selected function.
    """
    values: list[str] = []
    for match in NUMBER_PATTERN.finditer(prompt):
        value = match.group(0)
        if value.startswith("+"):
            value = value[1:]
        if value.startswith("."):
            value = f"0{value}"
        if value.endswith("."):
            value = f"{value}0"
        values.append(value)
    return values


def parse_number_word_group(words: list[str]) -> int | None:
    """Convert one English cardinal-number phrase to an integer."""
    total = 0
    current = 0
    for word in words:
        if word == "and":
            continue
        if word in NUMBER_WORD_VALUES:
            current += NUMBER_WORD_VALUES[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word in ("thousand", "million"):
            total += max(current, 1) * NUMBER_SCALE_VALUES[word]
            current = 0
        else:
            return None
    return total + current


def extract_numeric_arguments(prompt: str) -> list[str]:
    """Extract digit-based and English number-word arguments in text order."""
    matches: list[tuple[int, int, str]] = []
    for match in NUMBER_PATTERN.finditer(prompt):
        value = match.group(0)
        if value.startswith("+"):
            value = value[1:]
        if value.startswith("."):
            value = f"0{value}"
        if value.endswith("."):
            value = f"{value}0"
        matches.append((match.start(), match.end(), value))
    word_matches = list(NUMBER_WORD_PATTERN.finditer(prompt))
    index = 0

    while index < len(word_matches):
        first = word_matches[index]
        first_word = first.group(0).lower()
        if first_word in ("and", "hundred", "thousand", "million"):
            index += 1
            continue

        sign = 1
        start = first.start()
        if first_word in ("minus", "negative", "plus", "positive"):
            sign = -1 if first_word in ("minus", "negative") else 1
            index += 1
            if index >= len(word_matches):
                break
            first = word_matches[index]
            first_word = first.group(0).lower()
        words = [first_word]
        end = first.end()
        previous_word = first_word
        index += 1

        while index < len(word_matches):
            candidate = word_matches[index]
            candidate_word = candidate.group(0).lower()
            if candidate.start() > end + 2:
                break
            if candidate_word == "and":
                if previous_word not in NUMBER_SCALE_VALUES:
                    break
            elif (
                candidate_word not in NUMBER_WORD_VALUES
                and candidate_word not in NUMBER_SCALE_VALUES
            ):
                break
            words.append(candidate_word)
            previous_word = candidate_word
            end = candidate.end()
            index += 1

        parsed = parse_number_word_group(words)
        if parsed is not None:
            matches.append((start, end, str(sign * parsed)))

    matches.sort(key=lambda item: item[0])
    return [value for _, _, value in matches]


def prepare_parameter_context(
    constraints: TokenConstraints,
    function_name: str,
    parameter_name: str,
) -> None:
    """Prepare the JSON decoder for generating one parameter value."""

    constraints.reset()

    prefix = f'{{"parameters":{{"{parameter_name}":'

    prefix_tokens = constraints.tokenizer.encode(prefix)
    generated_tokens: list[int] = []

    for token_id in prefix_tokens:
        generated_tokens.append(token_id)
        constraints.process_token(token_id, generated_tokens)

    constraints.current_function = function_name

    if constraints.current_parameter != parameter_name:
        raise ValueError(
            f"Unable to prepare parameter: {parameter_name}"
        )

    if constraints.decoder.state != JSONState.EXPECT_VALUE_START:
        raise ValueError(
            "Unexpected decoder state: "
            f"{constraints.decoder.state}"
        )


def extract_explicit_replacement(prompt: str) -> str | None:
    """Extract an explicitly specified literal replacement value."""

    marker = re.search(r"\b(?:with|by)\s+", prompt, re.IGNORECASE)

    if marker is None:
        return None

    remaining = prompt[marker.end():].strip()

    quoted_value = re.match(
        r"""(["'])(.*?)\1""",
        remaining,
        re.DOTALL,
    )

    if quoted_value is not None:
        return quoted_value.group(2)

    literal_value = re.match(
        r"\b([A-Z][A-Z0-9_-]*)\b",
        remaining,
    )

    if literal_value is not None:
        return literal_value.group(1)

    symbol_name = re.split(
        r"\b(?:in|for|on)\b",
        remaining.rstrip(".!?"),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip()
    if symbol_name:
        candidates = [symbol_name.upper()]
        words = symbol_name.upper().split()
        if words and words[-1].endswith("S"):
            words[-1] = words[-1][:-1]
            candidates.append(" ".join(words))

        for candidate in candidates:
            try:
                symbol = unicodedata.lookup(candidate)
            except KeyError:
                continue
            if len(symbol) == 1:
                return symbol

    return None


def extract_quoted_texts(prompt: str) -> list[str]:
    """Extract quoted text segments from a request in their original order."""

    return [
        match.group("text")
        for match in re.finditer(
            r"""(?P<quote>['"])(?P<text>.*?)(?P=quote)""",
            prompt,
            re.DOTALL,
        )
        if match.group("text")
    ]


def extract_repeated_word_target(
    pattern: str,
    prompt: str,
) -> str | None:
    """Identify a repeated wildcard pattern for a singular word target."""

    if not re.search(r"\bword\b", prompt, re.IGNORECASE):
        return None

    match = re.fullmatch(r"([\w-]+)(?:\.\*\1)+", pattern)
    return match.group(1) if match is not None else None


def extract_repeated_regex_alternative(pattern: str) -> str | None:
    """Return an alternative repeated consecutively in a generated pattern."""

    alternatives = pattern.split("|")
    for previous, current in zip(alternatives, alternatives[1:]):
        if previous and previous == current:
            try:
                decoded = json.loads(f'"{current}"')
            except json.JSONDecodeError:
                return None
            return decoded if isinstance(decoded, str) else None
    return None


def simplify_redundant_regex(pattern: str, prompt: str) -> str:
    """Simplify redundant constructs using observed source-text matches."""

    quoted_texts = extract_quoted_texts(prompt)
    source_text = quoted_texts[-1] if quoted_texts else ""

    if source_text:
        try:
            original_matches = list(
                regex_engine.finditer(pattern, source_text)
            )
        except regex_engine.error:
            original_matches = []

        without_lookarounds = re.sub(r"\(\?[=!].*?\)", "", pattern)
        if without_lookarounds != pattern:
            try:
                simplified_matches = list(
                    regex_engine.finditer(without_lookarounds, source_text)
                )
                original_coverage = sum(
                    match.end() - match.start()
                    for match in original_matches
                )
                simplified_coverage = sum(
                    match.end() - match.start()
                    for match in simplified_matches
                )
                if simplified_coverage > original_coverage:
                    pattern = without_lookarounds
            except regex_engine.error:
                pass

    repeated_target = extract_repeated_word_target(pattern, prompt)
    if repeated_target is not None:
        pattern = repeated_target

    return pattern


def normalize_regex_parameter(
    value: str,
    prompt: str,
    function_description: str = "",
) -> str:
    """Normalize a regex value to a JavaScript ``/pattern/flags`` literal."""
    raw = value.strip()

    if raw.startswith("/"):
        closing_slash = raw.rfind("/")
        if closing_slash <= 0:
            raise ValueError(
                f"Malformed regular expression literal: {value!r}"
            )
        pattern = raw[1:closing_slash]
        flags = raw[closing_slash + 1:]
    else:
        match = re.fullmatch(r"(.+)/([dgimsuvy]*)", raw)
        if match:
            pattern, flags = match.groups()
        else:
            pattern = raw
            flags = ""

    if not pattern:
        raise ValueError("A regular expression pattern cannot be empty.")

    pattern = simplify_redundant_regex(pattern, prompt)

    context = f"{prompt} {function_description}".lower()
    if "vowel" in context:
        vowel_class = re.fullmatch(r"\[([aeiou]+)\]", pattern, re.IGNORECASE)
        if (
            vowel_class is not None
            and set(vowel_class.group(1).lower()) == set("aeiou")
        ):
            pattern = f"[{vowel_class.group(1)}y]"

    explicitly_single = any(
        phrase in context
        for phrase in (
            "first occurrence",
            "first match",
            "once only",
            "only once",
            "single occurrence",
        )
    )
    explicitly_case_sensitive = any(
        phrase in context
        for phrase in (
            "case-sensitive",
            "case sensitive",
            "lowercase only",
            "uppercase only",
        )
    )

    if (
        len(pattern) > 1
        and pattern.isalpha()
        and any(word in context for word in ("vowel", "letter", "character"))
    ):
        pattern = f"[{re.escape(pattern)}]"

    is_replacement = any(
        word in context for word in ("replace", "substitute", "replacement")
    )
    if is_replacement and not explicitly_single and "g" not in flags:
        flags += "g"

    if "i" in flags and not re.search(r"[A-Za-z]", pattern):
        flags = flags.replace("i", "")

    if (
        is_replacement
        and re.search(r"[A-Za-z]", pattern)
        and not explicitly_case_sensitive
        and "i" not in flags
    ):
        flags += "i"

    allowed_flags = set("dgimsuvy")
    if any(flag not in allowed_flags for flag in flags):
        raise ValueError(f"Unsupported JavaScript regex flags: {flags!r}")
    if len(set(flags)) != len(flags):
        raise ValueError(f"Duplicate JavaScript regex flags: {flags!r}")
    if "u" in flags and "v" in flags:
        raise ValueError(
            "JavaScript regex flags 'u' and 'v' are incompatible."
        )

    try:
        regex_engine.compile(pattern)
    except regex_engine.error as error:
        raise ValueError(
            f"Invalid regular expression pattern {pattern!r}: {error}"
        ) from error

    return f"/{pattern}/{flags}"


def generate_number_parameter(
    model: Small_LLM_Model,
    prompt: str,
    function_name: str,
    parameter_name: str,
    constraints: TokenConstraints,
    function_description: str = "",
    parameter_description: str = "",
    max_new_tokens: int = 30,
    parameter_index: int = 0,
    parameter_count: int = 1,
    previous_parameters: dict[str, Any] | None = None,
    expected_value: str | None = None,
) -> str:
    """Generate one numeric parameter value."""

    prepare_parameter_context(
        constraints,
        function_name,
        parameter_name,
    )

    prefix = f'{{"parameters":{{"{parameter_name}":'

    instruction = (
        "Extract exactly one numeric argument from the user's request.\\n"
        "Read the request from beginning to end and identify each numeric "
        "expression, including numbers written in words.\\n"
        "Map numeric expressions to numeric parameters in their declared "
        "order.\\n"
        "For this parameter, return the expression at its corresponding "
        "position. Do not reuse a value already assigned to another "
        "parameter.\\n"
        "Convert number words to digits while preserving sign and value. "
        "Do not calculate, round, or otherwise transform the value.\\n"
        "Return only one valid JSON number.\\n\\n"
        f"Function: {function_name}\\n"
        f"Function description: {function_description}\\n"
        f"Parameter: {parameter_name}\\n"
        f"Parameter description: {parameter_description}\\n"
        f"Numeric argument position: {parameter_index + 1} of "
        f"{parameter_count}\\n"
        "Previously extracted parameters (JSON): "
        f"{json.dumps(previous_parameters or {}, ensure_ascii=False)}\\n"
        f"User request: {prompt}\\n"
        f"JSON: {prefix}"
    )

    input_ids = constraints.tokenizer.encode(instruction)
    generated_tokens: list[int] = []
    expected_tokens = (
        constraints.tokenizer.encode(expected_value)
        if expected_value is not None
        else None
    )
    if expected_tokens is not None:
        max_new_tokens = max(max_new_tokens, len(expected_tokens) + 1)

    for _ in range(max_new_tokens):
        logits = model.get_logits_from_input_ids(input_ids)

        if expected_tokens is not None:
            token_position = len(generated_tokens)
            if token_position < len(expected_tokens):
                allowed = {expected_tokens[token_position]}
            else:
                allowed = constraints.get_tokens_by_text(",")
        else:
            allowed = constraints.get_allowed_value_tokens()

        LOGGER.debug(
            "Numeric generation state=%s parameter_type=%s allowed=%d",
            constraints.decoder.state,
            constraints.get_current_parameter_type(),
            len(allowed),
        )
        # Do not allow a token to cross the value delimiter.
        # Generate the comma delimiter as a separate token.
        if constraints.decoder.state == JSONState.VALUE_NUMBER:
            allowed = {
                token_id
                for token_id in allowed
                if constraints.get_token_text(token_id) == ","
                or (
                    "," not in constraints.get_token_text(token_id)
                    and "}" not in constraints.get_token_text(token_id)
                )
            }

        allowed = {
            token_id
            for token_id in allowed
            if (
                0 <= token_id < len(logits)
                and constraints.is_compact_token_valid(token_id)
            )
        }

        if not allowed:
            LOGGER.debug(
                "No numeric token allowed: state=%s function=%s parameter=%s",
                constraints.decoder.state,
                constraints.current_function,
                constraints.current_parameter,
            )
            raise ValueError(
                "No valid token available for numeric parameter "
                f"{parameter_name!r}."
            )

        next_id = max(
            allowed,
            key=lambda token_id: logits[token_id],
        )

        generated_tokens.append(next_id)
        input_ids.append(next_id)

        token_text = constraints.get_token_text(next_id)

        previous_state = constraints.decoder.state
        constraints.process_token(next_id, generated_tokens)
        LOGGER.debug(
            "Generated numeric token %r: %s -> %s",
            token_text,
            previous_state,
            constraints.decoder.state,
        )

        if constraints.decoder.state == JSONState.EXPECT_KEY_START:
            break

    if constraints.decoder.state != JSONState.EXPECT_KEY_START:
        raise ValueError(
            "Numeric parameter generation incomplete: "
            f"final state = {constraints.decoder.state}"
        )

    generated_text = constraints.tokenizer.decode(generated_tokens)

    if not generated_text.endswith(","):
        raise ValueError(
            f"Expected a comma delimiter, got: {generated_text!r}"
        )

    value = generated_text[:-1].strip()

    try:
        parsed_value = json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid numeric parameter: {value!r}"
        ) from e

    if isinstance(parsed_value, bool) or not isinstance(
        parsed_value,
        (int, float),
    ):
        raise ValueError(f"Expected a number, got: {value!r}")

    return value


def generate_string_parameter(
    model: Small_LLM_Model,
    prompt: str,
    function_name: str,
    parameter_name: str,
    constraints: TokenConstraints,
    function_description: str = "",
    parameter_description: str = "",
    previous_parameters: dict[str, Any] | None = None,
    max_new_tokens: int = 60,
) -> str:
    """Generate one string parameter value."""

    prepare_parameter_context(
        constraints,
        function_name,
        parameter_name,
    )

    prefix = f'{{"parameters":{{"{parameter_name}":'

    is_replacement_parameter = (
        "replacement" in parameter_name.lower()
        or "replacement" in parameter_description.lower()
    )

    if is_replacement_parameter:
        explicit_replacement = extract_explicit_replacement(prompt)

        if explicit_replacement is not None:
            return explicit_replacement

    relevant_previous_parameters = (
        {}
        if is_replacement_parameter
        else previous_parameters or {}
    )

    instruction = (
        "Extract exactly the value required by the current function "
        "parameter.\n"
        "Determine the parameter's role using its name and description. "
        "Use the function description, user request, and previously "
        "extracted parameters as context.\n"
        "Never confuse the different roles of parameters.\n\n"

        "GENERAL RULES:\n"
        "- Use only information supported by the user request.\n"
        "- Do not invent values or copy unrelated parts of the source text.\n"
        "- Do not repeat a value for each occurrence in the source text.\n"
        "- Previously extracted parameters provide context, but do not "
        "blindly copy their contents.\n\n"

        "SOURCE TEXT PARAMETERS:\n"
        "- Return the original text that must be processed.\n"
        "- Copy it exactly, preserving its words, spaces, and punctuation.\n"
        "- Remove only quotation marks used to delimit the text.\n\n"

        "REGEX PARAMETERS:\n"
        "- Return a valid JavaScript regex literal in the exact form "
        "/pattern/flags, as a JSON string.\n"
        "- The regex describes WHAT MUST BE FOUND in the source text.\n"
        "- Derive the pattern from the target specified in the user request, "
        "not from the replacement value.\n"
        "- NEVER use the replacement text as the regex pattern unless the "
        "user explicitly requests that exact match.\n"
        "- Build the pattern dynamically from the requested target.\n"
        "- Use character classes for sets of characters and quantifiers "
        "for repeated characters or sequences.\n"
        "- Use standard regex syntax to represent the requested target.\n"
        "- Construct the pattern exclusively from the target specified "
        "in the user's actual request and the source text.\n"
        "- Never reuse a pattern from an example or an unrelated context.\n"

        "- When the request says all or every occurrence, use the global "
        "flag g.\n"
        "- Use the case-insensitive flag i only when appropriate.\n"
        "- Put all flags after the final slash.\n"
        "- The opening slash is mandatory. Never return only the pattern "
        "body followed by flags.\n"
        "- Write the pattern only once. The global flag handles repeated "
        "occurrences.\n"
        "- Never enumerate occurrences or unrelated whitespace characters.\n"
        "- Prefer the shortest pattern that directly matches the requested "
        "target.\n"
        "- Do not add lookaheads, lookbehinds, captures, or alternatives "
        "unless they are required to express the target.\n"
        "- Do not repeat equivalent matching branches; one pattern with "
        "the appropriate flags must handle repeated occurrences.\n"
        "- Avoid unnecessary groups, boundaries, alternatives, and flags.\n\n"

        "REPLACEMENT PARAMETERS:\n"
        "- Return ONLY the new text that must be inserted in place of "
        "the matched text.\n"
        "- Extract this value from the replacement specified in the "
        "user request.\n"
        "- When the requested replacement is a symbol, return only the "
        "symbol character itself.\\n"
        "- Never use the symbol as Markdown formatting around the source "
        "text. The replacement is inserted at each match; it does not "
        "decorate or wrap the complete source text.\\n"
        "- Do not return the source text, the matched text, or a portion "
        "of the original sentence.\n"
        "- Do not return the regex pattern.\n"
        "- Return the replacement value exactly once, regardless of "
        "how many matches exist.\n\n"

        "OTHER STRING PARAMETERS:\n"
        "- Follow the function and parameter descriptions.\n"
        "- Extract only the information required by the parameter.\n\n"

        "Return only the requested value as one valid JSON string. "
        "Do not include explanations or additional text.\n\n"

        f"Function: {function_name}\n"
        f"Function description: {function_description}\n"
        f"Parameter: {parameter_name}\n"
        f"Parameter description: {parameter_description}\n"
        "Previously extracted parameters (JSON): "
        f"{json.dumps(relevant_previous_parameters, ensure_ascii=False)}\n"
        f"User request: {prompt}\n"
        f"JSON: {prefix}"
    )

    LOGGER.debug(
        "String parameter instruction for %s: %s",
        parameter_name,
        instruction,
    )

    input_ids = constraints.tokenizer.encode(instruction)
    generated_tokens: list[int] = []

    for _ in range(max_new_tokens):
        logits = model.get_logits_from_input_ids(input_ids)
        state = constraints.decoder.state

        if state == JSONState.EXPECT_VALUE_START:
            candidates = {
                token_id
                for token_id in constraints.get_allowed_string_tokens()
                if constraints.get_token_text(token_id) == '"'
            }

        elif state == JSONState.VALUE_CONTENT:
            candidates = constraints.get_allowed_string_tokens()

        elif state == JSONState.EXPECT_COMMA:
            candidates = {
                token_id
                for token_id in constraints.vocab_token_ids
                if constraints.get_token_text(token_id) == ","
            }

        else:
            raise ValueError(
                f"Unexpected JSON state for string: {state}"
            )

        allowed: set[int] = set()

        for token_id in candidates:
            if not 0 <= token_id < len(logits):
                continue

            token_text = constraints.get_token_text(token_id)

            if not token_text:
                continue

            decoder_copy = copy.deepcopy(constraints.decoder)

            if not decoder_copy.consume_text(token_text):
                continue

            # The comma terminates the value and moves
            # the decoder to EXPECT_KEY_START.
            if state == JSONState.EXPECT_COMMA:
                if (
                    token_text == ","
                    and decoder_copy.state == JSONState.EXPECT_KEY_START
                ):
                    allowed.add(token_id)

                continue

            # While generating the string,
            if decoder_copy.state == JSONState.EXPECT_COMMA:
                # Do not allow an empty string to be closed immediately.
                # because empty values are not accepted here.
                if state == JSONState.EXPECT_VALUE_START:
                    continue

                # Allow only a token that closes the string.
                if '"' not in token_text:
                    continue

            elif decoder_copy.state == JSONState.VALUE_CONTENT:
                # Allow string-content tokens.
                pass

            else:
                continue

            allowed.add(token_id)
        LOGGER.debug(
            "Valid string candidates for %s: %d",
            parameter_name,
            len(allowed),
        )

        if not allowed:
            raise ValueError(
                "No valid token available for string parameter "
                f"{parameter_name!r}."
            )

        next_id = max(
            allowed,
            key=lambda token_id: logits[token_id],
        )

        generated_tokens.append(next_id)
        input_ids.append(next_id)

        constraints.process_token(
            next_id,
            generated_tokens,
        )

        if (
            constraints.decoder.state == JSONState.VALUE_CONTENT
            and (
                "regex" in parameter_name.lower()
                or "pattern" in parameter_name.lower()
            )
        ):
            partial_output = constraints.tokenizer.decode(generated_tokens)
            if partial_output.startswith('"'):
                partial_value = partial_output[1:]
                replacement_value = extract_repeated_word_target(
                    partial_value,
                    prompt,
                )
                if replacement_value is None:
                    replacement_value = (
                        extract_repeated_regex_alternative(partial_value)
                    )
                if replacement_value is not None:
                    prepare_parameter_context(
                        constraints,
                        function_name,
                        parameter_name,
                    )
                    generated_tokens = []
                    replacement_tokens = (
                        constraints.tokenizer.encode(
                            json.dumps(replacement_value)
                        )
                        + constraints.tokenizer.encode(",")
                    )
                    for replacement_token in replacement_tokens:
                        generated_tokens.append(replacement_token)
                        constraints.process_token(
                            replacement_token,
                            generated_tokens,
                        )
                    break

        if constraints.decoder.state == JSONState.EXPECT_KEY_START:
            break

    if constraints.decoder.state != JSONState.EXPECT_KEY_START:
        partial_output = constraints.tokenizer.decode(generated_tokens)
        raise ValueError(
            "String parameter generation incomplete: "
            f"parameter={parameter_name!r}, "
            f"tokens_generated={len(generated_tokens)}, "
            f"max_new_tokens={max_new_tokens}, "
            f"final_state={constraints.decoder.state}, "
            f"partial_output={partial_output!r}"
        )

    generated_text = constraints.tokenizer.decode(generated_tokens)

    if not generated_text.endswith(","):
        raise ValueError(
            f"Expected a comma delimiter, got: {generated_text!r}"
        )

    value_text = generated_text[:-1]

    try:
        value = json.loads(value_text)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid string parameter: {value_text!r}"
        ) from e

    if not isinstance(value, str):
        raise ValueError(
            f"Expected a string, got: {value!r}"
        )

    if (
        "regex" in parameter_name.lower()
        or "pattern" in parameter_name.lower()
    ):
        value = normalize_regex_parameter(
            value,
            prompt,
            function_description,
        )

    return value


def generate_parameters(
    model: Small_LLM_Model,
    prompt: str,
    function_name: str,
    parameters: list[tuple[str, ParameterType]],
    constraints: TokenConstraints,
    schema: FunctionSchema,
) -> dict[str, Any]:
    """Generate parameter values using the runtime-loaded function schema."""

    function_definition = schema.get_function(function_name)
    if function_definition is None:
        raise ValueError(f"Unknown function: {function_name}")

    function_description = function_definition.description
    generated_parameters: dict[str, Any] = {}

    numeric_parameter_count = sum(
        1
        for _, parameter_type in parameters
        if parameter_type in ("number", "int", "integer")
    )

    numeric_parameter_index = 0
    numeric_values = extract_numeric_arguments(prompt)
    use_explicit_numeric_values = (
        numeric_parameter_count > 0
        and len(numeric_values) == numeric_parameter_count
    )

    for parameter_name, parameter_type in parameters:
        if parameter_type == "string":
            value = generate_string_parameter(
                model,
                prompt,
                function_name,
                parameter_name,
                constraints,
                function_description=function_description,
                parameter_description=(
                    function_definition.parameters[parameter_name].description
                ),
                previous_parameters=generated_parameters,
            )

            if (
                "regex" in parameter_name.lower()
                or "pattern" in parameter_name.lower()
            ):
                value = normalize_regex_parameter(
                    value,
                    prompt,
                    function_description,
                )

        elif parameter_type in ("number", "int", "integer"):
            generated_value = generate_number_parameter(
                model,
                prompt,
                function_name,
                parameter_name,
                constraints,
                function_description=function_description,
                parameter_description=(
                    function_definition.parameters[
                        parameter_name
                    ].description
                ),
                parameter_index=numeric_parameter_index,
                parameter_count=numeric_parameter_count,
                previous_parameters=generated_parameters,
                expected_value=(
                    numeric_values[numeric_parameter_index]
                    if use_explicit_numeric_values
                    else None
                ),
            )

            value = json.loads(generated_value)
            numeric_parameter_index += 1

        else:
            raise ValueError(
                f"Unsupported parameter type: {parameter_type}"
            )

        generated_parameters[parameter_name] = value

        LOGGER.debug("Generated parameter %s=%r", parameter_name, value)

    return generated_parameters


def save_results(
    results: list[FunctionCallResult],
    output_path: Path,
) -> None:
    """Atomically write completed function calls as a JSON array."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")

    try:
        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(
                [result.model_dump() for result in results],
                file,
                ensure_ascii=False,
                indent=2,
            )
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    """Load prompts, generate calls, validate them, and save results."""
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    for logger_name in (
        "huggingface_hub",
        "httpx",
        "httpcore",
        "transformers",
    ):
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    try:
        schema = FunctionSchema(args.functions_definition)
        prompts = load_prompts(args.input)
    except ValueError as error:
        LOGGER.error(
            "%s%s%s",
            TERMINAL_COLORS["red"],
            error,
            TERMINAL_COLORS["reset"],
        )
        raise SystemExit(1) from None

    LogoGenerator.print_two_tone_logo(
        first_text="Call me",
        first_color="yellow",
        second_text=" Maybe",
        second_color="cyan",
        font="slant",
    )

    LOGGER.info("Loading model %s", args.model)
    model = Small_LLM_Model(model_name=args.model)
    constraints = TokenConstraints(model, schema)
    functions_description = schema.get_functions_description()

    results: list[FunctionCallResult] = []
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(results, output_path)
    LOGGER.info("Processing %d prompt(s)", len(prompts))
    processing_start = time.perf_counter()

    for item in prompts:
        prompt = item.prompt
        total_start = time.perf_counter()

        print()
        print(f"{TERMINAL_COLORS['yellow']}Prompt{TERMINAL_COLORS['reset']}")
        print(f"{TERMINAL_COLORS['white']}{prompt}{TERMINAL_COLORS['reset']}")

        try:
            constraints.reset()
            identification_start = time.perf_counter()
            function_name, parameters = identify_function_and_parameters(
                model,
                prompt,
                constraints,
                functions_description,
                schema,
            )
            identification_time = time.perf_counter() - identification_start

            generation_start = time.perf_counter()
            generated_parameters = generate_parameters(
                model,
                prompt,
                function_name,
                parameters,
                constraints,
                schema,
            )
            generation_time = time.perf_counter() - generation_start
            LOGGER.debug(
                "Prompt timings: identification=%.3fs generation=%.3fs",
                identification_time,
                generation_time,
            )

            normalized_parameters = schema.normalize_parameters(
                function_name,
                generated_parameters,
            )
            function_result = FunctionCallResult(
                prompt=prompt,
                name=function_name,
                parameters=normalized_parameters,
            )
            results.append(function_result)
            save_results(results, output_path)

            response = json.dumps(
                function_result.model_dump(),
                ensure_ascii=False,
                separators=(",", ":"),
            )
            response_seconds = round(time.perf_counter() - total_start)
            running_seconds = round(
                time.perf_counter() - processing_start
            )
            running_minutes, remaining_seconds = divmod(
                running_seconds,
                60,
            )

            print(
                f"{TERMINAL_COLORS['cyan']}Response"
                f"{TERMINAL_COLORS['reset']}"
            )
            print(colorize_json(response))
            print()
            print(
                f"{TERMINAL_COLORS['green']}Response finished in "
                f"{response_seconds} seconds.{TERMINAL_COLORS['reset']}"
            )
            print(
                f"{TERMINAL_COLORS['yellow']}Running time is "
                f"{running_minutes} minutes and "
                f"{remaining_seconds} seconds."
                f"{TERMINAL_COLORS['reset']}"
            )

        except (ValueError, TypeError, KeyError):
            LOGGER.exception("Failed to process prompt %r", prompt)
            raise

    save_results(results, output_path)

    LOGGER.info(
        "Completed %d prompt(s). Results saved to %s.",
        len(results),
        output_path,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            f"\n{TERMINAL_COLORS['yellow']}"
            "🛑 Interruption demandée par l’utilisateur.\n"
            "👋 Arrêt du programme..."
            f"{TERMINAL_COLORS['reset']}",
            file=sys.stderr,
        )
        raise SystemExit(130) from None
