"""Tests for ByteLevel BPE tokenizer behavior."""

import json
from call_me_maybe.tokenizer import Tokenizer
from llm_sdk import Small_LLM_Model


def test_inspect_tokenizer_files(model: Small_LLM_Model) -> None:
    """Inspect the tokenizer configuration and BPE merges."""
    tokenizer_path = model.get_path_to_tokenizer_file()
    merges_path = model.get_path_to_merges_file()

    with open(tokenizer_path, "r", encoding="utf-8") as file:
        tokenizer_data = json.load(file)

    print("\n=== Structure de tokenizer.json ===")
    print("Top-level keys:", list(tokenizer_data.keys()))

    for section in (
        "normalizer",
        "pre_tokenizer",
        "model",
        "decoder",
        "post_processor",
    ):
        print(f"\n--- {section} ---")
        print(json.dumps(
            tokenizer_data.get(section),
            indent=2,
            ensure_ascii=False,
        )[:2500])

    print("\n=== Beginning of merges.txt ===")
    with open(merges_path, "r", encoding="utf-8") as file:
        for _ in range(10):
            line = file.readline()
            if not line:
                break
            print(line.rstrip())


def test_tokenizer_loading(model: Small_LLM_Model) -> None:
    """Test loading the tokenizer resources."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    print("\n=== Test du chargement du tokenizer ===")
    print("Token count:", len(tokenizer.vocab))
    print("Number of BPE merge rules:", len(tokenizer.merges))
    print("Token ID 1 :", tokenizer.id_to_token[1])
    print("Token ID 17 :", tokenizer.id_to_token[17])
    print("Configuration BPE :", tokenizer.config["model"]["type"])

    assert tokenizer.id_to_token[1] == '"'
    assert tokenizer.id_to_token[17] == "2"
    assert tokenizer.config["model"]["type"] == "BPE"
    assert len(tokenizer.merges) > 0


def test_tokenizer_merges(model: Small_LLM_Model) -> None:
    """Test tokenizer merges."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    print("\n=== BPE merge inspection ===")
    tokenizer.inspect_merges(limit=15)


def test_merge_ranks(model: Small_LLM_Model) -> None:
    """Test merge ranks."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    print("\n=== Test des rangs BPE ===")

    assert tokenizer.merge_ranks[("Ġ", "Ġ")] == 0
    assert tokenizer.merge_ranks[("ĠĠ", "ĠĠ")] == 1
    assert tokenizer.merge_ranks[("i", "n")] == 2

    rank = tokenizer.merge_ranks.get(("x", "y"))
    print("Rang de la paire ('x', 'y') :", rank)
    unknown_pair = ("<token_inexistant_1>", "<token_inexistant_2>")

    assert tokenizer.merge_ranks.get(unknown_pair) is None

    print("Les rangs BPE sont corrects.")


def test_apply_bpe(model: Small_LLM_Model) -> None:
    """Test apply bpe."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    print("\n=== Test de apply_bpe ===")

    result = tokenizer.apply_bpe(["i", "n"])

    print("Input : ['i', 'n']")
    print("Result :", result)

    assert result == ["in"]

    print("Simple BPE merge passed.")


def test_apply_bpe_multiple_merges(
    model: Small_LLM_Model,
) -> None:
    """Test apply bpe multiple merges."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    print("\n=== Test des fusions multiples ===")

    result = tokenizer.apply_bpe(
        ["e", "r", "i", "n"]
    )
    print("Input : ['e', 'r', 'i', 'n']")
    print("Result :", result)

    print("Rang e + r :", tokenizer.merge_ranks.get(("e", "r")))
    print("Rang i + n :", tokenizer.merge_ranks.get(("i", "n")))
    print("Rang er + in :", tokenizer.merge_ranks.get(("er", "in")))
    print("Rang in + in :", tokenizer.merge_ranks.get(("in", "in")))

    assert result == ["erin"]

    result = tokenizer.apply_bpe(["i", "n", "i", "n"])
    print("Input : ['i', 'n', 'i', 'n']")
    print("Result :", result)

    assert result == ["inin"]
    print("Multiple BPE merges passed.")


def test_apply_bpe_does_not_modify_input(
    model: Small_LLM_Model,
) -> None:
    """Test apply bpe does not modify input."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    symbols = ["i", "n"]
    original = symbols.copy()

    tokenizer.apply_bpe(symbols)

    assert symbols == original
    print("The original list remains unchanged.")


def test_bytelevel_encoding(model: Small_LLM_Model) -> None:
    """Test bytelevel encoding."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    print("\n=== Test ByteLevel ===")

    assert tokenizer.encode_bytelevel("A") == "A"
    assert tokenizer.encode_bytelevel(" ") == "Ġ"
    assert tokenizer.encode_bytelevel("Hello world") == (
        "HelloĠworld"
    )

    encoded_accent = tokenizer.encode_bytelevel("é")
    print("ByteLevel symbol for é:", repr(encoded_accent))
    print("Number of symbols:", len(encoded_accent))

    assert len(encoded_accent) == 2
    print("ByteLevel tests passed.")


def test_bytelevel_round_trip(
    model: Small_LLM_Model,
) -> None:
    """Test bytelevel round trip."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    samples = [
        "Hello world",
        "é",
        "Antananarivo",
        "Bonjour !",
        "🙂",
    ]

    print("\n=== Test aller-retour ByteLevel ===")

    for original in samples:
        encoded = tokenizer.encode_bytelevel(original)
        decoded = tokenizer.decode_bytelevel(encoded)

        print(
            f"{original!r} -> {encoded!r} -> {decoded!r}"
        )
        assert decoded == original

    print("All round-trip tests passed.")


def test_pre_tokenize(model: Small_LLM_Model) -> None:
    """Test pre tokenize."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    samples = [
        "Hello world!",
        "I'm learning Python.",
        "12345",
        "Bonjour !",
        "Antananarivo",
        "Hello\nworld",
        "🙂",
        "What is the sum of 2 and 3?",
    ]

    print("\n=== Pre-tokenization test ===")
    for sample in samples:
        pieces = tokenizer.pre_tokenize(sample)
        print(f"{sample!r} -> {pieces!r}")
        assert "".join(pieces) == sample

    print("All pre-tokenization tests passed.")


def test_tokenize_to_pieces(model: Small_LLM_Model) -> None:
    """Test tokenize to pieces."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    samples = [
        "Hello world!",
        "Bonjour !",
        "What is the sum of 2 and 3?",
        "I'm learning Python.",
        "é 🙂",
        "Replace all numbers in Hello 34 with NUMBERS",
    ]

    print("\n=== Pre-tokenization + ByteLevel + BPE test ===")
    for sample in samples:
        pieces = tokenizer.tokenize_to_pieces(sample)
        print(f"{sample!r} -> {pieces!r}")

        reconstructed = "".join(
            tokenizer.decode_bytelevel("".join(pieces))
        )
        assert reconstructed == sample

    print("All tokenization tests passed.")


def test_encode(model: Small_LLM_Model) -> None:
    """Test encode."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    samples = [
        "Hello world!",
        "Bonjour !",
        "I'm learning Python.",
        "é 🙂",
        "What is the sum of 2 and 3?",
    ]

    print("\n=== Test encode ===")
    for sample in samples:
        token_ids = tokenizer.encode(sample)
        print(f"{sample!r} -> {token_ids!r}")

        assert token_ids
        assert all(isinstance(token_id, int) for token_id in token_ids)

    print("All encoding tests passed.")


def test_encode_against_model(model: Small_LLM_Model) -> None:
    """Test encode against model."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    samples = [
        "Hello",
        "Hello world!",
        "Bonjour !",
        "I'm learning Python.",
        "12345",
        "é 🙂",
        "What is the sum of 2 and 3?",
        'Replace all numbers in "Hello 34" with NUMBERS',
        "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS"
    ]

    print("\n=== Comparison with the reference tokenizer ===")

    for sample in samples:
        expected = model.encode(sample).squeeze(0).tolist()
        actual = tokenizer.encode(sample)

        print(f"\nTexte : {sample!r}")
        print(f"Reference : {expected}")
        print(f"Notre code : {actual}")

        if expected == actual:
            print("Result : IDENTICAL")
        else:
            print("Result : DIFFERENT")

    print("\nComparison completed.")


def test_encode_decode(model: Small_LLM_Model) -> None:
    """Test encode decode."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    samples = [
        "Hello world!",
        "Bonjour !",
        "I'm learning Python.",
        "12345",
        "é 🙂",
        "Antananarivo",
        "What is the sum of 2 and 3?",
        'Replace all numbers in "Hello 34" with NUMBERS',
        "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS"
    ]

    print("\n=== Test encode/decode ===")

    for sample in samples:
        token_ids = tokenizer.encode(sample)
        decoded = tokenizer.decode(token_ids)

        print(f"Original : {sample!r}")
        print(f"IDs      : {token_ids}")
        print(f"Decoded   : {decoded!r}")

        assert decoded == sample

    print("All encode/decode tests passed.")


def test_decode_against_model(model: Small_LLM_Model) -> None:
    """Test decode against model."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    samples = [
        "Hello world!",
        "Bonjour !",
        "I'm learning Python.",
        "12345",
        "é 🙂",
        "Antananarivo",
        'Replace all numbers in "Hello 34" with NUMBERS',
    ]

    print("\n=== Decode comparison ===")

    for sample in samples:
        token_ids = tokenizer.encode(sample)

        expected = model.decode(token_ids)
        actual = tokenizer.decode(token_ids)

        print(f"\nTexte : {sample!r}")
        print(f"Reference : {expected!r}")
        print(f"Notre code : {actual!r}")

        assert actual == expected

    print("\nAll comparison tests passed.")


def test_decode_unknown_id(model: Small_LLM_Model) -> None:
    """Test decode unknown id."""
    tokenizer = Tokenizer(
        vocab_path=model.get_path_to_vocab_file(),
        tokenizer_path=model.get_path_to_tokenizer_file(),
        merges_path=model.get_path_to_merges_file(),
    )

    print("\n=== Test ID inconnu ===")

    try:
        tokenizer.decode([-1])
    except ValueError as error:
        print(f"Expected error: {error}")
    else:
        raise AssertionError("An unknown ID should have raised an error")

    print("Unknown ID test passed.")


def main() -> None:
    """Run this module as a diagnostic entry point."""
    model = Small_LLM_Model()
    test_encode_decode(model)
    test_decode_against_model(model)
    test_decode_unknown_id(model)


if __name__ == "__main__":
    main()
