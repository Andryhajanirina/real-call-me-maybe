*This project has been created as part of the 42 curriculum by andry-ha.*

<p align="center">
  <img src="assets/banner.jpg" alt="Call Me Maybe project banner">
</p>

# Call Me Maybe

Call Me Maybe converts natural-language requests into structured function calls.
It uses a local language model, a runtime-loaded function schema, a custom
ByteLevel BPE tokenizer, and token-by-token constrained decoding.

The application selects a function from the available definitions, extracts
its arguments, validates their types, and writes the resulting calls as JSON.

## Description

The project is designed around three runtime inputs:

- `data/input/functions_definition.json` defines the available functions,
  their descriptions, parameter names, parameter types, and return types.
- `data/input/function_calling_tests.json` contains the natural-language
  prompts to process.
- `data/output/function_calling_results.json` is the default output file.

Each successful result has this structure:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {
    "a": 2.0,
    "b": 3.0
  }
}
```

Function names and parameter names are loaded from the definition file. They
are not embedded in the generation logic.

## Instructions

### Requirements

- Python 3.11 or newer.
- [uv](https://docs.astral.sh/uv/) for dependency and environment management.
- Access to the Hugging Face model repository used for inference.
- A Hugging Face access token when required by the model download settings.

### Installation

Clone the repository and enter the project directory:

```bash
git clone https://github.com/Andryhajanirina/call-me-maybe.git
cd call-me-maybe
```

Create a local environment file when a Hugging Face token is required:

```bash
cp .env.example .env
```

Set `HF_TOKEN` in `.env`, then install the project and development
dependencies:

```bash
make install
```

The project uses the local `llm_sdk` workspace package. The SDK directory is
part of the repository and is installed by `uv` as a workspace dependency.

### Run the application

Run with the default input, function definitions, output path, and model:

```bash
make run
```

Or invoke the command directly:

```bash
uv run call-me-maybe
```

The command-line options can override the default paths and model:

```bash
uv run call-me-maybe \
  --functions-definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json \
  --model Qwen/Qwen3-0.6B
```

Use `--verbose` to enable detailed token-generation diagnostics:

```bash
uv run call-me-maybe --verbose
```

The legacy spelling `--functions_definition` is also accepted.

### Terminal output

For each input prompt, the application displays the request, the generated
function-call JSON, the time spent on that response, and the cumulative
processing time:

```text
Prompt
What is the sum of -2 and -3?
Response
{"prompt":"What is the sum of -2 and -3?","name":"fn_add_numbers","parameters":{"a":-2.0,"b":-3.0}}

Response finished in 10 seconds.
Running time is 0 minutes and 10 seconds.
```

The durations above are illustrative; actual timings depend on the model,
hardware, cache state, and prompt.

### Environment variables

The `.env.example` file documents the `HF_TOKEN` variable. Do not commit a
real token or any other secret. Hugging Face cache locations can be configured
through the standard environment variables supported by the Hugging Face
libraries, such as `HF_HOME`.

## Algorithm explanation

The generation pipeline separates function selection, argument generation,
and final validation.

### 1. Load and index the function schema

`FunctionSchema` reads the function definition file at runtime and builds
indexes by function name. It also exposes the parameter names and types in
their declared order.

This keeps the generation process independent of a fixed list of functions.

### 2. Select a function with constrained decoding

The model receives the user's request and a description of the available
functions. At each generation step:

1. The model returns the logits for the next token.
2. `TokenConstraints` finds the vocabulary tokens that continue a valid
   function-name prefix.
3. Tokens outside that set are excluded.
4. The highest-scoring allowed token is selected.
5. Generation stops when a complete function name has been produced.

The model therefore chooses among function names loaded from the schema; it
cannot invent a new function name.

### 3. Generate arguments one at a time

After function selection, the application retrieves the selected function's
parameters from the schema. Each argument is generated separately.

The JSON decoder is initialized with a prefix containing the current parameter
key. The decoder tracks JSON syntax states, while `TokenConstraints` filters
candidate tokens according to the current parameter type and decoder state.

For string values, the decoder checks quotes, escapes, and string boundaries.
For numeric values, it checks signs, digits, decimal points, and exponents.
A generated value must reach the expected JSON delimiter before it is
accepted.

When the prompt contains explicit numeric literals and their count exactly
matches the number of numeric parameters, those literals are used as
token-by-token constrained candidates in their original order. If that
condition is not met, the model extracts the value; previously generated
arguments are included as context to reduce accidental reuse. This supports
both digit-form values and values written in words.

### 4. Normalize regular expressions

String parameters whose names identify them as regex or pattern values are
normalized to JavaScript `/pattern/flags` notation.

For replacement requests, the normalizer adds the global flag unless the
request explicitly limits the operation to one occurrence. Alphabetic
replacement patterns are made case-insensitive unless the request explicitly
requires case-sensitive matching.

### 5. Validate and serialize the result

`FunctionSchema.normalize_parameters()` checks each generated argument
against its declared type. Integer parameters use decimal half-up rounding:
for example, `26.5` becomes `27` and `-26.5` becomes `-27`.

The final result is serialized with the original prompt, selected function
name, and normalized parameters. Results are written atomically after each
successful prompt, so completed calls remain available if a later prompt
fails.

### Current parameter-generation scope

The constrained argument generator currently supports `string`, `number`,
`int`, and `integer` parameters. The schema models and normalization layer also
recognize `boolean`, `array`, and `object`, but the generation pipeline does
not yet implement token constraints for those value types and reports them as
unsupported. Nested array and object generation requires additional schema
metadata and corresponding JSON grammar states.

## Design decisions

- **Runtime schema:** function names and parameter definitions are loaded
  from JSON instead of being hard-coded in Python.
- **Token-level constraints:** the model's logits are filtered at every
  generation step; JSON validity is not left to prompt instructions alone.
- **Incremental parsing:** the JSON decoder validates partial tokens and
  supports tokens that contain more than one character.
- **Custom tokenizer:** the project implements ByteLevel BPE tokenization
  using the model vocabulary and merge rules.
- **Separate argument generation:** the function name and argument values are
  generated in distinct stages, reducing the amount of JSON structure the
  model must reproduce.
- **Centralized normalization:** type checks and integer rounding are applied
  after generation, in one schema-aware component.

## Performance analysis

The model is queried once per generated token. Function-name prefixes and
vocabulary lookups are precomputed, and decoded token text is cached to avoid
repeated tokenizer work.

The application records model-inference and constraint-processing timings.
Detailed diagnostics are available with `--verbose`.

No fixed accuracy or latency figure is claimed in this README. Performance
depends on the model, hardware, Hugging Face cache state, prompt length, and
function schema. Accuracy should be measured against the complete evaluation
set on the target machine.

## Challenges faced

- BPE tokens do not necessarily align with JSON characters. A single token can
  contain multiple characters, including a string delimiter.
- JSON strings require correct handling of escaped quotes, backslashes, and
  Unicode escapes.
- JSON numbers have state-dependent rules for signs, leading zeroes,
  fractional parts, and exponents.
- The model can prefer continuing a value when the correct delimiter has a
  lower logit. Numeric candidate constraints and explicit generation limits
  help prevent malformed or unnecessarily extended values.
- Regex parameters require both syntactic normalization and interpretation
  of the requested match and replacement behavior.

## Testing strategy

Run the checks with:

```bash
make lint
make test
```

The test suite covers:

- Function schema loading, parameter validation, and numeric normalization.
- JSON context tracking and incremental JSON parsing.
- JSON escapes, number syntax, and invalid character sequences.
- Tokenizer encoding, decoding, ByteLevel conversion, and BPE merges.
- Token constraints for function names and parameter types.
- String generation and numeric candidate constraints.
- Regex normalization and extraction of explicit numeric expressions.

Some tokenizer and token-constraint tests initialize the configured Hugging
Face model and therefore require the model files to be available locally or
downloadable. The tests that exercise the real model should be run in the
project environment before a release.

## Example usage

For a prompt such as:

```text
Add -2 and -3.
```

the application selects the matching function and generates a result similar
to:

```json
{
  "prompt": "Add -2 and -3.",
  "name": "fn_add_numbers",
  "parameters": {
    "a": -2.0,
    "b": -3.0
  }
}
```

The actual function name and parameter keys depend on the runtime definition
file. The output is written to the path passed through `--output`.

## Resources

- [Qwen model family](https://huggingface.co/Qwen)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers)
- [uv documentation](https://docs.astral.sh/uv/)
- [Python JSON documentation](https://docs.python.org/3/library/json.html)
- [Python regular-expression documentation](https://docs.python.org/3/library/re.html)

### Use of AI

ChatGPT was used as an assistance tool for code review, debugging discussions,
documentation drafting, and test-case design. The project owner remains
responsible for reviewing generated suggestions, running the tests, and
validating behavior with the target language model.
