# T42 Separate mapping file of the anonymizer

Issue: #95

Status: to build. Nothing here exists on main.

## Purpose

`anonymize_file(write=True)` and `anonymize_files()` write the anonymized text and a second JSON file with the detected names and their original values. The path of the second file is `target.with_suffix(".json")`. For `x.json` the anonymized text goes to `x.anonymized.json`, and the second file has the same path and replaces it. Whoever passes on that file passes on the original values.

`n.md` and `n.txt` in one batch both get `n.anonymized.json`, so the mapping of the first is lost.

`hellm anonymize --write` is not affected. It writes no second file.

## Public interface

Signatures stay. The name of the second file changes for all inputs:

| Input | Anonymized text | Mapping |
| --- | --- | --- |
| `x.json` | `x.anonymized.json` | `x.anonymized.json.mapping.json` |
| `n.md` | `n.anonymized.md` | `n.anonymized.md.mapping.json` |

```python
# anonymizer/convenience.py
def _sidecar_path(target: Path) -> Path:
    return target.with_name(target.name + ".mapping.json")
```

## Inputs and outputs

The content of both files stays as it is.

## Invariants and error behaviour

- The mapping path is never the path of the output or of an input.
- Both functions use the same helper.
- `anonymize_files()` with `out_dir` raises `ValueError` before the first request if two inputs would get the same output path, for example `a/n.md` and `b/n.md`. Today the second one replaces the first.
- The name says that the file has the mapping, so it is not passed on by mistake. It still contains the original values, and the docstring says so.
- The mapping file is written with mode 0600.

## Limits

None.

## Tests to write

In `tests/anonymizer/test_convenience.py`: `test_json_input_keeps_anonymized_output` for both functions, `test_same_stem_gets_two_mappings`, `test_mapping_file_mode`, `test_same_output_path_is_refused`. The first one fails without the fix.

## Acceptance criteria

1. After `anonymize_file("x.json", write=True)` with a fake model, no original value is in `x.anonymized.json`, and `x.anonymized.json.mapping.json` has the mapping.
2. After `anonymize_files(["n.md", "n.txt"])` there are two mapping files.
3. `anonymize_files(["a/n.md", "b/n.md"], out_dir="out")` raises `ValueError` and sends no request.
4. The changelog names the new file name and tells users of `.json` inputs to check the files they already have.

## Non-goals

Anonymizing JSON by field, encrypting the mapping.

## Open questions

None.
