# Project README template

<div align="justify">

Copy the template below into `scripts/<project_name>/README.md` and replace every placeholder. Remove any section that does not apply. The text is justified as described in the [publishing workflow](publishing.md#documents).

````markdown
# Project title

<div align="justify">

One or two sentences describing what the project does and why it is useful.

## Requirements

- Language and version: for example, Python 3.12.
- Dependencies: `scripts/<project_name>/requirements.txt`, or "none".

## Usage

Run from the repository root:

```bash
python scripts/<project_name>/main.py --input data/examples/<file>
```

## Inputs

| Name | Format | Description |
| :--- | :--- | :--- |
| `<input>` | CSV | Content of the input and units of measure. |

## Outputs

| File | Description |
| :--- | :--- |
| `outputs/<project_name>/<file>` | Content of the output. |

## Method

Formulas, assumptions, units of measure, interest-rate conventions and parameter values.

## Verification

Known results and edge cases used to check the implementation, the numerical tolerances adopted and the exact command to reproduce the checks.

## References

Sources for formulas, data and any reused code.

</div>
````

</div>
