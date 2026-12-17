# Contributing to StockSage

Start with the [developer guide](docs/DEVELOPMENT.md). Use a short-lived branch for each change and describe the user-visible problem in your pull request. For a new provider or a model change, explain the data rights, evaluation design and expected failure behavior before introducing dependencies.

## Reproduce a result

Run these commands from an activated Python 3.12 environment after installation. Choose a fresh output directory for each replay.

```sh
python -m unittest discover -s tests -v
python scripts/reproduce.py --offline --out runs/contributor-check --verify evidence/v5
```

The reference replay checks source fingerprints too. Run it before editing to establish a baseline. If your changes alter the fingerprint, explain the difference and compare numerical outputs separately. Preserve the published reference until a reviewed replacement is ready.

## Before submitting

- Run the [release checks](docs/RELEASE.md) relevant to the change. Include exact commands and outcomes, including failures and skipped live checks.
- Add a regression test for each fix. For time-series changes, prove that later data cannot alter earlier predictions. Keep the zero forecast and report negative results.
- Exercise invalid inputs, missing data and unauthorized access. Use generated fixtures. Never attach credentials, account records, private logs or restricted provider data.
- For interface changes, include narrow and wide screenshots using synthetic data and describe keyboard behavior.
- Describe storage compatibility, operating costs and how to roll back. Keep unrelated refactors separate.

Report security issues privately to a repository maintainer. Keep credentials and sensitive reproduction details out of public issues.
