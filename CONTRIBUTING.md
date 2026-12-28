# Contributing and support

Use GitHub issues for reproducible bugs, compatibility requests and questions. Include the package version, operating system, command, expected result and a small public example. Check reports for private paths, prompts and tokens before sharing. Do not attach model weights. For sensitive security reports, use GitHub's private reporting option if available. Otherwise request a private contact channel without describing the issue publicly.

## Local checks

Use Python 3.10–3.12 in a new environment. No models or network are required to run the unit tests.

```bash
python -m pip install -e '.[dev]'
ruff check src tests scripts
ruff format --check src tests scripts
mypy src tests
pytest -m "not integration and not gpu" --cov=posttune_audit --cov-branch --cov-fail-under=85
mkdocs build --strict
```

Please include a regression test and a short description of user-visible changes. Keep synthetic files small and build them in tests. Record the source revision, runtime versions and limitations for empirical claims.

A single maintainer reviews changes and decides when to release. Reviews are best effort. Open an issue before starting a large integration so we can agree on a minimal example and a way to test it. Contributions use the project's MIT license.
