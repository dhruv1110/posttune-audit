# Release checklist

The first release is an alpha. The supported entry point checks the settings in one GGUF file. Treat prediction comparisons, generated answers and Pipeline Audit as experimental.

## Before creating a tag

1. Update `__version__` in `src/posttune_audit/__init__.py`, the changelog and the install examples. Open a pull request to `main`. Confirm that the version agrees with the intended tag, currently `v0.1.0a1`.
2. Check all CI jobs, including the Python and operating system matrix. Repeat a job if GitHub reports a runner capacity failure. A cancelled check still needs a successful run.
3. Run the release workflow manually against the reviewed commit. Manual runs only build and verify. Download the resulting wheel and source archive and check the SHA-256 sums in the same folder. On macOS, run `shasum -a 256 -c SHA256SUMS.txt`.
4. In an empty Python 3.12 environment, install the wheel and run `posttune-audit demo` and `posttune-audit check-template --example`. The offline examples should produce MATCH, REVIEW, REVIEW and FAIL. The online example should show a difference in the tool-call formatting.
5. Check the README with five people who did not build the tool. Ask them to explain the custom format and the invalid token. Record where they needed help.

## Set up publishing once

Use a [GitHub environment](https://github.com/dhruv1110/posttune-audit/settings/environments) called `pypi`. Restrict deployment to reviewed release tags. Configure the following values in [PyPI publishing settings](https://pypi.org/manage/account/publishing/).

| Field | Value |
|---|---|
| PyPI project | `posttune-audit` |
| GitHub owner | `dhruv1110` |
| Repository | `posttune-audit` |
| Workflow filename | `release.yml` |
| Environment | `pypi` |

For a new project, use a [pending Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/). It does not reserve the name. For an existing project, verify ownership and configure its publisher instead. The workflow uses GitHub's short-lived identity. No stored PyPI token is needed.

When both sides match, set the [repository Actions variable](https://github.com/dhruv1110/posttune-audit/settings/variables/actions) `ENABLE_PYPI_PUBLISH` to `true` before the release tag is pushed. If the variable is absent, the workflow skips PyPI even if the GitHub release succeeds.

## Publish only after readiness checks

Pushing the matching version tag on the reviewed `main` commit starts publication. The release workflow builds fresh files, creates a GitHub prerelease for alpha versions and submits those files to PyPI if enabled. A manual run cannot publish.

Check the GitHub release assets and package listing. Use a fresh environment outside the repository for the last check.

```bash
python -m pip install --no-cache-dir posttune-audit==0.1.0a1
posttune-audit --version
posttune-audit demo
posttune-audit check-template --example
```

If publication fails, check both destinations before retrying. If PyPI has already accepted the release and its contents need correction, prepare a new version. Avoid moving a published tag.

## Update the documentation site

The public guides use GitHub Pages with the generated site on the `gh-pages` branch. Only publish from a reviewed checkout with the development dependencies installed. Check the preview install link and release version when changing code. Replace the archive install examples with the tested PyPI command after the first package release.

```bash
mkdocs build --strict
mkdocs serve
```

Inspect the homepage, the five-minute guide and the research equations. Stop the local server, then run `mkdocs gh-deploy --strict` to publish. This updates the site independently of PyPI. Check [the public site](https://dhruv1110.github.io/posttune-audit/) after the Pages build succeeds.
