# Install the preview

Use Python 3.10, 3.11 or 3.12. Run `python --version` to check. The offline demo and file checks work without a GPU, account or model runtime.

## Create a separate environment

Open a terminal in a folder where you keep projects. Choose the commands for your system. A virtual environment keeps this installation separate from other Python projects.

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

Substitute your installed Python version if needed.

## Install and verify

```bash
python -m pip install https://github.com/dhruv1110/posttune-audit/archive/56d51485143724e4a3f3c0ecf9b41e89e3c940b5.zip
posttune-audit --version
posttune-audit demo
```

Expect `0.1.0a1` and four examples. This archive points to the exact preview code. It works before the first PyPI release. If the command isn't found, activate the environment again in your new terminal.

[Continue to the five-minute guide](first-check.md#run-the-offline-demo)

## Install from source

If you downloaded the preview source, open the directory containing `pyproject.toml`. Run `python -m pip install .` there. For live comparisons install only what you need.

| Goal | Command from the project directory |
|---|---|
| Save original predictions with Transformers | `python -m pip install ".[hf]"` |
| Score a trusted local GGUF with llama.cpp | `python -m pip install ".[llamacpp]"` |
| Run all four stages | `python -m pip install ".[hf,llamacpp]"` |
| Work on the code or docs | `python -m pip install -e ".[dev]"` |

The llama.cpp package may require a C++ compiler and CMake. The model tools download or load much larger files than the settings check. See [hardware and file requirements](model-checks.md) first.
