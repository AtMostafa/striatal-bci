# decorrelation-bci

## Setup with uv (recommended)

1) Create a virtual environment:
```bash
uv venv
```

2) Activate it:
```bash
source .venv/Scripts/activate
```
or in Linux:
```bash
source .venv/bin/activate
```

3) Install the project and dependencies:
```bash
uv pip install -e .
```

### Maintaining the environment

Run `uv sync` to add/remove packages so the environment matches the versions specified in the `pyproject.toml`.

Run `uv sync --upgrade` to also update everything to the latest versions compatible, including pulling from GitHub.

Run `uv sync --upgrade-package pyaldata` to only update that specific package.

### Notable dependencies

- `bombcell==0.94` (GPL-3.0): extracellular ephys properties and putative striatal cell-type classification (`opbci.cellTypes`).

## Legacy conda setup
Need to install another tool?  
Add it to the `.env.yml` file and run:

```bash
conda env update -n opbci -f env.yml
```
