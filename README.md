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

## Legacy conda setup
Need to install another tool?  
Add it to the `env.yml` file and run:

```bash
conda env update -n opbci -f env.yml
```
