# Python environment

Run all commands from the repository root (`TIES_2026_short_course/`).

## Install

```bash
conda env create --prefix ./env --file environment.yml
conda activate ./env
python -m ipykernel install --user --name TIES_environment --display-name "TIES_environment"
```

## Use

Each time you open a new terminal, activate the environment:

```bash
conda activate ./env
```

On Windows, use `conda activate .\env` instead.


## Updating the environment

```bash
conda activate ./env
conda install <package>
conda env export --from-history > environment.yml
sed -i '' -e '/^prefix:/d' -e 's|^name:.*|name: TIES_environment|' environment.yml
```