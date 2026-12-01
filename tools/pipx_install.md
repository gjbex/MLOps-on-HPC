# Installing DVC on HPC systems

Use `pipx` to install the DVC command in an isolated environment. If you cannot
install pipx, [install DVC directly in a virtual environment](#install-without-pipx).


## Prerequisites

You need Git and a Python 3 installation with `pip` and `venv`. Use the Python
module recommended by your HPC site or instructor if the system Python is too
old. For example, on a cluster with a module named `python`, run

```bash
module load python
python3 --version
```

If you install DVC using a Python module, load that same module in each login
session or batch job that uses DVC.


## Install with pipx

If `pipx --version` works, continue to the DVC installation. Otherwise, install
pipx in a virtual environment in your home directory and keep it active for
the next commands.

```bash
python3 -m venv "$HOME/pipx_venv"
source "$HOME/pipx_venv/bin/activate"
python -m pip install pipx
```

Install DVC with support for SSH remotes. The quotes keep the shell from
interpreting the brackets as a filename pattern.

```bash
pipx install 'dvc[ssh]'
pipx ensurepath
```

If you activated the pipx virtual environment above, run `deactivate`.
`pipx ensurepath` updates shell startup files. Start a new login session to
pick up the change and reload the Python module if you used one. To make
`dvc` available in your current shell or in a batch script that skips your
shell startup files, run

```bash
export PATH="${PIPX_BIN_DIR:-$HOME/.local/bin}:$PATH"
```

Verify that the command is on your path and starts successfully.

```bash
command -v dvc
dvc --version
```


## Install without pipx

Install DVC with SSH support in a dedicated virtual environment and verify the
installation while the environment is active.

```bash
python3 -m venv "$HOME/dvc_venv"
source "$HOME/dvc_venv/bin/activate"
python -m pip install 'dvc[ssh]'
dvc --version
```

In later sessions, load the same Python module if needed and run
`source "$HOME/dvc_venv/bin/activate"` before using `dvc`. Run `deactivate`
when you are done.


## Troubleshooting

An inherited `PYTHONPATH` can cause Python to load packages from outside
either environment. If DVC fails with an import error, try running it with
`PYTHONPATH` unset for that command.

```bash
env -u PYTHONPATH dvc --version
```

To apply this to interactive DVC commands, add an alias to your shell
configuration file.

```bash
alias dvc='env -u PYTHONPATH dvc'
```
