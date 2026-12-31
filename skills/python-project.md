# python-project
> set up a new python project with a virtual env and run/test it

steps (run_shell, in order, checking output each time):

1. make + enter the folder: `mkdir -p "~/projects/<name>"` then `cd "~/projects/<name>"`.
2. create a venv:  `python -m venv .venv`   (timeout: 180)
3. install packages INTO the venv using its python (no need to "activate"):
   `.venv/bin/python -m pip install <packages>`   (timeout: 600)
   - if pip is old, first: `.venv/bin/python -m pip install --upgrade pip`.
4. write the starter file with save_document or run_shell, e.g. main.py.
5. run it with the venv python:  `.venv/bin/python main.py`.
6. tests: if there are tests, `.venv/bin/python -m pytest -q` (install pytest first).
7. report the result in one line; if a run errors, read the traceback and FIX it, then re-run.

