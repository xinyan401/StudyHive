"""
Checks that the packages StudyHive needs are installed in the Python
interpreter running this project. Any that are missing are installed
automatically with pip (into the same interpreter / PyCharm .venv).
"""

import importlib.util
import os
import subprocess
import sys

# import name -> pip package name
REQUIRED = {
    "flask": "flask",
    "pandas": "pandas",
    "pyarrow": "pyarrow",
    "numpy": "numpy",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "matplotlib": "matplotlib",
}


def ensure_packages():
    missing = [pip for mod, pip in REQUIRED.items()
               if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    print("Installing missing packages:", ", ".join(missing))
    print(f"  (into {sys.executable})\n")
    cmd = [sys.executable, "-m", "pip", "install", *missing]
    result = subprocess.run(cmd)
    if result.returncode != 0:
        # pyarrow is optional - the built-in Parquet reader is used without it
        still = [m for m in missing if m != "pyarrow"
                 and importlib.util.find_spec(
                     {v: k for k, v in REQUIRED.items()}[m]) is None]
        if still:
            req = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "requirements.txt")
            sys.exit("\nCould not install: " + ", ".join(still) +
                     "\nOpen the PyCharm Terminal and run:\n"
                     f'  "{sys.executable}" -m pip install -r "{req}"\n')
        print("\npyarrow could not be installed - continuing with the "
              "built-in Parquet reader.\n")
        return
    importlib.invalidate_caches()
    print("\nPackages ready.\n")


ensure_packages()
