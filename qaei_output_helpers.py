# qaei_output_helpers.py
# QAEI coursework - output routines (results folders and numerical.dat), shared by basic and advanced methods.
# Import into main.py with: from qaei_output_helpers import ...

import os


def make_results_dir(name):
    """Create the results directory (e.g. Results_Basic) if it does not exist and return its name."""
    os.makedirs(name, exist_ok=True)
    return name


def write_numerical(filename, results, header=""):
    """Write labelled numerical results to a text file, one per line: label, value, unit.
    results = list of (label, value, unit); value None is written as TBD (not yet computed)."""
    with open(filename, "w") as f:
        for line in header.splitlines():
            f.write(f"# {line}\n")                                      # header lines as comments
        for label, value, unit in results:
            if value is None:
                v = "TBD"
            elif isinstance(value, str):
                v = value
            else:
                v = f"{value:.6g}"                                      # 6 significant figures
            f.write(f"{label:<62s} {v:>14s}  {unit}\n")