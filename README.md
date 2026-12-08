# QAEI coursework - Brendan Frain (02464991)

## Running
    python3 main.py path/to/data

`path/to/data` must contain `Emissions/`, `GC_Output/` and `QAEI_Contrails/` (the pre-calculated contrail data from Tutorial 3).

Outputs: `Results_Basic/` and `Results_Advanced/` (numerical.dat, Fuelburn.png, Ozone.png, PM.png), plus extra report figures in `Figures/`.
The SAF scenario (Part B) is printed to the terminal.

## Environment
    conda env create -f environment.yml
    conda activate contrails

if pyCycle/OpenMDAO fails due to version issues/numpy problems: main.py loads the saved engine results from my latest run `pycycle_results.npz`.
pyCycle is installed from GitHub commit ee7e161, as the 4.4.0 PyPI release is incompatible with NumPy 2.x.