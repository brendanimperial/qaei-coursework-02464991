# QAEI coursework - Brendan Frain (02464991)

## Message to marker:

Hello! This is my coursework submission for QAEI. Please read below advice on running and starting the suggested environment (due to an issue with pyCycle not being compatible with NumPy 2.x. which is required by pycontrails).

This code runs using many helper scripts as well as additional information contained in csv, such as the FRED data (for the monetisation calculations) as well as a .npz file which contains my latest outputs from my run of the pyCycle engine model (used in the P3T3 calculations). These are included for the running of the code and so should be downloaded alongside the rest of the scripts.

It should be noted, the .npz file is added purely in the case where there are issues with pyCycle due to its bugs with NumPy, what should happen is that the code catches any errors to the user and subsequently runs the saved .npz file with the pre-run data. As a bonus this also makes the code run a lot quicker!

Please also note that if the environment (see below) is installed, the code including the calibrated pyCycle model should run and there might be a stage where it appears the code stops running: don't worry, the pyCycle model takes approximately ~2 mins to run (at least on my machine!).

## Running
    python3 main.py path/to/data

`path/to/data` must contain `Emissions/`, `GC_Output/` and `QAEI_Contrails/` (the pre-calculated contrail data from Tutorial 3).

Outputs: `Results_Basic/` and `Results_Advanced/` (numerical.dat, Fuelburn.png, Ozone.png, PM.png), plus extra report figures in `Figures/`.
The SAF scenario (Part B) is printed to the terminal (as well as lots of other information for my sanity checking).

## Environment
    conda env create -f environment.yml
    conda activate qaei

If pyCycle/OpenMDAO fails due to version issues/numpy problems: main.py loads the saved engine results from my latest run `pycycle_results.npz`.
pyCycle is installed from GitHub commit ee7e161 (specifically 4.4.1-dev), as the 4.4.0 PyPI release is incompatible with NumPy 2.x.