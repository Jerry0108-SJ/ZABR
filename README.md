# ZABR

A Python library for ZABR pricing, implied volatility comparisons and calibration to USD SOFR swaption quotes.

## Run the notebooks

Start Jupyter in the project root, select the **Python (fe-course)** kernel and run the notebook from the first cell.

- `zabr_comparison.ipynb` compares pricing methods and plots terminal densities and implied volatilities.
- `zabr_calibration.ipynb` reads the Excel quotes in `zabr/data/` and compares the calibrated Hagan and ZABR ODE smiles.

For a fresh Python 3.11 environment, install the dependencies and register the kernel.

```sh
python -m pip install -r requirements.txt
python -m ipykernel install --user --name fe-course --display-name "Python (fe-course)"
python -m notebook
```

## Code layout

| Location | Contents |
| --- | --- |
| `zabr/model/zabr_model.py` | Model parameters (`ZABR` and `ODEParams`) |
| `zabr/analytics/zabr_analytics.py` | ODE pricing (`solve_ode`), coordinate transforms (`ode_coordinates`) and price splines (`solve_price_spline`) |
| `zabr/analytics/bachelier.py`, `hagan_sabr.py` | Normal implied volatility, density estimates and the Hagan SABR benchmark |
| `zabr/valuation/` | Monte Carlo simulation, model comparisons and reports |
| `zabr/calibration/smile_calibration.py` | Volatility smile calibration |
| `zabr/data/` | Market quotes and the Excel reader |
| `zabr/utilities/numerics.py` | Grid validation and numerical routines |

Import the public functions and model parameters directly from the package, for example `from zabr import ODEParams, solve_ode`.
