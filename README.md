# X-ray timing of compact objects

**Four FITS light curves · Averaged Fourier spectra · Lorentzian fits**

Two observations of GX 340+0 show excess power in different frequency bands. The panels below compare a continuum with models that add one or two Lorentzians. Each lower panel shows residuals divided by their estimated standard errors.

| GX 340+0 · sample 3 | GX 340+0 · sample 4 |
|---|---|
| ![Sample 3 timing](results/Sample_data3/timing.png) | ![Sample 4 timing](results/Sample_data4/timing.png) |

## Observation index

The links open each spectrum, plot and fit table. Frequencies below come from the **single** Lorentzian fit over the default band.

| Sample | FITS target | Cadence | Segments | Centroid | χ² / dof |
|---|---|---:|---:|---:|---:|
| [1](results/Sample_data1/) | GRS1915+10 | 10 ms | 286 | 1.015 Hz | 1050.65 / 98 |
| [2](results/Sample_data2/) | GX_339-4 | 10 ms | 160 | 2.798 Hz | 292.62 / 98 |
| [3](results/Sample_data3/) | GX 340+0 | 5 ms | 333 | 26.149 Hz | 153.16 / 98 |
| [4](results/Sample_data4/) | GX 340+0 | 5 ms | 590 | 19.758 Hz | 338.92 / 98 |

**These are exploratory fits.** Sample 1 has strong structured residuals. A broad component may absorb continuum curvature. The optimizer can find local minima and no trials correction or detection test is applied. The files are used as supplied, with no independent exposure, background or dead-time correction. Sample 1 even has FRACEXP values above unity. Verify instrument processing before interpreting absolute powers.

## From light curve to power density

1. Read TIME and RATE from extension 1 and use TIMEDEL in seconds. Split on invalid bins and cadence departures over 5%. Keep complete, positive-mean blocks of 1,024 bins.
2. Divide each block by its mean and subtract one. Scale squared Fourier magnitudes by 2Δt/N for a one-sided fractional-rms spectrum. Drop DC and Nyquist for fitting. The Parseval test checks integrated variance.
3. Average within logarithmic bins (60 per decade) per segment, then estimate the mean and standard error across segments.
4. Fit A f⁻ᵅ + C by weighted least squares. Seed each new Lorentzian at the largest standardized positive residual and refit all parameters. Width is FWHM, bounded below by one Fourier bin. Q equals centroid divided by FWHM. Local covariance errors assume independent bins and can be unreliable at boundaries.

For a focused fit after installation, run `python run.py data/Sample_data3.lc --length 2048 --low 2 --high 45`. This replaces sample 3 outputs. Run the default command again to restore the comparison.

## Reproduce the figure and tables

From the repository root on Python 3.12, run the following in a POSIX shell. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
```

The default run writes to [results](results/) without opening a display. Matching output files are replaced. Run `python run.py --help` for options. The [original materials](archive/) are preserved for comparison and may require historical dependencies or paths.
