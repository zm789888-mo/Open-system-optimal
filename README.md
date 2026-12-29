# Optimal control of dissipative resonators for coherent-state preparation and qubit readout

This repository contains the Python code, readout data, and reference plots for Figs. 2–12 of the paper. Figure 1 is a schematic. The calculations compare minimum-energy, minimum-time, counterdiabatic (CD), and reference drives for a damped resonator and for dispersive qubit readout.

The readout figures use two different constraints. In Fig. 4, two pulses reach the same final excited-state cavity amplitude, and their homodyne signal-to-noise ratios (SNRs) can differ. In Fig. 5, the pulses reach the same final SNR, and their cavity endpoints are free. The quantities compared there are drive cost and peak photon number.

## Quick start

Open a terminal in the directory containing this README. In a Python 3.11 virtual environment, install the versions used to test the plotting scripts.

~~~bash
python -m pip install numpy==1.26.4 scipy==1.13.1 matplotlib==3.8.4 SciencePlots==2.2.2
~~~

Run the numerical check, then redraw Fig. 5 from the supplied CSV files.

~~~bash
python coherent_minimum_energy.py --no-plot
python Fig4_Fig5_Fig6.py --figure 5 --redraw
~~~

The first command compares the analytical cavity trajectory and drive fluence with numerical integration. The second writes `Fig5.pdf` and `Fig5.png` beside the script. Default plotting commands overwrite files with the same names. To keep all archived plots, run the scripts in a working copy of this directory.

## Figures and commands

Each command below produces a PDF and a PNG for each listed figure. Keep the Python modules together so the plotting scripts can import the shared solvers.

| Figures | Command | Panels and quantities |
| --- | --- | --- |
| 2, 3, 7 | `python Fig2_Fig3_Fig7.py` | Fig. 2 shows drive cost and photon population. Fig. 3 shows minimum transfer time and geometric efficiency. Fig. 7 shows drive phase and amplitude. The default resonator detuning is 25 kHz. |
| 4–6 | `python Fig4_Fig5_Fig6.py --redraw` | Fig. 4 compares drives at a common endpoint. Fig. 5 compares drives at fixed SNR. Fig. 6 shows SNR robustness under independent variations of the decay rate and dispersive shift. The default selection also draws the falling-cos² comparison. |
| 8, 12 | `python Fig8_Fig12.py` | Fig. 8 compares drive amplitude and integrated cost for three protocols. Fig. 12 compares their homodyne SNRs and shows the dependence on local oscillator phase. |
| 9 | `python Fig9.py` | Trace-norm efficiency versus normalized cavity displacement, and cavity-field speed versus normalized time. |
| 10, 11 | `python Fig10_Fig11.py` | Fig. 10 shows cavity trajectories and homodyne SNR for three dispersive shifts. Fig. 11 shows the SNR bands under separate ±20% variations of the decay rate and dispersive shift. |

The archived PDFs are reference figures from the manuscript. Figs. 5, 6, and 8 were extracted directly from the paper. The other eight PDFs were matched to its embedded plots. All five plotting commands were run in a temporary directory to verify the output filenames. For Figs. 4–6, that check used the supplied CSVs. Pixel-level agreement with the archived figures has not been tested.

## Readout data and recalculation

| Figure | Supplied data | Contents |
| --- | --- | --- |
| 4 | `Fig4_endpoint.csv` | Complex drives, conditional cavity amplitudes, integrated SNR, and drive cost at a common endpoint |
| 5 | `Fig5_fixed_snr_traces.csv`, `Fig5_duration_scan.csv` | Fixed-SNR time traces and a 10–250 ns duration scan |
| 6 | `Fig6_robustness.csv` | Final SNR under independent sweeps of the resonator decay rate and dispersive shift |

To solve the dynamics again and write fresh plots and CSVs to a separate directory, run the first command below. To redraw one figure using those new data, run the second.

~~~bash
python Fig4_Fig5_Fig6.py --out results
python Fig4_Fig5_Fig6.py --out results --figure 5 --redraw
~~~

Select a single calculation with `--figure 4`, `--figure 5`, or `--figure 6`. The additional `--figure appendix` selection compares the fixed-SNR optimum with a falling cos² ramp using the Fig. 5 data. Omit `--redraw` when changing simulation parameters.

## Model and conventions

The dispersive model propagates two conditional cavity amplitudes from vacuum under a common complex drive,

$$
\dot{\alpha}_{\sigma}(t) =
-\left(\frac{\kappa}{2}+i\sigma\chi\right)\alpha_{\sigma}(t)
-\varepsilon(t), \qquad \sigma=\pm 1.
$$

The nominal readout parameters are $\kappa/(2\pi)=5$ MHz, $\chi/(2\pi)=-5$ MHz, and detection efficiency $\eta=1$. The SNR traces use uniform temporal integration. For each nominal pulse the local oscillator phase maximizes the integrated signal at the final time and stays fixed during readout. The phase map in Fig. 12 explicitly scans this angle.

- **Units.** Single-resonator calculations use microseconds. Dispersive-readout calculations use nanoseconds and angular frequencies in rad/ns. The `--chi-mhz` and `--kappa-mhz` options take frequencies divided by $2\pi$, in MHz.
- **Drive cost.** The figures use $J_E=\frac12\int_0^{t_f}|\varepsilon(t)|^2\,dt$. The fluence printed by `coherent_minimum_energy.py` is $2J_E$. Multiply a cost in ns⁻¹ by 1,000 to express it in µs⁻¹.
- **Photon limits.** Figure 5 flags peak populations above $n_{\mathrm{crit}}=100$ without reoptimizing the pulse. Where the fixed-SNR optimum exceeds the limit, its cost is a lower bound for a feasible pulse.

### Reference values at 80 ns

In the final row of `Fig4_endpoint.csv`, both endpoint-calibrated pulses reach $|\alpha_e|^2=8$. The minimum-energy pulse gives an SNR of **2.31134** and the rising sin² ramp gives **1.88784**. The latter sets the default target for the fixed-SNR scan in Fig. 5.
