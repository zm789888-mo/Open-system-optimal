# Optimal Control of a Dissipative Resonator and Dispersive Qubit Readout

This repository accompanies *Optimal Control for Open Quantum System in Circuit Quantum Electrodynamics*. The Python scripts model coherent-state preparation in a damped resonator and dispersive qubit readout in circuit QED. They compare drive pulses by integrated cost, transfer time, peak photon number, and homodyne signal-to-noise ratio (SNR).

Two readout comparisons answer different questions. **At a fixed cavity endpoint**, how much drive cost does each pulse require, and what SNR does it produce? **At a fixed SNR**, how much drive cost can be saved if the final cavity states are free?

## Quick start

Download and extract the code archive from [Open-system-optimal](https://github.com/zm789888-mo/Open-system-optimal). If you used **Code → Download ZIP** and find a `.rar` file inside, extract that file as well. Open a terminal in the `python/` directory containing `coherent_minimum_energy.py`. Keep the scripts together because several import functions from neighboring files.

Use a Python 3 virtual environment. Python 3.11 is a suggested starting point. Install the dependencies and run the numerical check without opening a plot.

```bash
python -m pip install numpy "scipy>=1.12" "matplotlib>=3.6" SciencePlots
python coherent_minimum_energy.py --no-plot
```

The check compares the analytical cavity trajectory and drive fluence with numerical integration. With the default settings, the selected branch should reach a mean photon number of 8 at 80 ns. The program also prints the maximum trajectory discrepancy.

## Reproduce the main calculations

Run each script independently from the same directory. Use `--help` to inspect its options. The plotting scripts can overwrite existing output files with the same names.

| Command | Calculation | Default output |
| --- | --- | --- |
| `python plot_single_cavity.py` | Drive cost, photon population, minimum transfer time, geometric efficiency, and pulse profiles | PDF and PNG files in `figures/` |
| `python homodyne_snr.py` | Cavity trajectories and accumulated SNR at a common excited-state endpoint | `homodyne_snr_comparison.pdf` |
| `python equal_snr_duration_tradeoff.py` | Rescale two pulse shapes to the same final SNR at each duration | `equal_snr_duration_tradeoff.csv` and PDF |
| `python snr_constrained_duration_tradeoff.py` | Add the analytical minimum-cost pulse with free final cavity states | `snr_constrained_duration_tradeoff.csv` and PDF |
| `python chi_kappa_robustness_snr.py` | Vary the dispersive shift and decay rate separately while keeping each drive and homodyne phase fixed | `homodyne_snr_robustness.pdf` |

### Figure guide

For Figs. 2 and 3, `plot_single_cavity.py` uses a detuning of 25 kHz by default. It writes `Fig2_25kHz`, `Fig3_25kHz`, and `pulse_phase_amplitude_25kHz` in both PDF and PNG formats.

**Revised readout figures.** If the extracted directory includes `plot_snr_revised.py`, use the following commands to recompute all readout figures in a separate directory or to regenerate only Fig. 5 from the saved data.

```bash
python plot_snr_revised.py --out results
python plot_snr_revised.py --out results --figure 5 --redraw
```

| Selection | Comparison | Numerical data |
| --- | --- | --- |
| `--figure 4` | Minimum-energy drive and rising $\sin^2$ ramp at a common endpoint | `Fig4_endpoint.csv` |
| `--figure 5` | Drive cost and peak photon number at a common SNR over 10–250 ns | `Fig5_fixed_snr_traces.csv` and `Fig5_duration_scan.csv` |
| `--figure 6` | Relative SNR under independent variations of $\kappa$ and $\chi$ by up to ±20% | `Fig6_robustness.csv` |
| `--figure appendix` | Fixed-SNR optimum and falling $\cos^2$ ramp | Uses the Fig. 5 data |

If `snr_figures_revised/` already contains all four CSV files, run `python plot_snr_revised.py --redraw` to regenerate the plots without solving the dynamics. Omit `--redraw` when changing simulation parameters.

## Model and conventions

The dispersive model propagates the two conditional cavity amplitudes from vacuum under a common complex drive,

$$
\dot{\alpha}_{\sigma}(t) =
-\left(\frac{\kappa}{2}+i\sigma\chi\right)\alpha_{\sigma}(t)
-\varepsilon(t), \qquad \sigma=\pm 1.
$$

The readout calculations use uniform temporal integration. For each pulse, the local oscillator phase is chosen to maximize the integrated signal at the final time and remains fixed throughout the measurement. The nominal parameters are $\kappa/(2\pi)=5$ MHz, $\chi/(2\pi)=-5$ MHz, and detection efficiency $\eta=1$.

- **Units.** The single-resonator script uses microseconds. The readout scripts use nanoseconds and angular frequencies in rad/ns. The command-line options `--chi-mhz` and `--kappa-mhz` take frequencies divided by $2\pi$ in MHz.
- **Drive cost.** The figures use $J_E=\frac{1}{2}\int_0^{t_f}|\varepsilon(t)|^2\,dt$. The fluence printed by `coherent_minimum_energy.py` is $2J_E$. Multiply a cost in ns⁻¹ by 1,000 to express it in µs⁻¹.
- **Photon limits.** The duration scans flag threshold violations without reoptimizing the pulse. The standalone scripts default to a peak limit of 8. The revised Fig. 5 scan flags values above $n_{\mathrm{crit}}=100$. A fixed-SNR optimum that exceeds the chosen limit gives a lower bound on the feasible cost.

### Reference values

At 80 ns, the endpoint-calibrated pulses both reach $|\alpha_e|^2=8$. The minimum-energy pulse gives an SNR of approximately **2.31134**, compared with **1.88784** for the rising ramp. The fixed-SNR scan uses the latter value as its default target. Rescaling the drives generally changes their final cavity states.

## Additional comparisons

- `optimal_chi_comparison.py` compares minimum-energy pulses designed for different dispersive shifts.
- `rotating_pulse_snr.py` and `rotating_pulse_chi_comparison.py` evaluate rotating drives with constant amplitude.
- `exp_optimal_cd_comparison.py` compares exponential, minimum-energy, and counterdiabatic drives.
