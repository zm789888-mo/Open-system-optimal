"""Reproduce Figs. 4–6 and the falling-cos² comparison for dispersive readout.

Place this file next to coherent_minimum_energy.py, equal_snr_duration_tradeoff.py
and snr_constrained_duration_tradeoff.py. Run python Fig4_Fig5_Fig6.py or
python Fig4_Fig5_Fig6.py --figure 5. To change only the plot style, edit
COLOR, STYLE, LABEL or setup_style(), then run python Fig4_Fig5_Fig6.py --redraw
to read the supplied CSVs without rerunning the solver. Units: ns, rad/ns.
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import simpson, solve_ivp
import scienceplots
plt.style.use(['science', 'no-latex'])
try:
    from scipy.integrate import cumulative_simpson as integrate_trace
except ImportError:  # SciPy < 1.12
    from scipy.integrate import cumulative_trapezoid as integrate_trace
from matplotlib.ticker import MaxNLocator, PercentFormatter

# Prefer sibling modules. A separate working copy can use the original project
# read-only. Change this fallback if you move the project to another drive.
ORIGINAL_PROJECT = Path(r"D:\程序\python")
HERE = Path(__file__).resolve().parent
MODULES = (
    "coherent_minimum_energy",
    "equal_snr_duration_tradeoff",
    "snr_constrained_duration_tradeoff",
)
PROJECT = next(
    (
        folder
        for folder in (HERE, ORIGINAL_PROJECT)
        if all((folder / (name + ".py")).is_file() for name in MODULES)
    ),
    None,
)
if PROJECT is not None:
    sys.path.insert(0, str(PROJECT))
    from coherent_minimum_energy import hahn_solution, minimum_energy_solution
    from equal_snr_duration_tradeoff import CHI, KAPPA, REFERENCE_TIME, TARGET
    from snr_constrained_duration_tradeoff import kernel, peak_refined

    T0 = REFERENCE_TIME

MAIN = ("optimal", "sin2", "snr_optimal")
PULSES = (*MAIN, "cos2")
LABEL = {
    "optimal": "Min. energy",
    "sin2": r"$\sin^2$ ramp",
    "snr_optimal": "SNR-optimal",
    "cos2": r"Falling $\cos^2$",
}
# Use the same sin-squared reference as in the single-resonator figures.
COLOR = {
    "optimal": "C0",
    "sin2": "C3",
    "snr_optimal": "C4",
    "cos2": "C1",
}
STYLE = {
    "optimal": "-",
    "sin2": "-.",
    "snr_optimal": (0, (7, 2.5)),
    "cos2": (0, (3.2, 1.5)),
}
OUT = HERE


def drive_shapes(t, duration, amplitude):
    """First two fields share the same e endpoint before SNR rescaling."""
    x = np.pi * t / (2 * duration)
    endpoint = minimum_energy_solution(t, duration, CHI, KAPPA, 1, TARGET)[0]
    return np.array(
        [
            endpoint,
            amplitude * np.sin(x) ** 2,
            kernel(duration, t).conjugate(),
            np.cos(x) ** 2,
        ]
    )


def evaluate(duration, eta, points, target_snr=None):
    """Solve both branches and integrate their difference with uniform weight."""
    t = np.linspace(0, duration, points)
    _, amplitude = hahn_solution(t, duration, CHI, KAPPA, 1, TARGET)
    drives = drive_shapes(t, duration, amplitude)
    response = kernel(duration, t)
    projections = simpson(drives * response, x=t, axis=1)
    gains = np.sqrt(2 * eta * KAPPA / duration) * np.abs(projections)
    if np.any(gains <= 1e-14):
        raise ValueError("Zero readout response. Check the duration and dispersive shift.")
    # Without a target, Fig. 4 keeps the original endpoint calibration.
    scales = np.ones(len(PULSES)) if target_snr is None else target_snr / gains
    drives *= scales[:, None]
    rates = KAPPA / 2 + 1j * CHI * np.array([1, -1])[:, None]

    def rhs(time, state):
        e, g, _ = state.reshape(3, -1)
        eps = scales * drive_shapes(time, duration, amplitude)
        return np.concatenate((-rates[0] * e - eps, -rates[1] * g - eps, e - g))

    initial = np.zeros(3 * len(PULSES), dtype=complex)
    sol = solve_ivp(
        rhs,
        (0, duration),
        initial,
        t_eval=t,
        dense_output=True,
        method="DOP853",
        rtol=2e-11,
        atol=2e-13,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    e, g, integral = sol.y.reshape(3, len(PULSES), -1)
    np.testing.assert_allclose(e[:2, -1], scales[:2] * TARGET, rtol=1e-8)
    np.testing.assert_allclose(integral[:, -1], projections * scales, rtol=3e-8, atol=2e-10)
    results = {}
    for j, name in enumerate(PULSES):
        # Calibrate the LO once per pulse, then keep it fixed for the entire record.
        phase = np.angle(integral[j, -1])
        signal = np.real(np.exp(-1j * phase) * integral[j])
        snr = np.zeros_like(t)
        snr[1:] = np.sqrt(2 * eta * KAPPA / t[1:]) * abs(signal[1:])
        peaks = []
        for branch, trajectory in enumerate((e[j], g[j])):
            index = branch * len(PULSES) + j
            peaks.append(
                peak_refined(t, abs(trajectory) ** 2, lambda s: abs(sol.sol(s)[index]) ** 2)
            )
        results[name] = dict(
            t=t,
            drive=drives[j],
            e=e[j],
            g=g[j],
            phase=phase,
            snr=snr,
            cost=0.5 * simpson(abs(drives[j]) ** 2, x=t),
            peak_e=peaks[0],
            peak_g=peaks[1],
            peak=max(peaks),
        )
    if target_snr is not None:
        np.testing.assert_allclose([v["snr"][-1] for v in results.values()], target_snr, rtol=3e-8)
        lower_bound = (
            target_snr**2 * duration / (4 * eta * KAPPA * simpson(abs(response) ** 2, x=t))
        )
        np.testing.assert_allclose(results["snr_optimal"]["cost"], lower_bound, rtol=1e-9)
        if any(v["cost"] < lower_bound * (1 - 1e-8) for v in results.values()):
            raise ArithmeticError("A control violates the fixed-SNR energy bound.")
    return results


def duration_scan(durations, goal, eta, points, nominal, out):
    rows = []
    for duration in durations:
        cases = nominal if duration == T0 else evaluate(duration, eta, points, goal)
        best = cases["snr_optimal"]["cost"]
        for name, case in cases.items():
            rows.append(
                dict(
                    pulse=name,
                    duration_ns=duration,
                    target_snr=goal,
                    calculated_snr=case["snr"][-1],
                    cost_ns_inv=case["cost"],
                    cost_us_inv=1000 * case["cost"],
                    peak_plus=case["peak_e"],
                    peak_minus=case["peak_g"],
                    peak_both=case["peak"],
                    max_final_photons=max(abs(case["e"][-1]) ** 2, abs(case["g"][-1]) ** 2),
                    peak_drive_ns_inv=max(abs(case["drive"])),
                    lo_phase_rad=case["phase"],
                    saving_percent=100 * (1 - best / case["cost"]),
                    exceeds_critical=int(case["peak"] > 100),
                )
            )
    with (out / "Fig5_duration_scan.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return {
        name: {
            field: np.array([row[field] for row in rows if row["pulse"] == name])
            for field in ("cost_us_inv", "peak_both", "saving_percent")
        }
        for name in PULSES
    }


def robustness(cases, deviations, eta, out):
    """Change only the plant and the monitored-port prefactor. Freeze drive and LO."""
    t = cases["sin2"]["t"]
    curves = {}
    columns = {"fractional_deviation": deviations}
    for param in ("kappa", "chi"):
        k = KAPPA * (1 + deviations) if param == "kappa" else np.full_like(deviations, KAPPA)
        chi = CHI * (1 + deviations) if param == "chi" else np.full_like(deviations, CHI)
        rate = (k / 2 + 1j * chi)[:, None]
        # K is the difference of conjugate responses for opposite branch detunings.
        e_response = -np.expm1(-rate * (T0 - t)) / rate
        response = e_response.conjugate() - e_response
        curves[param] = {}
        for name in MAIN:
            case = cases[name]
            z = simpson(response * case["drive"], x=t, axis=1)
            snr = np.sqrt(2 * eta * k / T0) * abs(np.real(np.exp(-1j * case["phase"]) * z))
            ratio = snr / case["snr"][-1]
            np.testing.assert_allclose(ratio[len(deviations) // 2], 1, atol=2e-9)
            curves[param][name] = ratio
            columns[f"{param}_{name}_snr"] = snr
            columns[f"{param}_{name}_ratio"] = ratio
    save_columns(out / "Fig6_robustness.csv", columns)
    return curves


def save_columns(path, columns):
    np.savetxt(
        path,
        np.column_stack(list(columns.values())),
        delimiter=",",
        header=",".join(columns),
        comments="",
        fmt="%.13g",
    )


def save_traces(path, cases, names):
    data = {"time_ns": cases["sin2"]["t"]}
    for name in names:
        case = cases[name]
        for component in ("drive", "e", "g"):
            data[f"{name}_{component}_real"] = case[component].real
            data[f"{name}_{component}_imag"] = case[component].imag
        data[f"{name}_snr"] = case["snr"]
    for name in names:
        if "cost_trace" in cases[name]:
            data[f"{name}_cost_us_inv"] = cases[name]["cost_trace"]
        if "D_phi" in cases[name]:
            data[f"{name}_D_phi"] = cases[name]["D_phi"]
    save_columns(path, data)


def setup_style():
    try:
        import scienceplots  # Register the same styles as the original figures.
    except ImportError:
        plt.style.use("default")
    else:
        plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            # C0, C3 and C4 follow the SciencePlots colour cycle.
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 12,
            "axes.labelsize": 14,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 11.5,
            "ytick.labelsize": 11.5,
            "xtick.top": True,
            "ytick.right": True,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.grid": False,
            "pdf.fonttype": 42,
        }
    )


def panels(nrows, ncols, figsize):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, layout="constrained")
    fig.get_layout_engine().set(w_pad=5 / 72, h_pad=4 / 72, wspace=0.05, hspace=0.065)
    for ax, letter in zip(axes.flat, "abcd"):
        ax.set_title(f"({letter})", loc="left", fontsize=15, pad=5)
        ax.minorticks_on()
        ax.tick_params(which="major", length=4)
        ax.tick_params(which="minor", length=2)
    return fig, axes.ravel()


def line(ax, name, x, y):
    ax.plot(x, y, color=COLOR[name], ls=STYLE[name], lw=2, dash_capstyle="round")


def tag(ax, name, x, y, label=None, dx=0, dy=0, align="left"):
    ax.annotate(
        label or LABEL[name],
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=COLOR[name],
        ha=align,
        va="center",
        fontsize=11.5,
    )


def save(fig, out, stem):
    for extension in ("pdf", "png"):
        fig.savefig(out / (stem + "." + extension), dpi=300, facecolor="white")
    plt.close(fig)


def endpoint_costs(cases):
    """Integrate the fixed, full-length pulses up to tau, without rescaling them."""
    for name in ("optimal", "sin2"):
        case = cases[name]
        # J_E(tau) = (1/2) integral |epsilon|^2 dt. Convert ns^-1 to us^-1.
        case["cost_trace"] = (
            0.5 * 1000 * integrate_trace(abs(case["drive"]) ** 2, x=case["t"], initial=0.0)
        )


def plot_endpoint(cases, out):
    """Two drives calibrated to the same excited-branch endpoint."""
    fig, (iq, energy, sn, homodyne) = panels(2, 2, (7.5, 6.85))
    t = cases["sin2"]["t"]
    t_end = t[-1]
    names = ("optimal", "sin2")
    homodyne_traces(cases, names)
    for name in names:
        case = cases[name]
        # In the IQ plane colour identifies the pulse and line style the qubit state.
        for branch, style in (("e", "-"), ("g", "--")):
            a = case[branch]
            iq.plot(a.real, a.imag, ls=style, lw=2, color=COLOR[name])
            j = int(0.57 * len(a))
            k = min(len(a) - 1, j + max(1, round(0.008 * len(a))))
            iq.annotate(
                "",
                xy=(a[k].real, a[k].imag),
                xytext=(a[j].real, a[j].imag),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=COLOR[name],
                    lw=1.35,
                    shrinkA=0,
                    shrinkB=0,
                    mutation_scale=11,
                ),
            )
        g = case["g"][-1]
        iq.plot(g.real, g.imag, "s", ms=4, color=COLOR[name])
        if name == "optimal":
            tag(iq, name, g.real, g.imag, r"$\alpha_g$", dx=-2, dy=10, align="right")
        else:
            tag(iq, name, g.real, g.imag, r"$\alpha_g$", dx=4, dy=5)
        for ax, field in ((energy, "cost_trace"), (sn, "snr"), (homodyne, "D_phi")):
            line(ax, name, t, case[field])
            ax.plot(t_end, case[field][-1], "o", color=COLOR[name], ms=3.5)
    target = cases["sin2"]["e"][-1]
    iq.plot([0, target.real], [0, target.imag], "o", color="black", ms=4)
    iq.annotate(
        r"$\alpha_e^{\rm tar}$",
        (target.real, target.imag),
        xytext=(6, -4),
        textcoords="offset points",
        va="center",
    )
    iq.set(xlabel=r"$I$", ylabel=r"$Q$", aspect="equal", xlim=(-3.35, 1.15), ylim=(-1.93, 2.02))
    for ax in (energy, sn, homodyne):
        ax.set(xlabel=r"Time $t$ [ns]", xlim=(0, 1.035 * t_end))
        ax.set_xticks(np.linspace(0, t_end, 5))
    energy.set(ylabel=r"$J_E(t)$ [$\mu{\rm s}^{-1}$]",
               ylim=(0, 1.12 * max(cases[n]["cost_trace"][-1] for n in names)))
    sn.set(ylabel=r"$\mathrm{SNR}(t)$", ylim=(0, 1.14 * max(cases[n]["snr"].max() for n in names)))
    for name, fraction, pos in (("optimal", 0.54, (0.29, 0.54)), ("sin2", 0.84, (0.80, 0.17))):
        x = fraction * t_end
        sn.annotate(
            LABEL[name],
            (x, np.interp(x, t, cases[name]["snr"])),
            xytext=pos,
            textcoords="axes fraction",
            ha="center",
            va="center",
            color=COLOR[name],
            fontsize=11.5,
            arrowprops=dict(arrowstyle="-", color=COLOR[name], lw=0.8),
        )
    signals = np.array([cases[n]["D_phi"] for n in names])
    homodyne.fill_between(t, signals[0], signals[1], color=COLOR["optimal"], alpha=0.12,
                          linewidth=0, zorder=0)
    homodyne.set(ylabel=r"Homodyne signal",
                 ylim=(min(0., 1.08 * signals.min()), 1.10 * signals.max()))
    save(fig, out, "Fig4")


def homodyne_traces(cases, names=MAIN):
    """Signed quadrature with one fixed LO phase per pulse."""
    for name in names:
        case = cases[name]
        separation = case["e"] - case["g"]
        # The original endpoint CSV contains both fields but no LO phase.
        phase = case.get("phase")
        if phase is None:
            phase = np.angle(simpson(separation, x=case["t"]))
        case["D_phi"] = np.real(np.exp(-1j * phase) * separation)


def plot_tradeoff(cases, durations, scan, out):
    fig, (drive, sn, energy, photons) = panels(2, 2, (7.65, 6.25))
    for name in MAIN:
        case = cases[name]
        line(drive, name, case["t"], 1000 * abs(case["drive"]))
        line(energy, name, durations, scan[name]["cost_us_inv"])
        line(photons, name, durations, scan[name]["peak_both"])
        line(sn, name, case["t"], case["snr"])
    drive.set(
        xlabel=r"Time $t$ [ns]",
        ylabel=r"$|\varepsilon(t)|$ [$\mu{\rm s}^{-1}$]",
        xlim=(0, T0),
        ylim=(0, 1.12 * max(1000 * abs(cases["sin2"]["drive"]))),
    )
    for name, x, y in (
        ("sin2", 0.56, 0.75),
        ("optimal", 0.83, 0.38),
        ("snr_optimal", 0.42, 0.085),
    ):
        tag(drive, name, T0 * x, y * drive.get_ylim()[1], align="center")
    energy.set(yscale="log", ylabel=r"$J_E$ [$\mu{\rm s}^{-1}$]")
    photons.set(yscale="log", ylabel=r"$n_{\rm peak}$")
    photons.axhline(8, ls=":", lw=1, color="0.4", zorder=0)
    photons.text(
        0.96, 10, r"$n_{\rm peak}=8$", transform=photons.get_yaxis_transform(), ha="right", fontsize=10
    )
    top = photons.get_ylim()[1]
    if top > 100:
        photons.axhspan(100, top, facecolor="0.92", zorder=-2)
        photons.set_ylim(top=top)
        photons.text(
            0.95,
            145,
            r"$n_{\rm peak}>n_{\rm crit}=100$",
            ha="right",
            fontsize=10,
            transform=photons.get_yaxis_transform(),
        )
    for ax in (energy, photons):
        ax.set(xlabel=r"Readout duration $t_f$ [ns]", xlim=(durations[0], durations[-1]))
        ax.axvline(T0, lw=0.75, color="0.65", ls=":", zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    snr0 = cases["sin2"]["snr"][-1]
    sn.axhline(snr0, ls=":", lw=0.85, color="0.50", zorder=0)
    sn.set(xlabel=r"Time $t$ [ns]", ylabel=r"$\mathrm{SNR}(t)$",
           xlim=(0, T0), ylim=(0, 1.085 * max(cases[n]["snr"].max() for n in MAIN)))
    for ax in (drive, sn):
        ax.set_xticks(np.linspace(0, T0, 5))
    save(fig, out, "Fig5")


def plot_robustness(deviations, curves, out):
    fig, axes = panels(1, 2, (8, 3.35))
    for ax, param, symbol in zip(axes, ("kappa", "chi"), (r"\kappa", r"\chi")):
        ax.axhline(1, color="0.75", lw=0.7, zorder=0)
        ax.axvline(0, color="0.75", lw=0.7, zorder=0)
        for name in MAIN:
            line(ax, name, deviations, curves[param][name])
        ax.set(
            xlabel=rf"$({symbol}-{symbol}_0)/{symbol}_0$",
            ylabel=r"$\mathrm{SNR}(t_f)/\mathrm{SNR}_0$",
            xlim=(deviations[0], deviations[-1]),
        )
        ax.margins(y=0.11)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xticks(np.linspace(deviations[0], deviations[-1], 5))
    # Place one label per pulse across the two panels.
    for i, name, x, pos in (
        (0, "snr_optimal", -0.137, (0.205, 0.86)),
        (0, "sin2", -0.125, (0.315, 0.16)),
        (1, "optimal", 0.122, (0.35, 0.88)),
    ):
        param = ("kappa", "chi")[i]
        y = np.interp(x, deviations, curves[param][name])
        axes[i].annotate(
            LABEL[name],
            (x, y),
            xytext=pos,
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-", color=COLOR[name], lw=0.8, shrinkB=0),
            color=COLOR[name],
            fontsize=11.5,
            ha="center",
            va="center",
        )
    save(fig, out, "Fig6")


def plot_appendix(cases, durations, scan, out):
    fig, (drive, saving) = panels(1, 2, (7.5, 3.3))
    for name in ("snr_optimal", "cos2"):
        line(drive, name, cases[name]["t"], 1000 * abs(cases[name]["drive"]))
    drive.set(
        xlabel=r"Time $t$ [ns]",
        ylabel=r"$|\varepsilon(t)|$ [$\mu{\rm s}^{-1}$]",
        xlim=(0, T0),
        ylim=(0, 1.16 * 1000 * max(abs(cases["snr_optimal"]["drive"]))),
    )
    for name, frac, loc in (("snr_optimal", 0.28, (0.64, 0.86)), ("cos2", 0.48, (0.25, 0.22))):
        case = cases[name]
        xy = (T0 * frac, np.interp(T0 * frac, case["t"], 1000 * abs(case["drive"])))
        drive.annotate(
            LABEL[name],
            xy,
            xytext=loc,
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-", color=COLOR[name], lw=0.8),
            ha="center",
            va="center",
            color=COLOR[name],
            fontsize=11.5,
        )
    line(saving, "cos2", durations, scan["cos2"]["saving_percent"])
    saving.set(
        xlabel=r"Readout duration $t_f$ [ns]",
        ylabel="Drive cost reduction [%]",
        xlim=(durations[0], durations[-1]),
        ylim=(-0.65, None),
    )
    saving.axvline(T0, lw=0.8, ls=":", color="0.5")
    value = 100 * (1 - cases["snr_optimal"]["cost"] / cases["cos2"]["cost"])
    saving.plot(T0, value, "o", color=COLOR["cos2"], ms=5, clip_on=False)
    saving.annotate(
        f"{value:.3f}%",
        (T0, value),
        xytext=(-6, 25),
        textcoords="offset points",
        color=COLOR["cos2"],
        ha="right",
    )
    save(fig, out, "FigS_falling_cos2")


def read_traces(path, names):
    data = np.genfromtxt(path, delimiter=",", names=True)
    cases = {}
    for name in names:
        cases[name] = dict(t=data["time_ns"], snr=data[name + "_snr"])
        for field in ("drive", "e", "g"):
            key = f"{name}_{field}"
            cases[name][field] = data[key + "_real"] + 1j * data[key + "_imag"]
    return cases


def redraw(which, out):
    """Replot from existing CSVs. Never write to the numerical data files."""
    global T0
    if which in ("all", "4"):
        cases = read_traces(out / "Fig4_endpoint.csv", ("optimal", "sin2"))
        T0 = cases["sin2"]["t"][-1]
        # Rebuild from both quadratures so earlier CSVs work without new columns.
        endpoint_costs(cases)
        plot_endpoint(cases, out)
    if which in ("all", "5", "appendix"):
        cases = read_traces(out / "Fig5_fixed_snr_traces.csv", PULSES)
        T0 = cases["sin2"]["t"][-1]
        table = np.genfromtxt(
            out / "Fig5_duration_scan.csv", names=True, delimiter=",", dtype=None, encoding="utf-8"
        )
        scan = {name: table[table["pulse"] == name] for name in PULSES}
        durations = scan["sin2"]["duration_ns"]
        for name in PULSES:
            np.testing.assert_allclose(scan[name]["duration_ns"], durations)
            j = np.argmin(abs(durations - T0))
            np.testing.assert_allclose(durations[j], T0)
            np.testing.assert_allclose(scan[name]["target_snr"][j], cases[name]["snr"][-1])
            cases[name]["cost"] = scan[name]["cost_ns_inv"][j]
            cases[name]["phase"] = scan[name]["lo_phase_rad"][j]
        if which in ("all", "5"):
            # Reconstruct the signal from the fields even for older trace files.
            homodyne_traces(cases)
            plot_tradeoff(cases, durations, scan, out)
        if which in ("all", "appendix"):
            plot_appendix(cases, durations, scan, out)
    if which in ("all", "6"):
        data = np.genfromtxt(out / "Fig6_robustness.csv", delimiter=",", names=True)
        curves = {p: {n: data[f"{p}_{n}_ratio"] for n in MAIN} for p in ("kappa", "chi")}
        plot_robustness(data["fractional_deviation"], curves, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["all", "4", "5", "6", "appendix"], default="all")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--redraw", action="store_true", help="Use existing CSVs without solving the dynamics"
    )
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--target-snr", type=float, help="Default: calibrated 80 ns rising ramp")
    parser.add_argument(
        "--points", type=int, default=241, help="Number of durations from 10 to 250 ns"
    )
    args = parser.parse_args()
    if not 0 < args.eta <= 1 or args.points < 3:
        parser.error("Require 0 < eta <= 1 and at least three durations.")
    if args.target_snr is not None and not (np.isfinite(args.target_snr) and args.target_snr > 0):
        parser.error("Target SNR must be finite and positive.")
    setup_style()
    if args.redraw:
        if args.target_snr is not None or args.eta != 1 or args.points != 241:
            parser.error("Remove --redraw when changing the simulation parameters.")
        try:
            redraw(args.figure, args.out)
        except FileNotFoundError as err:
            parser.error(f"Missing data: {err.filename}. Run once without --redraw.")
        print("Redrawn from CSV:", args.out)
        return
    if PROJECT is None:
        parser.error(
            "Place this script beside "
            + ", ".join(m + ".py" for m in MODULES)
            + " or use --redraw with the exported CSVs."
        )
    args.out.mkdir(exist_ok=True, parents=True)
    reference = evaluate(T0, args.eta, 4001)
    target_snr = args.target_snr or reference["sin2"]["snr"][-1]
    if args.figure in ("all", "4"):
        endpoint_costs(reference)
        save_traces(args.out / "Fig4_endpoint.csv", reference, ("optimal", "sin2"))
        plot_endpoint(reference, args.out)
        for name in ("optimal", "sin2"):
            print(f"Fig. 4 {name}: SNR={reference[name]['snr'][-1]:.8f}")
        print(
            f"Endpoint saving: {100*(1-reference['optimal']['cost']/reference['sin2']['cost']):.4f}%"
        )
    if args.figure == "4":
        return
    nominal = evaluate(T0, args.eta, 4001, target_snr)
    print(f"Fixed SNR={target_snr:.8f}. Nominal pulses at {T0:g} ns:")
    for name, case in nominal.items():
        print(f"{name:12s} J_E={1000*case['cost']:9.5f} /us   n_peak={case['peak']:.6f}")
    if args.figure in ("all", "5", "appendix"):
        durations = np.unique(np.append(np.linspace(10.0, 250.0, args.points), T0))
        scan = duration_scan(durations, target_snr, args.eta, 1601, nominal, args.out)
        homodyne_traces(nominal)
        save_traces(args.out / "Fig5_fixed_snr_traces.csv", nominal, PULSES)
        if args.figure in ("all", "5"):
            plot_tradeoff(nominal, durations, scan, args.out)
        if args.figure in ("all", "appendix"):
            plot_appendix(nominal, durations, scan, args.out)
    if args.figure in ("all", "6"):
        deviations = np.linspace(-0.2, 0.2, 201)
        curves = robustness(nominal, deviations, args.eta, args.out)
        plot_robustness(deviations, curves, args.out)
    print("Output:", args.out)


if __name__ == "__main__":
    main()
