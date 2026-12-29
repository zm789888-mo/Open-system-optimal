"""Recalculate Figure 9. Run: python Fig9.py

Requires numpy, scipy, matplotlib, and SciencePlots. Time is in microseconds.
The PDF and PNG are written next to this script.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scienceplots
from matplotlib.ticker import FormatStrFormatter
from scipy.integrate import cumulative_trapezoid


def resonator_trajectories(t, duration, kappa, delta, target):
    """Radial displacement and phase-space speed for the three analytic solutions."""
    gamma = kappa / 2.0
    radius_f = abs(target)
    phase = np.exp(1j * delta * (duration - t)) * (target / radius_f)
    energy_norm = radius_f / np.sinh(gamma * duration)
    energy_radius = energy_norm * np.sinh(gamma * t)
    energy_slope = energy_norm * gamma * np.cosh(gamma * t)

    eps_max = radius_f * gamma / (-np.expm1(-gamma * duration))
    time_radius = (eps_max / gamma) * (-np.expm1(-gamma * t))
    time_slope = eps_max * np.exp(-gamma * t)

    ramp = np.sin(0.5 * np.pi * t / duration) ** 2
    ramp_slope = np.pi / (2.0 * duration) * np.sin(np.pi * t / duration)
    return {
        "Minimum energy": (phase * energy_radius, phase * (energy_slope - 1j * delta * energy_radius)),
        "Minimum time": (phase * time_radius, phase * (time_slope - 1j * delta * time_radius)),
        "CD": (target * ramp, target * ramp_slope),
    }


def efficiencies(displacement, length):
    # Stable form of arccos(exp(-d**2/2)), including very small d.
    angle = 2.0 * np.arcsin(np.sqrt(-0.5 * np.expm1(-displacement**2 / 2.0)))
    overlap_loss = -np.expm1(-displacement**2)
    # Use the continuous limits at t=0.
    geometric = np.divide(angle, length, out=np.ones_like(length), where=length > 0)
    trace = np.divide(overlap_loss, 2.0 * length, out=np.zeros_like(length), where=length > 0)
    hilbert_schmidt = np.sqrt(2.0) * trace
    return geometric, trace, hilbert_schmidt


def main():
    duration = 10.0
    kappa = 2.0 * np.pi * 0.010
    delta = 2.0 * np.pi * 0.025
    target = -10.0 * abs(kappa / 2.0 + 1j * delta) / (kappa / 2.0 + 1j * delta)
    t = np.linspace(0.0, duration, 20001)

    plt.style.use(['science', 'no-latex'])
    plt.rcParams.update({
        'font.size': 14, 'axes.labelsize': 14, 'xtick.labelsize': 14,
        'ytick.labelsize': 14, 'legend.fontsize': 14, 'lines.linewidth': 2,
        'mathtext.fontset': 'cm', 'pdf.fonttype': 42, 'savefig.bbox': None,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    ml_ax, speed_ax = axes
    styles = {
        'Minimum energy': ('#0c5da5', '-'),
        'Minimum time': ('#00b945', '--'),
        'CD': ('#ff9500', ':'),
    }
    for name, (alpha, derivative) in resonator_trajectories(t, duration, kappa, delta, target).items():
        displacement = np.abs(alpha - alpha[0])
        speed = np.abs(derivative)
        length = cumulative_trapezoid(speed, t, initial=0.0)
        if name == 'CD':
            # The CD trajectory is a monotone straight line, so its exact length equals d(t).
            np.testing.assert_allclose(length, displacement, atol=3e-8)
            length = displacement.copy()
        np.testing.assert_allclose(alpha[-1], target, atol=1e-12)
        eta_g, eta_ml, eta_mt = efficiencies(displacement, length)
        x = displacement / abs(target)
        color, line = styles[name]
        ml_ax.plot(x, eta_ml, color=color, linestyle=line)
        speed_ax.plot(t / duration, speed, color=color, linestyle=line)
        print(f'{name:15s}  eta_G={eta_g[-1]:.8f}  eta_ML={eta_ml[-1]:.8f}  '
              f'eta_MT={eta_mt[-1]:.8f}  final speed={speed[-1]:.8f} /us')

    ml_ax.set_xlabel(r'$|\alpha(t)-\alpha(0)|/|\alpha(t_f)-\alpha(0)|$')
    ml_ax.set(ylabel=r'$\eta_{\mathrm{ML}}$', ylim=(-0.012, 0.34), yticks=np.arange(0, 0.31, 0.1))
    speed_ax.set(xlabel=r'$t/t_f$', ylabel=r'$|\dot{\alpha}(t)|\ [\mu\mathrm{s}^{-1}]$',
                 ylim=(-0.06, 2.02), yticks=np.arange(0, 2.01, 0.5))
    for ax, label in zip(axes, ('(a)', '(b)')):
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.minorticks_on()
        ax.text(-0.16, 1.045, label, transform=ax.transAxes, ha='left', va='bottom')

    # Keep the original panel height (in inches) on the half-height canvas.
    panel_height = 6 * (0.938 - 0.108) / (2 + 0.54)
    fig.subplots_adjust(left=0.108, right=0.982, bottom=0.216,
                        top=0.216 + panel_height / 3, wspace=0.34)
    output = Path(__file__).resolve().parent
    fig.savefig(output / 'Fig9.pdf')
    fig.savefig(output / 'Fig9.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
