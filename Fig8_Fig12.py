"""Figures 8 and 12 for dispersive readout at one complex excited-state target.

Run python Fig8_Fig12.py to write both PDFs and 300 dpi PNGs next to the script.
Dependencies: NumPy, SciPy, Matplotlib and SciencePlots. Time in ns, rates in rad/ns.
The reference ramp fixes the target phase once at the nominal dispersive shift.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp, simpson

MHZ = 2 * np.pi * 1e-3
T = 80.0  # Minimum-energy and CD durations in ns.


def ramp(t):
    return np.sin(np.pi * t / (2 * T))**2


def minimum_time(radius, kappa, bound):
    """Shortest time from vacuum for a bounded complex envelope."""
    if kappa == 0:
        return radius / bound
    fraction = kappa * radius / (2 * bound)
    if fraction >= 1:
        raise ValueError("The target is not reachable in finite time at this drive bound.")
    return -2 * np.log1p(-fraction) / kappa


def common_target(args, kappa, chi_ref):
    """Set the target once. The phase comes from the nominal real sin^2 ramp."""
    if args.optimal_target is not None:
        return args.optimal_target
    radius = np.sqrt(args.target_photons if args.target_photons is not None else 8.0)
    if args.theta is not None:
        # --theta sets arg epsilon_Time(0) at the reference chi.
        tf = minimum_time(radius, kappa, args.epsilon0)
        return -radius * np.exp(1j * (args.theta - chi_ref * tf))
    t = np.linspace(0., T, 8001)
    alpha = -simpson(np.exp(-(kappa / 2 + 1j * chi_ref) * (T - t)) * ramp(t), x=t)
    return radius * alpha / abs(alpha)


def pulse_set(kappa, chi, target, bound):
    """Prescribe alpha_e(tf)=target. The g branch sees the identical drive."""
    lam_e = kappa / 2 + 1j * chi
    tf_min = minimum_time(abs(target), kappa, bound)
    rate = 1 / T if kappa == 0 else kappa / (-np.expm1(-kappa * T))

    def energy(t):
        return -rate * target * np.exp(-lam_e.conjugate() * (T - t))

    def time(t):
        return -bound * (target / abs(target)) * np.exp(1j * chi * (tf_min - t))

    def cd(t):
        # epsilon = -d(alpha_e)/dt - lam_e*alpha_e, alpha_e=target*ramp.
        dramp = np.pi / (2 * T) * np.sin(np.pi * t / T)
        return -target * (lam_e * ramp(t) + dramp)

    return {"Energy": (energy, T), "Time": (time, tf_min), "CD": (cd, T)}


def kernel(u, kappa, chi):
    """Integrated response K(u) used as an independent check of the ODE."""
    lam_e = kappa / 2 + 1j * chi
    if lam_e == 0:
        return np.zeros_like(u, dtype=complex)
    response = -np.expm1(-lam_e * u) / lam_e
    return response.conjugate() - response


def homodyne(t, z, phi, kappa, eta):
    """Uniform integration with fixed phase(s). Accepts a scalar or phase grid."""
    phase = np.asarray(phi)
    projection = (z.reshape((-1,) + (1,) * phase.ndim) * np.exp(-1j * phase)).real
    snr = np.zeros_like(projection)
    norm = np.sqrt(2 * eta * kappa / t[1:])
    snr[1:] = norm.reshape((-1,) + (1,) * phase.ndim) * abs(projection[1:])
    return snr


def simulate(drive, tf, kappa, chi, eta):
    """Integrate alpha_e, alpha_g, and the complex integrated separation."""
    t = np.linspace(0., tf, 4001)
    lam_e = kappa / 2 + 1j * chi

    def rhs(s, state):
        e, g, _ = state
        u = drive(s)
        return [-lam_e * e - u, -lam_e.conjugate() * g - u, e - g]

    solution = solve_ivp(rhs, (0., tf), [0j, 0j, 0j], t_eval=t,
                         method="DOP853", rtol=2e-12, atol=2e-14)
    if not solution.success:
        raise RuntimeError(solution.message)
    e, g, z = solution.y
    eps = drive(t)
    phi = np.angle(z[-1])
    snr = homodyne(t, z, phi, kappa, eta)
    # The factor 500 includes 1/2 in J_E and the ns^-1 -> us^-1 conversion.
    cost = 500 * cumulative_trapezoid(abs(eps)**2, x=t, initial=0.)
    total = 500 * simpson(abs(eps)**2, x=t)
    np.testing.assert_allclose(cost[-1], total, rtol=2e-7, atol=1e-8)
    np.testing.assert_allclose(z[-1], simpson(kernel(tf - t, kappa, chi) * eps, x=t),
                               rtol=1e-9, atol=1e-9)
    return dict(t=t, e=e, g=g, z=z, phi=phi, eps=eps, cost=cost, J=total, snr=snr)


def compare(chi_mhz, kappa, target, bound, eta):
    chi = chi_mhz * MHZ
    cases = {}
    for name, (drive, tf) in pulse_set(kappa, chi, target, bound).items():
        v = simulate(drive, tf, kappa, chi, eta)
        np.testing.assert_allclose(v["e"][-1], target, rtol=1e-9, atol=1e-10)
        if name == "CD":
            np.testing.assert_allclose(v["e"], target * ramp(v["t"]), rtol=2e-9, atol=2e-10)
        if name == "Time":
            np.testing.assert_allclose(abs(v["eps"]), bound, rtol=1e-10)
        cases[name] = v
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chi-mhz", type=float, nargs="+", default=[-5., -2., -.5],
                   help="Signed chi/(2 pi) values. Use one value per magnitude.")
    p.add_argument("--kappa-mhz", type=float, default=5.)
    p.add_argument("--epsilon0", type=float, default=10 * MHZ,
                   help="Minimum-time drive bound in rad/ns (default 2 pi x 10 MHz).")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--target-photons", type=float, help="Target photon number on e (default 8).")
    group.add_argument("--optimal-target", type=complex,
                       help="Set the common complex target directly, e.g. 2+2j.")
    p.add_argument("--eta", type=float, default=1., help="Homodyne detection efficiency.")
    p.add_argument("--theta", type=float, help="Initial drive phase of the nominal minimum-time pulse in rad.")
    p.add_argument('--save', default=Path(__file__).resolve().with_name('Fig8.pdf'), help='Pulse and energy figure')
    p.add_argument('--save-snr', default=Path(__file__).resolve().with_name('Fig12.pdf'), help='Separate SNR figure')
    args = p.parse_args()
    if not (args.kappa_mhz >= 0 and args.epsilon0 > 0 and 0 <= args.eta <= 1):
        p.error("Require kappa >= 0, epsilon0 > 0 and 0 <= eta <= 1.")
    if args.target_photons is not None and args.target_photons <= 0:
        p.error("The target photon number must be positive.")
    if args.optimal_target is not None and (args.optimal_target == 0 or args.theta is not None):
        p.error("Specify a nonzero --optimal-target without --theta.")
    nominal = next((c for c in args.chi_mhz if np.isclose(abs(c), 5.)), None)
    if nominal is None:
        p.error("Figures 8 and 12(b) require a dispersive shift of magnitude 5 MHz.")
    if len(set(map(abs, args.chi_mhz))) != len(args.chi_mhz):
        p.error("Specify only one signed shift for each magnitude.")
    if Path(args.save).resolve().with_suffix(".png") == Path(args.save_snr).resolve().with_suffix(".png"):
        p.error("Choose different output names for the two figures.")
    kappa = args.kappa_mhz * MHZ
    try:
        target = common_target(args, kappa, nominal * MHZ)
        if not np.isfinite(target) or abs(target) == 0:
            p.error("Choose a finite nonzero target.")
        minimum_time(abs(target), kappa, args.epsilon0)
    except ValueError as exc:
        p.error(str(exc))

    print(f"Reference chi/(2 pi) = {nominal:g} MHz, shared alpha_e(tf) = {target:.10g}")
    print("chi/2pi   pulse       tf [ns]    n_e(tf)    n_g(tf)   J_E [1/us]      SNR   phi/pi mod 1")
    runs = {}
    for shift in args.chi_mhz:
        runs[shift] = compare(shift, kappa, target, args.epsilon0, args.eta)
        for name, v in runs[shift].items():
            print(f"{shift:7g}   {name:7s} {v['t'][-1]:11.6f} {abs(v['e'][-1])**2:10.6f}"
                  f" {abs(v['g'][-1])**2:10.6f} {v['J']:12.6f} {v['snr'][-1]:9.6f}"
                  f" {v['phi']/np.pi % 1:12.6f}")

    import matplotlib.pyplot as plt
    import scienceplots
    plt.style.use(['science','no-latex'])
    from matplotlib.lines import Line2D

    # Both figures use the same simulated records at the nominal shift.
    selected = runs[nominal]
    t = selected["Time"]["t"]
    t_opt = selected["Energy"]["t"]
    drive_exp = abs(selected["Time"]["eps"])
    drive_opt_abs = abs(selected["Energy"]["eps"])
    drive_cd = abs(selected["CD"]["eps"])
    fig_ab, axes_ab = plt.subplots(1, 2, figsize=(7, 3.0))
    for time, drive, color, style, label in [
        (t, drive_exp, 'C1', '--', 'time optimal'),
        (t_opt, drive_opt_abs, 'C0', '-', 'energy optimal'),
        (t_opt, drive_cd, 'C2', ':', 'CD')]:
        normalized_time = time/time[-1]
        # J_E = (1/2) integral |epsilon|^2 dt; ns^-1 -> microsecond^-1.
        energy = 500*cumulative_trapezoid(drive**2, time, initial=0)
        axes_ab[0].plot(normalized_time, drive*1000/(2*np.pi), color=color, linestyle=style, linewidth=2, label=label)
        axes_ab[1].plot(normalized_time, energy, color=color, linestyle=style, linewidth=2, label=label)
    axes_ab[0].set(xlabel=r'$t/t_f$', ylabel=r'$|\varepsilon(t)|/(2\pi)\ [\mathrm{MHz}]$', xlim=(0,1))
    axes_ab[1].set(xlabel=r'$t/t_f$', ylabel=r'$J_E\ [\mu\mathrm{s}^{-1}]$', xlim=(0,1))
    axes_ab[0].legend(fontsize=9)
    for ax, panel in zip(axes_ab, ('a','b')):
        ax.xaxis.label.set_size(15); ax.yaxis.label.set_size(15)
        ax.tick_params(axis='both',labelsize=11); ax.grid(False)
        ax.text(-.1,1.1,f'({panel})',transform=ax.transAxes,fontsize=15,va='top')
    fig_ab.tight_layout()
    fig_ab.savefig(args.save)
    if Path(args.save).suffix.lower() == ".pdf":
        fig_ab.savefig(Path(args.save).with_suffix(".png"), dpi=300)

    heat_case_t = selected["Time"]["t"]
    fig_snr, (ax_snr, ax_heat) = plt.subplots(1, 2, figsize=(7.4, 4.1))
    for i, records in enumerate(runs.values()):
        t, snr = records["Time"]["t"], records["Time"]["snr"]
        t_opt, opt_snr = records["Energy"]["t"], records["Energy"]["snr"]
        cd_snr = records["CD"]["snr"]
        color = f'C{i%10}'
        for time, curve_snr, style in [(t,snr,'--'),(t_opt,opt_snr,'-'),(t_opt,cd_snr,':')]:
            normalized_time = time/time[-1]
            ax_snr.plot(normalized_time[1:],np.where(curve_snr[1:]>0,curve_snr[1:],np.nan),
                        color=color,linestyle=style,linewidth=2)
    ax_snr.set(xlabel=r'$t/t_f$', ylabel='SNR', xlim=(0,1))
    ax_snr.set_yscale('log')
    ax_snr.set_ylim(1e-5,1e1)
    ax_snr.xaxis.label.set_size(15); ax_snr.yaxis.label.set_size(15)
    ax_snr.tick_params(axis='both',labelsize=11); ax_snr.grid(False)
    ax_snr.text(-.1,1.12,'(a)',transform=ax_snr.transAxes,fontsize=15,va='top')
    # Scan fixed LO phases for the exact minimum-time record used in panel (a).
    heat_time = heat_case_t[::8]
    heat_integral = selected["Time"]["z"][::8]
    normalized_angles = np.linspace(-1.,1.,361)
    heat_snr = homodyne(heat_time, heat_integral, np.pi * normalized_angles, kappa, args.eta)
    heat = ax_heat.pcolormesh(normalized_angles,heat_time/heat_case_t[-1],heat_snr,shading='auto',cmap='viridis',rasterized=True)
    ax_heat.set(xlabel=r'$\varphi/\pi$',ylabel=r'$t/t_f$',xlim=(-1,1),ylim=(0,1))
    ax_heat.xaxis.label.set_size(15); ax_heat.yaxis.label.set_size(15)
    ax_heat.tick_params(axis='both',labelsize=11); ax_heat.grid(False)
    ax_heat.text(-.1,1.12,'(b)',transform=ax_heat.transAxes,fontsize=15,va='top')
    colorbar = fig_snr.colorbar(heat,ax=ax_heat,shrink=.85,pad=.03)
    colorbar.set_label('SNR',fontsize=12)
    colorbar.ax.tick_params(labelsize=10)
    color_handles = [Line2D([0],[0],color=f'C{i%10}',lw=2,
                     label=fr'$|\chi|/2\pi={abs(shift):g}$ MHz') for i,shift in enumerate(runs)]
    style_handles = [Line2D([0],[0],color='black',lw=2,ls=style,label=label)
                     for style,label in [('--','time optimal'),('-','energy optimal'),(':','CD')]]
    # fig_snr.legend(handles=color_handles+style_handles,loc='lower center',ncol=3,fontsize=15,frameon=False)
    fig_snr.tight_layout(rect=(0,.19,1,1))
    fig_snr.savefig(args.save_snr)
    if Path(args.save_snr).suffix.lower() == ".pdf":
        fig_snr.savefig(Path(args.save_snr).with_suffix(".png"), dpi=300)
    print(f'Saved SNR figure: {args.save_snr}')
    print(f'Saved figure: {args.save}')


if __name__ == '__main__':
    main()
