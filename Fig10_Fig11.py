"""Compare minimum-energy trajectories and homodyne SNR for several chi values.

Each chi uses its own pulse optimized to reach one shared target for sigma=+1.
SNR uses the same uniformly integrated, white-noise homodyne model as
homodyne_snr.py, with a fixed LO phase optimized at the final time per pulse.
SNR values use the previous convention divided by sqrt(2).
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from coherent_minimum_energy import minimum_energy_solution, real_hahn_target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chi-mhz', type=float, nargs='+', default=[-5., -2., -0.5],
                   help='Signed chi/(2*pi) values in MHz')
    p.add_argument('--kappa-mhz', type=float, default=5., help='kappa/(2*pi), MHz')
    p.add_argument('--duration-ns', type=float, default=80.)
    p.add_argument('--eta', type=float, default=1.)
    p.add_argument('--variation', type=float, default=0.2, help='Relative chi or kappa variation')
    p.add_argument('--sweep-points', type=int, default=101, help='Odd number of perturbation points')
    p.add_argument('--reference-target', type=complex, default=2+2j,
                   help='Reference target for the original real Hahn calibration')
    p.add_argument('--reference-chi-mhz', type=float, default=-5.,
                   help='chi/(2*pi) for the original shared target calibration')
    p.add_argument('--save', default=Path(__file__).resolve().with_name('Fig10.pdf'), help='Nominal comparison figure')
    p.add_argument('--save-variation', default=Path(__file__).resolve().with_name('Fig11.pdf'), help='Perturbation figure')
    args = p.parse_args()
    if (args.duration_ns <= 0 or args.kappa_mhz < 0 or not 0 <= args.eta <= 1
            or not 0 <= args.variation < 1 or args.sweep_points < 3 or args.sweep_points % 2 == 0):
        p.error('Require positive duration, nonnegative kappa, eta in [0,1], variation in [0,1), and odd sweep-points >= 3')
    T = args.duration_ns
    kappa = 2*np.pi*1e-3*args.kappa_mhz
    chi_reference = 2*np.pi*1e-3*args.reference_chi_mhz
    target, _ = real_hahn_target(T, chi_reference, kappa, 1, args.reference_target, 0j)
    t = np.linspace(0, T, 4001)
    cases = []
    deviations = np.linspace(-args.variation, args.variation, args.sweep_points)
    dt = t[1] - t[0]
    mids = (t[:-1] + t[1:]) / 2

    def perturbation_envelope(params, chi, phi, varying, nominal_snr):
        """Propagate both states with the nominal pulse and LO held fixed."""
        chis = chi*(1+deviations) if varying == 'chi' else np.full_like(deviations, chi)
        kappas = kappa*(1+deviations) if varying == 'kappa' else np.full_like(deviations, kappa)
        lam = kappas[None, :]/2 + 1j*np.array([[1], [-1]])*chis[None, :]
        step = np.exp(-lam*dt)
        response = np.full_like(lam, dt)
        np.divide(-np.expm1(-lam*dt), lam, out=response, where=abs(lam)>1e-14)
        drive = minimum_energy_solution(mids, *params)[0]
        state = np.zeros_like(lam)
        integrated = np.zeros(len(deviations), dtype=complex)
        old_diff = np.zeros(len(deviations), dtype=complex)
        lower = np.zeros(len(t))
        upper = np.zeros(len(t))
        midpoint = len(deviations)//2
        calculated_nominal = np.zeros(len(t))
        factors = (2/np.sqrt(2))*np.sqrt(args.eta*kappas)
        rotation = np.exp(-1j*phi)
        for i, value in enumerate(drive):
            state = step*state - response*value
            new_diff = state[0]-state[1]
            integrated += (old_diff+new_diff)*dt/2
            old_diff = new_diff
            snrs = factors*np.abs(np.real(rotation*integrated))/np.sqrt(t[i+1])
            lower[i+1], upper[i+1] = snrs.min(), snrs.max()
            calculated_nominal[i+1] = snrs[midpoint]
        np.testing.assert_allclose(calculated_nominal, nominal_snr, rtol=2e-5, atol=2e-8)
        return lower, upper
    for chi_mhz in args.chi_mhz:
        chi = 2*np.pi*1e-3*chi_mhz
        params = (T, chi, kappa, 1, target, 0j)
        _, alpha_plus, energy = minimum_energy_solution(t, *params)

        def rhs(time, state):
            drive = minimum_energy_solution(time, *params)[0]
            return -(kappa/2 - 1j*chi)*state - drive

        sol = solve_ivp(rhs, (0, T), [0j], t_eval=t, method='DOP853',
                        rtol=1e-11, atol=1e-13)
        if not sol.success:
            raise RuntimeError(sol.message)
        alpha_minus = sol.y[0]
        np.testing.assert_allclose(alpha_plus[-1], target, rtol=2e-10, atol=2e-10)
        integrated_difference = cumulative_trapezoid(alpha_plus-alpha_minus, t, initial=0)
        phi = np.angle(integrated_difference[-1])
        mean_difference = (2/np.sqrt(2))*np.sqrt(args.eta*kappa)*np.real(
            np.exp(-1j*phi)*integrated_difference)
        snr = np.zeros_like(t)
        snr[1:] = np.abs(mean_difference[1:])/np.sqrt(t[1:])
        bands = {varying: perturbation_envelope(params, chi, phi, varying, snr)
                 for varying in ('chi', 'kappa')}
        cases.append((chi_mhz, alpha_plus, snr, bands))
        print('  Final chi band:', *(f'{v[-1]:.6g}' for v in bands['chi']),
              '; kappa band:', *(f'{v[-1]:.6g}' for v in bands['kappa']))
        print(f'chi/2pi={chi_mhz:g} MHz: target={alpha_plus[-1]:.9g}; '
              f'alpha_minus(T)={alpha_minus[-1]:.9g}; '
              f'LO={np.degrees(phi):.6g} deg; SNR(T)={snr[-1]:.9g}; '
              f'fluence={energy:.9g} ns^-1')

    import matplotlib.pyplot as plt
    import scienceplots
    plt.style.use(['science', 'no-latex'])
    fig_nominal, axes_nominal = plt.subplots(1, 2, figsize=(7, 3.0))
    fig_variation, axes_variation = plt.subplots(1, 2, figsize=(7, 3.0))
    for index, (chi_mhz, alpha_plus, snr, bands) in enumerate(cases):
        color = {5.: 'C0', 2.: 'C1', 0.5: 'C2'}.get(chi_mhz, f'C{index%10}')
        linestyle = {-5.: '-', -2.: '--', -0.5: '-.'}.get(chi_mhz, '-')
        label = fr'$\chi/2\pi={chi_mhz:g}\,\mathrm{{MHz}}$'
        axes_nominal[0].plot(alpha_plus.real, alpha_plus.imag, color=color,
                             linestyle=linestyle, linewidth=2, label=label)
        axes_nominal[1].plot(t[1:], np.where(snr[1:] > 0, snr[1:], np.nan),
                             color=color, linestyle=linestyle, linewidth=2, label=label)
        for ax, varying in zip(axes_variation, ('kappa', 'chi')):
            lower, upper = bands[varying]
            ax.fill_between(t[1:], np.where(lower[1:] > 0, lower[1:], np.nan),
                            np.where(upper[1:] > 0, upper[1:], np.nan),
                            color=color, alpha=0.16, linewidth=0)
            ax.plot(t[1:], np.where(snr[1:] > 0, snr[1:], np.nan),
                    color=color, linestyle=linestyle, linewidth=2, label=label)
    axes_nominal[0].scatter([0, target.real], [0, target.imag], color='black', marker='x', s=28, zorder=5)
    axes_nominal[0].set(xlabel='I', ylabel='Q', aspect='equal')
    axes_nominal[1].set(xlabel='Readout time [ns]', ylabel='SNR')
    for ax, title in zip(axes_variation, (r'$\kappa$ variation', r'$\chi$ variation')):
        ax.set(xlabel='Readout time [ns]', ylabel='SNR', title=title)
    for ax in (axes_nominal[1], *axes_variation):
        ax.set_yscale('log')
        if T > 10:
            ax.set_xlim(10, T)
            visible = t >= 10
            values = np.concatenate([band[visible] for _, _, _, bands in cases
                                     for varying in ('chi', 'kappa') for band in bands[varying]])
            values = values[np.isfinite(values) & (values > 0)]
            if values.size:
                ax.set_ylim(values.min()/1.3, values.max()*1.3)
    for ax in (*axes_nominal, *axes_variation):
        ax.xaxis.label.set_size(16)
        ax.yaxis.label.set_size(16)
        ax.tick_params(axis='both', labelsize=12)
        # ax.set_box_aspect(1)
        ax.grid(False)
    for axes in (axes_nominal, axes_variation):
        for ax, panel in zip(axes, ('a', 'b')):
            ax.text(-0.1, 1.10, f'({panel})', transform=ax.transAxes, fontsize=16, va='top')
    fig_nominal.tight_layout()
    fig_nominal.savefig(args.save)
    if Path(args.save).suffix.lower() == ".pdf":
        fig_nominal.savefig(Path(args.save).with_suffix(".png"), dpi=300)
    fig_variation.tight_layout()
    fig_variation.savefig(args.save_variation)
    if Path(args.save_variation).suffix.lower() == ".pdf":
        fig_variation.savefig(Path(args.save_variation).with_suffix(".png"), dpi=300)
    print(f'Saved nominal figure: {args.save}')
    print(f'Saved perturbation figure: {args.save_variation}')


if __name__ == '__main__':
    main()
