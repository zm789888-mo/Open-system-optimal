"""Compare exponential, minimum-energy, and Hahn counterdiabatic pulses.

The CD correction uses the given formula and chi_z=sigma*chi for sigma=-1.
Hahn amplitude is calibrated as in the existing program for every chi.
Each pulse uses a fixed homodyne phase and uniform integration.
SNR values use the previous convention divided by sqrt(2).
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp, simpson
from coherent_minimum_energy import minimum_energy_solution, real_hahn_target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chi-mhz', type=float, nargs='+', default=[-5., -2., -.5])
    p.add_argument('--kappa-mhz', type=float, default=5.)
    p.add_argument('--epsilon0', type=float, default=2*np.pi*10e-3, help='Constant drive magnitude in ns^-1 (default: epsilon0/(2*pi)=10 MHz)')
    p.add_argument('--target-photons', type=float, default=8.)
    p.add_argument('--optimal-target', type=complex, default=2+2j,
                   help='Fixed sigma=-1 coherent target for 80 ns optimal pulse')
    p.add_argument('--eta', type=float, default=1.)
    p.add_argument('--theta', type=float, default=0.)
    p.add_argument('--save', default=Path(__file__).resolve().with_name('Fig8.pdf'), help='Pulse and energy figure')
    p.add_argument('--save-snr', default=Path(__file__).resolve().with_name('Fig12.pdf'), help='Separate SNR figure')
    args = p.parse_args()
    if args.kappa_mhz < 0 or args.epsilon0 <= 0 or args.target_photons <= 0 or not 0 <= args.eta <= 1:
        p.error('Require nonnegative kappa, positive epsilon0 and photon target, and eta in [0,1]')
    kappa = 2*np.pi*1e-3*args.kappa_mhz
    cases=[]
    for chi_mhz in args.chi_mhz:
        chi = 2*np.pi*1e-3*chi_mhz
        epsilon0 = args.epsilon0
        requested = np.sqrt(args.target_photons)
        if kappa == 0:
            T = requested/epsilon0
        else:
            scaled = requested*kappa/(2*epsilon0)
            if scaled >= 1:
                p.error(f'chi={chi_mhz:g} MHz: resonant steady-state amplitude cannot reach the target in finite time')
            T = -2*np.log1p(-scaled)/kappa
        t = np.linspace(0,T,4001)
        def alpha(time, sigma):
            effective=kappa/2+1j*(sigma+1)*chi
            response=time.astype(complex) if abs(effective)<1e-14 else -np.expm1(-effective*time)/effective
            return -epsilon0*np.exp(1j*(chi*time+args.theta))*response
        plus, minus=alpha(t,1),alpha(t,-1)
        def rhs(time,state):
            drive=epsilon0*np.exp(1j*(chi*time+args.theta))
            return -(kappa/2+1j*chi*np.array([1,-1]))*state-drive
        sol=solve_ivp(rhs,(0,T),[0j,0j],t_eval=t,method='DOP853',rtol=1e-11,atol=1e-13)
        if not sol.success:
            raise RuntimeError(sol.message)
        np.testing.assert_allclose(sol.y,np.vstack([plus,minus]),rtol=2e-8,atol=2e-10)
        np.testing.assert_allclose(abs(minus[-1])**2,args.target_photons,rtol=2e-10)
        integral=cumulative_trapezoid(plus-minus,t,initial=0)
        phi=np.angle(integral[-1])
        snr=np.zeros_like(t)
        snr[1:]=(2/np.sqrt(2))*np.sqrt(args.eta*kappa)*np.abs(np.real(np.exp(-1j*phi)*integral[1:]))/np.sqrt(t[1:])
        optimal_T = 80.
        t_opt = np.linspace(0, optimal_T, 4001)
        optimal_params=(optimal_T,chi,kappa,-1,args.optimal_target,0j)
        drive_opt, minus_opt, fluence_opt=minimum_energy_solution(t_opt,*optimal_params)
        def rhs_opt(time,state):
            drive=minimum_energy_solution(time,*optimal_params)[0]
            return -(kappa/2+1j*chi)*state-drive
        opt_sol=solve_ivp(rhs_opt,(0,optimal_T),[0j],t_eval=t_opt,method='DOP853',rtol=1e-11,atol=1e-13)
        if not opt_sol.success:
            raise RuntimeError(opt_sol.message)
        plus_opt=opt_sol.y[0]
        np.testing.assert_allclose(minus_opt[-1],args.optimal_target,rtol=2e-10,atol=2e-10)
        opt_integral=cumulative_trapezoid(plus_opt-minus_opt,t_opt,initial=0)
        opt_phi=np.angle(opt_integral[-1])
        opt_snr=np.zeros_like(t_opt)
        opt_snr[1:]=(2/np.sqrt(2))*np.sqrt(args.eta*kappa)*np.abs(np.real(np.exp(-1j*opt_phi)*opt_integral[1:]))/np.sqrt(t_opt[1:])
        # Real 80 ns Hahn envelope, calibrated using the existing reference.
        _, hahn_amp = real_hahn_target(80., chi, kappa, -1, 2+2j, 0j)
        chi_z = -chi  # CD branch is sigma=-1.
        denominator = chi_z - 1j*kappa/2
        if abs(denominator) < 1e-14:
            p.error('CD denominator vanishes; choose nonzero chi or kappa')
        def hahn(time):
            return hahn_amp*np.sin(np.pi*time/(2*optimal_T))**2
        def hahn_derivative(time):
            return hahn_amp*np.pi/(2*optimal_T)*np.sin(np.pi*time/optimal_T)
        def cd_pulse(time):
            return hahn(time) - 1j*hahn_derivative(time)/denominator
        def rhs_cd(time, state):
            return -(kappa/2+1j*chi*np.array([1,-1]))*state-cd_pulse(time)
        cd_sol = solve_ivp(rhs_cd,(0,optimal_T),[0j,0j],t_eval=t_opt,
                           method='DOP853',rtol=1e-11,atol=1e-13)
        if not cd_sol.success:
            raise RuntimeError(cd_sol.message)
        plus_cd, minus_cd = cd_sol.y
        lam_selected = kappa/2 + 1j*chi_z
        # For this sign convention CD makes the selected state track its instantaneous steady state.
        np.testing.assert_allclose(minus_cd, -hahn(t_opt)/lam_selected, rtol=3e-8, atol=3e-10)
        cd_integral = cumulative_trapezoid(plus_cd-minus_cd,t_opt,initial=0)
        cd_phi = np.angle(cd_integral[-1])
        cd_snr = np.zeros_like(t_opt)
        cd_snr[1:] = (2/np.sqrt(2))*np.sqrt(args.eta*kappa)*np.abs(np.real(np.exp(-1j*cd_phi)*cd_integral[1:]))/np.sqrt(t_opt[1:])
        cd_drive = cd_pulse(t_opt)
        cd_fluence = simpson(abs(cd_drive)**2, x=t_opt)
        cases.append((chi_mhz, t, snr, t_opt, opt_snr, cd_snr,
                      abs(np.full_like(t,epsilon0)), abs(drive_opt), abs(cd_drive),
                      abs(minus)**2, abs(minus_opt)**2, abs(minus_cd)**2, integral))
        print(f'  CD: Hahn peak={hahn_amp:.9g} ns^-1, N_minus(T)={abs(minus_cd[-1])**2:.9g}, '
              f'N_peak={np.max(abs(minus_cd)**2):.9g}, SNR={cd_snr[-1]:.9g}, '
              f'fluence={cd_fluence:.9g}, LO={np.degrees(cd_phi):.5g} deg')
        fluence_exp=epsilon0**2*T
        print(f'chi/2pi={chi_mhz:g} MHz: exp T={T:.9g} ns, exp target={minus[-1]:.9g}; '
              f'exp epsilon0={epsilon0:.9g} ns^-1, SNR={snr[-1]:.9g}, fluence={fluence_exp:.9g}; '
              f'optimal T={optimal_T:g} ns, target={args.optimal_target:.9g}, SNR={opt_snr[-1]:.9g}, fluence={fluence_opt:.9g}; '
              f'LO phases: exp={np.degrees(phi):.5g}, optimal={np.degrees(opt_phi):.5g} deg')

    import matplotlib.pyplot as plt
    import scienceplots
    plt.style.use(['science','no-latex'])
    from matplotlib.lines import Line2D
    matching = [case for case in cases if np.isclose(abs(case[0]), 5.)]
    if not matching:
        p.error('The pulse and energy figure requires a chi magnitude of 5 MHz')
    (chi_mhz,t,snr,t_opt,opt_snr,cd_snr,drive_exp,drive_opt_abs,drive_cd,
     photons_exp,photons_opt,photons_cd,exp_integral) = matching[0]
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

    heat_case_t = matching[0][1]
    fig_snr, (ax_snr, ax_heat) = plt.subplots(1, 2, figsize=(7.4, 4.1))
    for i, (chi_mhz,t,snr,t_opt,opt_snr,cd_snr,*_) in enumerate(cases):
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
    # A single fixed LO angle is applied to the whole record at each pixel.
    # The same sigma=-1 exp-pulse trajectory and uniform-integration noise
    # convention are used as for the 5 MHz exp curve in panel (a).
    heat_time = heat_case_t[::8]
    heat_integral = exp_integral[::8]
    normalized_angles = np.linspace(-1.,1.,361)
    projection = np.real(heat_integral[:,None]*np.exp(-1j*np.pi*normalized_angles)[None,:])
    heat_snr = np.zeros_like(projection)
    heat_snr[1:] = (2/np.sqrt(2))*np.sqrt(args.eta*kappa)*np.abs(projection[1:])/np.sqrt(heat_time[1:,None])
    heat = ax_heat.pcolormesh(normalized_angles,heat_time/heat_case_t[-1],heat_snr,shading='auto',cmap='viridis',rasterized=True)
    ax_heat.set(xlabel=r'$\varphi/\pi$',ylabel=r'$t/t_f$',xlim=(-1,1),ylim=(0,1))
    ax_heat.xaxis.label.set_size(15); ax_heat.yaxis.label.set_size(15)
    ax_heat.tick_params(axis='both',labelsize=11); ax_heat.grid(False)
    ax_heat.text(-.1,1.12,'(b)',transform=ax_heat.transAxes,fontsize=15,va='top')
    colorbar = fig_snr.colorbar(heat,ax=ax_heat,shrink=.85,pad=.03)
    colorbar.set_label('SNR',fontsize=12)
    colorbar.ax.tick_params(labelsize=10)
    color_handles = [Line2D([0],[0],color=f'C{i%10}',lw=2,
                     label=fr'$|\chi|/2\pi={abs(case[0]):g}$ MHz') for i,case in enumerate(cases)]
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
