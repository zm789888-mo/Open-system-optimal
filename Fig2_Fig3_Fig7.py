from pathlib import Path
import argparse
import matplotlib
# matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid, simpson, solve_ivp
import scienceplots
plt.style.use(['science', 'no-latex'])
# Times in microseconds; all rate parameters in inverse microseconds.
parser = argparse.ArgumentParser(description="Generate the single-resonator figures for the QST manuscript.")
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                    help="Output directory (default: beside this script)")
parser.add_argument("--detuning-khz", type=float, default=25.0,
                    help="Signed detuning Delta_r/(2*pi) in kHz (default: 25)")
args = parser.parse_args()
suffix = "" if args.detuning_khz == 25 else f"_{args.detuning_khz:g}kHz"
out = args.out
out.mkdir(exist_ok=True, parents=True)
T = 10.
kappa = 2*np.pi*0.010
delta = 2*np.pi*args.detuning_khz/1000
lam = kappa/2 + 1j*delta
omega = 10.*abs(lam)
target = -omega/lam
a = abs(target)
t = np.linspace(0, T, 10001)
x = t/T
h = np.sin(np.pi*x/2)**2
hdot = np.pi/(2*T)*np.sin(np.pi*x)
phase = np.exp(1j*delta*(T-t))
epsmax = kappa*a/(-2*np.expm1(-kappa*T/2))
rE = a*np.sinh(kappa*t/2)/np.sinh(kappa*T/2)
rT = a*np.expm1(-kappa*t/2)/np.expm1(-kappa*T/2)
rCD = a*h
radial = [rE, rT, rCD]
radial_derivatives = [
    a*kappa/2*np.cosh(kappa*t/2)/np.sinh(kappa*T/2),
    epsmax*np.exp(-kappa*t/2), a*hdot]
eps_E = -kappa*target*np.exp(-np.conj(lam)*(T-t))/(-np.expm1(-kappa*T))
eps_T = -epsmax*(target/a)*phase
eps_CD = omega*(h+hdot/lam)
def propagate(drive):
    sol = solve_ivp(lambda s,y:-lam*y-drive(s), (0,T), [0j], t_eval=t,
                    method="DOP853", rtol=1e-11, atol=1e-13)
    assert sol.success
    return sol.y[0]

hahn = propagate(lambda s: omega*np.sin(np.pi*s/(2*T))**2)
drives = [
    lambda s: -kappa*target*np.exp(-np.conj(lam)*(T-s))/(-np.expm1(-kappa*T)),
    lambda s: -epsmax*(target/a)*np.exp(1j*delta*(T-s)),
    lambda s: omega*(np.sin(np.pi*s/(2*T))**2 + np.pi*np.sin(np.pi*s/T)/(2*T*lam)),
]
for drive_function, analytic in zip(drives,
                         [target/a*rE*phase,target/a*rT*phase,target*h]):
    calc = propagate(drive_function)
    np.testing.assert_allclose(calc,analytic, atol=2e-7,rtol=1e-7)
    assert abs(calc[-1]-target)<2e-7

def costs(Ts):
    e = kappa*a*a/(2*(-np.expm1(-kappa*Ts)))
    sat = .5*Ts*(kappa*a/(-2*np.expm1(-kappa*Ts/2)))**2
    bare = omega**2*3*Ts/16
    cd = bare + .5*omega**2*(np.real(1/lam)+np.pi**2/(8*Ts*abs(lam)**2))
    return [e,sat,cd,bare]
for drive, exact in zip([eps_E,eps_T,eps_CD,omega*h],costs(T)):
    np.testing.assert_allclose(simpson(abs(drive)**2,x=t)/2,exact,rtol=1e-10)
plt.rcParams.update({"axes.labelsize":16,"axes.linewidth":.7,
                     "xtick.direction":"in","ytick.direction":"in",
                     "xtick.top":True,"ytick.right":True,"pdf.fonttype":42})
colors = ["C0","C1","C2","C3"]
lines = ["-","--",":","-."]
def axes():
    f, ax = plt.subplots(1, 2, figsize=(6.8, 3.2), layout="constrained")
    f.get_layout_engine().set(w_pad=4/72, h_pad=4/72, wspace=0.08)
    for a1, label in zip(ax,["(a)","(b)"]):
        a1.text(0, 1.02, label, transform=a1.transAxes, va="bottom", fontsize=16)
        a1.minorticks_on()
        a1.tick_params(which="major",length=3.8,width=.65,labelsize=12)
        a1.tick_params(which="minor",length=2,width=.5)
    return f, ax
def plot(a1, xx, yy, i):
    a1.plot(xx,yy,color=colors[i],linestyle=lines[i],lw=1.85)
def save(f,name):
    f.savefig(out/(name+".pdf"))
    f.savefig(out/(name+".png"),dpi=195)
    plt.close(f)

f,(ax,bx) = axes()
times = np.linspace(1.,30.,501)
c = costs(times)
assert np.all(c[0] <= c[1]) and np.all(c[0] <= c[2])
for i,series in enumerate(c): plot(ax,times,series,i)
ax.set(xlabel=r"$t_f\ [\mu{\rm s}]$",ylabel=r"$J_E\ [\mu{\rm s}^{-1}]$",xlim=(0,31),ylim=(0,None),xticks=[0,10,20,30])
for i,series in enumerate([rE**2,rT**2,rCD**2,abs(hahn)**2]): plot(bx,x,series,i)
bx.set(xlabel=r"$t/t_f$",ylabel=r"$\langle N(t)\rangle$",xlim=(-.035,1.035),ylim=(-4,104),
       xticks=[0,.5,1],yticks=[0,25,50,75,100])
save(f, f"Fig2{suffix}")

f,(ax,bx)=axes()
bounds = np.linspace(.65,10.,58)
inverse = 1/bounds
tmin = -2/kappa*np.log1p(-kappa*a/(2*bounds))
ax.plot(inverse,tmin,"o",color=colors[0],ms=3.9)
ax.set(xlabel=r"$1/\varepsilon_{\max}\ [\mu{\rm s}]$",ylabel=r"$t_f^{\min}\ [\mu{\rm s}]$",
       xlim=(.035,1.60),ylim=(0,22),xticks=[.5,1.,1.5],yticks=[5,10,15,20])
for i,(rad,rdot) in enumerate(zip(radial,radial_derivatives)):
    length=(cumulative_trapezoid(np.hypot(rdot,delta*rad),t,initial=0) if i<2 else rad)
    angle=2*np.arcsin(np.sqrt(-np.expm1(-rad**2/2)/2))
    eta=np.divide(angle,length,out=np.ones_like(rad),where=length>0)
    assert max(eta)<1+1e-9
    plot(bx,rad/a,eta,i)
    print("eta(final)",i,eta[-1])
bx.set(xlabel=r"$|\alpha(t)-\alpha(0)|\,/\,|\alpha(t_f)-\alpha(0)|$",ylabel=r"$\eta_{\rm G}$",
       xlim=(-.035,1.035),ylim=(-.025,1.04),xticks=[0,.5,1.],yticks=np.linspace(0,1,6))
# Keep the long formula within the panel while using the same font style.
bx.xaxis.label.set_fontsize(12)
save(f, f"Fig3{suffix}")

# Phase is undefined where the drive amplitude vanishes.  Unwrap each
# nonzero segment so that the plotted phase remains continuous in time.
f, (ax, bx) = axes()
pulses = [eps_E, eps_T, eps_CD, omega*h]
for i, pulse in enumerate(pulses):
    magnitude = np.abs(pulse)
    plot(bx, x, magnitude/(2*np.pi), i)
    if i < 3:
        valid = magnitude > 1e-12*np.max(magnitude)
        pulse_phase = np.full_like(t, np.nan)
        indices = np.flatnonzero(valid)
        for segment in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if segment.size:
                pulse_phase[segment] = np.unwrap(np.angle(pulse[segment]))/np.pi
        plot(ax, x, pulse_phase, i)
for axis in (ax, bx):
    axis.set(xlabel=r"$t/t_f$", xlim=(0, 1), xticks=np.linspace(0, 1, 6))
ax.set_ylabel(r"$\phi/\pi$")
bx.set_ylabel(r"$|\varepsilon(t)|/(2\pi)\ [{\rm MHz}]$")
bx.set_ylim(bottom=0)
save(f, f"Fig7{suffix}")
print("Omega, target, costs, bare occupation",omega,target,costs(T),abs(hahn[-1])**2)


print("Figures saved to", out.resolve())
