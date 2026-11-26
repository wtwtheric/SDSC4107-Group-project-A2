"""PPT-ready A2 figures, generated exclusively from frozen experiment outputs.

From the A2 repository root:
    python scripts/a2/make_ppt_figures_a2.py

Optional raw archives (not stored in Git):
    python scripts/a2/make_ppt_figures_a2.py --e2-dir /path/to/evaluation_1000000 \
        --e3-dir /path/to/independent_evaluation

No simulation, training, changes to canonical figures, or checkpoint mutation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, TEAL, ORANGE, NAVY, GRAY = "#4472A9", "#208F88", "#C76D39", "#19344D", "#6B7785"
SEEDS = tuple(range(5))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.labelsize": 16,
    "axes.titlesize": 18, "axes.titleweight": "bold", "axes.labelcolor": NAVY,
    "axes.edgecolor": "#AAB7C4", "axes.spines.top": False,
    "axes.spines.right": False, "xtick.labelsize": 14, "ytick.labelsize": 14,
    "legend.fontsize": 14, "text.color": NAVY, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.grid": True, "grid.alpha": .18, "grid.color": "#8B9BAC",
    "axes.axisbelow": True, "svg.fonttype": "none",
})


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def save(fig, out: Path, name: str):
    for ext in ("png", "svg"):
        p = out / f"{name}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=.16)
        print(f"saved {p}")
    plt.close(fig)


def summarize_e2(repo: Path, out: Path):
    metrics = [read_json(repo / f"backups/e2/{s}/evaluation_1000000/metrics.json")["metrics"] for s in SEEDS]
    values = np.array([[m["cvar05_other"], m["cvar99_other"], m["cvar05_own"], m["cvar99_own"]] for m in metrics])
    mean, sd = values.mean(0), values.std(0, ddof=1)
    fig, ax = plt.subplots(figsize=(9.2, 4.9), layout="constrained")
    x = np.arange(2); w = .32
    for offset, sl, color, label in [(-w/2, slice(0, 2), BLUE, r"$\pi_{50}$"), (w/2, slice(2, 4), TEAL, r"$\pi_{99}$")]:
        bars = ax.bar(x+offset, mean[sl], w, yerr=sd[sl], capsize=4, color=color, label=label, zorder=3)
        ax.bar_label(bars, [f"{v:.3f}" for v in mean[sl]], padding=10, fontsize=15, fontweight="bold")
    ax.set_xticks(x, ["CVaR 50%", "CVaR 99%"]); ax.set_ylabel("CVaR of excess loss (L − q)")
    ax.set_ylim(0, max(mean+sd)*1.27); ax.legend(loc="upper left", frameon=False, ncol=2)
    ax.set_title("E2 Core: Risk preference trade-off", loc="left")
    ax.text(.98,.98,"5 seeds | mean ± sample SD",transform=ax.transAxes,ha="right",va="top",fontsize=12,color=GRAY)
    ax.grid(axis="x", visible=False)
    save(fig,out,"ppt_e2_core")


def summarize_e2cs(repo: Path, out: Path):
    # Only seeds 1–4 retain full original grids in the BN diagnostic reports.
    # Seed 0 retains peak summaries only; do not fabricate its missing curve.
    curves = {"0.95": [], "0.99": []}
    ref_spot = None
    for seed in range(1, 5):
        d = read_json(repo / f"backups/e2cs_seeds1_4/bn_recalibration/seed_{seed}/bn_recalibration_report.json")
        for alpha in curves:
            original = d["policies"][alpha]["surface_original"]
            spot = np.asarray(original["spot_grid"], float)
            variance = np.asarray(original["variance_grid"], float)
            grid = np.asarray(original["stock_surface"], float)
            if grid.shape != (len(spot),len(variance)):
                raise ValueError("Unexpected stock surface shape")
            if ref_spot is None:
                ref_spot = spot
            if not np.allclose(ref_spot,spot):
                raise ValueError("Different spot grids")
            i = int(np.argmin(np.abs(variance-.03)))
            if not np.isclose(variance[i], .03):
                raise ValueError("Archived grid has no V=.03 slice")
            curves[alpha].append(grid[:,i])
    # Rebuild the paper's risk-neutral model hedge on the same one-dimensional
    # state slice. This uses only deterministic quadrature, not a policy run.
    def cf_terms(u, maturity, strike):
        u=np.asarray(u,dtype=np.complex128); kappa=1.;theta=.04;sigma=2.;rho=-.7
        root=np.sqrt((rho*sigma*1j*u-kappa)**2+sigma**2*(u**2+1j*u))
        num=kappa-rho*sigma*1j*u-root; den=kappa-rho*sigma*1j*u+root
        g=num/den; decay=np.exp(-root*maturity)
        d=(num/sigma**2)*(1-decay)/(1-g*decay)
        c=(kappa*theta/sigma**2)*(num*maturity-2*np.log((1-g*decay)/(1-g)))
        return c,d
    def call_price(spot,variance,maturity,strike,n=1024):
        spot=np.asarray(spot,float); variance=np.broadcast_to(np.asarray(variance,float),spot.shape)
        nodes,weights=np.polynomial.legendre.leggauss(n); theta_max=np.pi/2-1e-6
        ang=.5*theta_max*(nodes+1); w=.5*theta_max*weights; u=np.tan(ang)
        jac=(1+u*u)/(u*u+.25)*w; c,d=cf_terms(u-.5j,maturity,strike)
        cf=np.exp(c[None,:]+d[None,:]*variance.reshape(-1,1))
        integral=np.real(np.exp(-1j*np.outer(np.log(strike/spot),u))*cf)@jac
        return spot-np.sqrt(spot*strike)/np.pi*integral
    tau=(30-15)/365; hs=.05
    model=((call_price(ref_spot+hs,.03,tau,100)-call_price(ref_spot-hs,.03,tau,100))
           -(call_price(ref_spot+hs,.03,tau,101)-call_price(ref_spot-hs,.03,tau,101)))/(2*hs)

    fig, (pay_ax,ax) = plt.subplots(1,2,figsize=(11.2,4.9),layout="constrained",
                                   gridspec_kw={"width_ratios":[1,3.15]})
    terminal=np.linspace(98.5,102.5,401)
    payoff=(np.maximum(terminal-100,0)-np.maximum(terminal-101,0))
    pay_ax.plot(terminal,payoff,color=NAVY,lw=3)
    pay_ax.axvline(100,color=GRAY,ls="--",lw=1.5);pay_ax.axvline(101,color=GRAY,ls="--",lw=1.5)
    pay_ax.text(100,.08,"K₁",ha="center",fontsize=13);pay_ax.text(101,.08,"K₂",ha="center",fontsize=13)
    pay_ax.set_xlabel("Terminal spot");pay_ax.set_ylabel("Payoff");pay_ax.set_title("Call spread",loc="left")
    pay_ax.set_ylim(-.04,1.12);pay_ax.grid(axis="x",visible=False)
    ax.plot(ref_spot,model,color=ORANGE,lw=3,ls="--",label="Model hedge")
    for alpha, color in [("0.95",BLUE),("0.99",TEAL)]:
        ys = np.stack(curves[alpha]); mean,sd=ys.mean(0),ys.std(0,ddof=1)
        ax.plot(ref_spot,mean,color=color,lw=3,label=f"CVaR {int(float(alpha)*100)}% policy")
        ax.fill_between(ref_spot,mean-sd,mean+sd,color=color,alpha=.15,linewidth=0)
    ax.set_xlabel("Underlying spot price S"); ax.set_ylabel("Stock hedge position")
    ax.set_title("Stock hedge at day 15",loc="left")
    ax.legend(loc="upper right",frameon=False)
    ax.text(.01,.01,"V = 0.03 | original checkpoints, seeds 1–4 | mean ± sample SD",transform=ax.transAxes,ha="left",va="bottom",fontsize=10,color=GRAY, bbox={"facecolor":"white","edgecolor":"none","alpha":.9})
    save(fig,out,"ppt_e2_call_spread")


def summarize_e3(repo: Path, out: Path):
    d=read_json(repo/"reports/e3/e3_multiseed_summary.json"); a=d["aggregates"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout="constrained",gridspec_kw={"width_ratios":[1.1,1]})
    ax=axes[0]; x=np.arange(2); w=.34
    rec=[a["recurrent_price"]["mean"],d["paper_reference"]["recurrent_price"]]
    simple=[a["simpler_price"]["mean"],d["paper_reference"]["simpler_price"]]
    for vals,off,color,label in [(rec,-w/2,BLUE,"Recurrent"),(simple,w/2,ORANGE,"Simpler")]:
        bars=ax.bar(x+off,vals,w,color=color,label=label);ax.bar_label(bars,fmt="%.2f",padding=4,fontsize=14,fontweight="bold")
    ax.set_xticks(x,["Our result\n(5 seeds)", "Paper"]);ax.set_ylim(0,8.5);ax.set_ylabel("Indifference price")
    ax.legend(frameon=False,loc="upper left",ncols=2,fontsize=12);ax.set_title("Price comparison",loc="left")
    ax.grid(axis="x",visible=False)
    ax=axes[1]; vals=[a["raw_mean_loss_gap"]["mean"],a["transaction_cost_gap"]["mean"]]
    bars=ax.barh(["Mean raw loss", "Trading cost"],vals,color=[NAVY,TEAL],height=.48)
    ax.bar_label(bars,fmt="%.4f",padding=5,fontsize=15,fontweight="bold")
    ax.invert_yaxis();ax.set_xlim(0,.107);ax.set_xlabel("Simpler − recurrent");ax.set_title("Why recurrent helps",loc="left");ax.grid(axis="y",visible=False)
    save(fig,out,"ppt_e3_summary")


def e3_distribution(repo: Path, out: Path, raw_dir: Path | None = None):
    """Prefer raw losses; otherwise enlarge the archived canonical histogram."""
    if raw_dir is not None and (raw_dir/"pnl.npz").is_file() and (raw_dir/"evaluation.json").is_file():
        raw_e3(raw_dir,out,name="ppt_e3_distribution")
        return
    candidates=[repo/"figures/fig05_e3.png",
                repo/"backups/e3/0/independent_evaluation_diagonostics/fig_05_e3.png"]
    source=next((p for p in candidates if p.is_file()),None)
    if source is None:
        raise FileNotFoundError("E3 needs raw pnl.npz or an archived Figure 5 PNG")
    image=plt.imread(source); h,w=image.shape[:2]
    # The lower quarter is the small table. Cropping it makes the distribution
    # occupy the full slide area while preserving the actual saved histogram.
    crop=image[:int(h*.755),int(w*.025):int(w*.992)]
    fig,ax=plt.subplots(figsize=(10.8,5.15),layout="constrained")
    ax.imshow(crop);ax.axis("off")
    save(fig,out,"ppt_e3_distribution")


def combined_e4(repo: Path, out: Path):
    with (repo/"reports/e4/e4_price_increments.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(9.2,5.1),layout="constrained")
    slopes={}; ref_eps=None
    for exp,name,color,marker in [("e4bs","Black–Scholes",BLUE,"o"),("e4h","Heston",TEAL,"s")]:
        grids=[]
        for seed in SEEDS:
            sel=sorted((r for r in rows if r["experiment"]==exp and int(r["seed"])==seed),key=lambda r:float(r["epsilon"]))
            if len(sel)!=5: raise ValueError(f"Expected five costs per seed: {exp}/{seed}")
            eps=np.array([float(r["epsilon"]) for r in sel]); inc=np.array([float(r["price_increment"]) for r in sel])
            if np.any(inc<=0) or np.any(eps<=0) or np.any(np.diff(eps)<=0):raise ValueError("Invalid E4 grid")
            if ref_eps is None:ref_eps=eps
            if not np.allclose(ref_eps,eps,rtol=0,atol=1e-12):raise ValueError("Different E4 epsilon grids")
            grids.append(inc)
        x=np.log(ref_eps/ref_eps[0]); y=np.log(np.stack(grids)); y-=y[:,[0]]
        b=np.array([np.polyfit(x,yy,1)[0] for yy in y]); slopes[exp]=(b.mean(),b.std(ddof=1))
        mean=y.mean(0)
        ax.plot(x,mean,marker=marker,ms=7,lw=2.8,color=color,label=f"{name}: {b.mean():.3f} ± {b.std(ddof=1):.3f}")
    ax.plot(x,(2/3)*x,ls="--",lw=2.8,color=GRAY,label="Theory: 2/3 ≈ 0.667")
    ax.set_xlabel(r"$\log(\varepsilon/\varepsilon_{\min})$")
    ax.set_ylabel(r"$\log[\Delta p(\varepsilon)/\Delta p(\varepsilon_{\min})]$")
    ax.set_title("E4: Transaction-cost scaling",loc="left")
    ax.legend(frameon=False,loc="upper left",fontsize=13)
    ax.text(.98,.025,"5 seeds; normalized at smallest cost; slopes fitted per seed",transform=ax.transAxes,ha="right",va="bottom",fontsize=11,color=GRAY)
    save(fig,out,"ppt_e4_combined")
    print("E4 per-seed slopes (mean, sample SD):",slopes)


def hist(a,b,labels,xlabel,title,out,name,colors=(BLUE,TEAL)):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=1 or a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Expected finite paired 1D loss arrays")
    lo,hi=np.quantile(np.concatenate([a,b]),[.001,.999]); edges=np.linspace(lo,hi,101)
    if hi<=lo:raise ValueError("Degenerate histogram range")
    fig,ax=plt.subplots(figsize=(9.2,4.9),layout="constrained")
    for values,color,label in zip((a,b),colors,labels):
        ax.hist(values,bins=edges,histtype="step",lw=2.8,color=color,label=label)
    ax.set_xlabel(xlabel);ax.set_ylabel("Number of OOS paths")
    ax.axvline(0,color=GRAY,ls="--",lw=1);ax.set_title(title,loc="left");ax.legend(frameon=False)
    ax.text(.98,.025,"Display range: 0.1–99.9 percentiles",transform=ax.transAxes,ha="right",fontsize=11,color=GRAY)
    save(fig,out,name)


def raw_e2(directory: Path, out: Path):
    d=read_json(directory/"metrics.json"); m=d.get("metrics",d)
    with np.load(directory/"pnl.npz",allow_pickle=False) as p:
        l50,l99=p["terminal_loss_alpha50"],p["terminal_loss_alpha99"]
    labels=("CVaR 50% policy","CVaR 99% policy")
    hist(m["q"]-l50,m["q"]-l99,labels,"Hedging error at common price q − L","E2: Common risk-neutral premium",out,"ppt_fig07_e2_common_q")
    hist(m["price_alpha50"]-l50,m["price_alpha99"]-l99,labels,"Hedging error at own premium pα − L","E2: Own risk-adjusted premium",out,"ppt_fig06_e2_own_price")


def raw_e3(directory: Path,out: Path,name: str="ppt_fig05_e3"):
    m=read_json(directory/"evaluation.json")["metrics"]
    with np.load(directory/"pnl.npz",allow_pickle=False) as p:
        rec,simple=p["terminal_loss"],p["terminal_loss_simpler"]
    hist(m["recurrent"]["indifference_price"]-rec,m["simpler"]["indifference_price"]-simple,("Recurrent","Simpler"),"Terminal hedging error p₀ − L","E3: Hedging errors at own prices",out,name,(BLUE,ORANGE))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--output",type=Path,default=None)
    p.add_argument("--e2-dir",type=Path,default=None,help="Optional saved metrics.json + pnl.npz")
    p.add_argument("--e3-dir",type=Path,default=None,help="Optional saved evaluation.json + pnl.npz")
    args=p.parse_args();repo=args.repo.resolve();out=args.output or repo/"figures/ppt";out.mkdir(parents=True,exist_ok=True)
    summarize_e2(repo,out);summarize_e2cs(repo,out);summarize_e3(repo,out);e3_distribution(repo,out,args.e3_dir);combined_e4(repo,out)
    if args.e2_dir:raw_e2(args.e2_dir,out)
    if args.e3_dir:raw_e3(args.e3_dir,out)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
