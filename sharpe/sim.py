#!/usr/bin/env python3
"""Self-written synthetic simulator for sharpe-climb candidate screening.
Not make.fun code/data. Stylised: 8 assets, regime-switching vol, market
factor, slow drifts, OU deviation from fair value, venue+impact costs.
Baseline is a proxy momentum book (NOT the current head). Overlays:
 A = depth/cost-aware no-trade band (partial adjustment)
 B = EWMA-vol gross scaling with floor (regime de-risk)
"""
import os
import numpy as np

rng = np.random.default_rng(int(os.environ.get("SEED","20261225")))
P, T, WARM, N = int(os.environ.get("PATHS","160")), 672, 168, 8
fee_bps = np.array([4,25,4,4,25,25,25,25], float) + 2.0   # Orca/Raydium + slippage
impact_bps = np.array([2,8,3,5,15,20,18,25], float)       # stylised $10k impact

def gen_path():
    beta = rng.uniform(0.5, 1.6, N); beta[3] = beta[1]      # JITOSOL~SOL
    base_vol = rng.uniform(0.004, 0.014, N)                 # hourly
    drift = rng.normal(0, 0.00035, N) * (rng.random(N) < 0.7)
    regime = 0; rets = np.zeros((T, N)); kappa = np.zeros((T, N))
    dev = np.zeros(N)                                       # OU deviation
    drift_state = drift.copy()
    for t in range(T):
        if rng.random() < 0.01:                             # regime switch ~100h
            regime = rng.integers(0, 3)                     # 0 calm 1 stressed 2 trending
        vol_mult = [0.7, 2.2, 1.1][regime]
        drift_state = 0.995*drift_state + 0.005*drift + rng.normal(0, 0.00002, N)
        mkt = rng.standard_t(5)/np.sqrt(5/3) * 0.006 * vol_mult
        idio = rng.standard_t(5, N)/np.sqrt(5/3) * base_vol * vol_mult
        jump = (rng.random() < (0.02 if regime == 1 else 0.004)) * rng.normal(0, 0.02)
        fair_ret = drift_state*(2.0 if regime == 2 else 0.5) + beta*mkt + jump*beta
        dev_new = 0.97*dev + idio*0.6
        rets[t] = fair_ret + (dev_new - dev)
        dev = dev_new
        depth_mult = 0.4 if regime == 1 else 1.0
        kappa[t] = (fee_bps + impact_bps/depth_mult*rng.lognormal(0, 0.3, N)) / 1e4
    return rets, kappa

def targets(rets):
    """Proxy head: vol-normalised 48h/168h momentum, dollar-neutral, gross 1."""
    logp = np.cumsum(rets, axis=0)
    out = np.zeros((T, N))
    for t in range(T):
        if t < 48: continue
        if t % 24 != 0:            # daily rebalance, hold between (head-like cadence)
            out[t] = out[t-1]; continue
        mom = (logp[t]-logp[t-48]) + 0.5*(logp[t]-logp[max(0,t-168)])
        vol = rets[max(0,t-168):t].std(axis=0) + 1e-6
        sig = mom/vol; sig -= sig.mean()
        g = np.abs(sig).sum()
        if g > 0: out[t] = sig/g
    return out

def run(rets, kappa, tgt, mode, band_k=12.0, cost_mult=1.0):
    w = np.zeros(N); ewma_var = 0.006**2; scale = 1.0; port = []; turn = []; gross = []
    for t in range(WARM, T-1):
        target = tgt[t].copy()
        if mode in ("B", "AB"):
            mkt_ret = rets[t-1].mean()
            ewma_var = 0.97*ewma_var + 0.03*mkt_ret**2
            if t % 24 == 0:        # daily, smoothed scale: avoid churn
                want = np.clip(0.006/np.sqrt(ewma_var), 0.55, 1.0)
                scale = 0.5*scale + 0.5*want
            target = target*scale
        if mode in ("A", "AB"):
            band = np.clip(band_k*kappa[t], 0.01, 0.09)     # wider where trading is dear
            diff = target - w
            move = np.sign(diff)*np.maximum(0, np.abs(diff)-band)
            w_new = w + move
        else:
            w_new = target
        dw = w_new - w
        port.append(w_new @ rets[t+1] - np.abs(dw) @ kappa[t]*cost_mult)
        turn.append(np.abs(dw).sum()); gross.append(np.abs(w_new).sum()); w = w_new
    return np.array(port), np.mean(turn), np.mean(gross)

def sharpe(r): return r.mean()/r.std(ddof=1)*np.sqrt(8760)

paths = [gen_path() for _ in range(P)]
tgts = [targets(r) for r, _ in paths]
for mode in ["base", "A", "B", "AB"]:
    for cm in [1.0, 2.0]:
        rs, ts, gs = [], [], []
        for (rets, kappa), tgt in zip(paths, tgts):
            r, tn, gr = run(rets, kappa, tgt, mode, cost_mult=cm)
            rs.append(r); ts.append(tn); gs.append(gr)
        r = np.concatenate(rs)
        if cm == 1.0: base_r = r if mode == "base" else base_r
        corr = np.corrcoef(r, base_r)[0,1] if cm == 1.0 else float('nan')
        print(f"{mode:4s} costx{cm:.0f} Sharpe={sharpe(r):7.3f} turn/h={np.mean(ts):.4f} "
              f"gross={np.mean(gs):.3f} corr_vs_base={corr:.4f}")
print("\nBand sensitivity (A, costx1):")
for bk in [0, 6, 12, 20, 30]:
    rs, ts = [], []
    for (rets, kappa), tgt in zip(paths, tgts):
        r, tn, _ = run(rets, kappa, tgt, "A", band_k=bk); rs.append(r); ts.append(tn)
    print(f" band_k={bk:2d} Sharpe={sharpe(np.concatenate(rs)):7.3f} turn/h={np.mean(ts):.4f}")
