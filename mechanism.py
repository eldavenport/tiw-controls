"""
mechanism.py — does the assimilation FIX THE BACKGROUND or DIRECTLY FORCE WAVES?

The factorial (anova.py) found θ sets TIW phase, u-wind sets amplitude, and
asserted "TIWs grow by instability of the equatorial current shear; phase is set
by the pre-existing density structure". This script tests that assertion against
the actual meridional density / EUC structure, hierarchically:

  L1  background structure  — time+zonal-mean Ū(y,z), σθ(y,z) and the meridional
      density curvature ∂²σ/∂y²; prior → each control → Vel. Does the increment
      sharpen the SEC/EUC meridional structure & the density front?
  L2  instability criterion — barotropic β − Ū_yy(y): does the corrected mean
      state develop the sign reversal (Rayleigh–Kuo necessary condition) that
      lets TIWs grow, and which control flips it?
  L3  direct-forcing test   — scale/spectrum of the applied zonal-wind increment
      vs the TIW band. Can the wind itself be stamping in the waves?

L0 (free, structural): xx_theta/xx_salt are genarr3d = STATIC 3D increments, so
by construction they can only reshape the background. Only xx_uwind (gentim2d,
10-day smoothed) could force directly — that is exactly what L3 checks.

Reduction: each run's 3D diag_state → tiny meridstruct_<run>.nc (lat-depth
section, zonal+time mean over the genesis band) so diag_state can be purged
after. Mirrors anova.cache3d.  Env: ~/miniforge3/envs/tpose/bin/python.
"""
import os
import sys
import glob
import numpy as np
import xarray as xr
import gsw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tiw

CACHE = tiw.CACHE
HERE = os.path.dirname(__file__)
FAMILY = os.environ.get('TIW_FAMILY', 'vel')
ANCHOR = {'vel': 'Vel', 'novel': 'noVel', 'tsonly': 'TSOnly'}[FAMILY]
# run key per family for a given control label (subset of the TSUW factorial we care about)
PFX = {'vel': '', 'novel': 'nv_', 'tsonly': 'ts_'}[FAMILY]
FIGS = f'{HERE}/figs/{FAMILY}/mechanism'
os.makedirs(FIGS, exist_ok=True)

GEN_LON = (200.0, 265.0)     # genesis cold-tongue band (160°W–95°W) for the zonal mean
LAT = (-8.0, 12.0)           # SEC / EUC / NECC span
ZMAX = -400.0                # structure window depth
DEG_M = 111320.0
BETA = 2.28e-11              # df/dy at the equator (1/m/s)

# controls to attribute the structure to (label, factor-subset run key). prior+anchor added.
_uw = 'nv_zonalWind' if FAMILY == 'novel' else f'{PFX}zonalWind'
CONTROLS = [('prior', 'prior'), ('θ', f'{PFX}initialT'), ('S', f'{PFX}initialS'),
            ('u-wind', _uw), ('sw', f'{PFX}swdown'), ('θ+S', f'{PFX}theta_salt'),
            ('θ+u', f'{PFX}initialT_uwind'), ('θ+S+u', f'{PFX}theta_salt_uwind'),
            ('top4', f'{PFX}top4'), ('Full', ANCHOR)]
# curated 5 for readable LINE plots (one concept, not 10 overlaid curves)
CURATED = [('prior', 'prior'), ('θ', f'{PFX}initialT'), ('u-wind', _uw),
           ('top4', f'{PFX}top4'), ('Full', ANCHOR)]
CCOL = {'prior': '0.5', 'θ': 'tab:green', 'u-wind': 'tab:purple',
        'top4': 'tab:orange', 'Full': 'k'}


def _scalars(ds):
    """Structural summary scalars for the attribution bars."""
    U = _smy(ds['U']); ym = ds['YC'].values * DEG_M
    bq = BETA - np.gradient(np.gradient(U.sel(Z=-75, method='nearest').values, ym), ym)
    jmin = np.argmin(bq)
    d2 = _d2dy2(_sigma(ds)).sel(Z=-75, method='nearest').sel(YC=slice(1, 4))
    return dict(EUC_core=float(ds['U'].max()),
                SEC_25m=float(ds['U'].sel(Z=-25, method='nearest').sel(YC=slice(-4, 0)).min()),
                instab_min=float(bq.min() * 1e11),
                instab_lat=float(ds['YC'].values[jmin]),
                front_curv=float(np.abs(d2).max() * 1e10))


# ---- reduction: 3D diag_state -> lat-depth section cache ----------------------
def _reduce(run):
    """Time+zonal-mean (GEN_LON) lat-depth section of θ,S,U,V for one run."""
    ds = tiw.load_run(run)
    sl = dict(Z=slice(0, ZMAX))
    def sec(v, yc, xc):
        a = ds[v].where(tiw.wet_mask(ds, ds[v])).sel(**sl)
        a = a.sel({yc: slice(*LAT), xc: slice(*GEN_LON)})
        return a.mean('time').mean(xc)                      # (y, Z)
    theta = sec('THETA', 'YC', 'XC')
    salt = sec('SALT', 'YC', 'XC')
    u = sec('UVEL', 'YC', 'XG').rename('U')                 # U on XG, y=YC
    v = sec('VVEL', 'YG', 'XC').rename('V').interp(YG=theta['YC']).drop_vars('YG')
    out = xr.Dataset({'theta': theta, 'salt': salt, 'U': u, 'V': v}).compute()
    return out


def cache_merid(runs):
    for run in runs:
        if run not in tiw.RUNS or not glob.glob(f'{tiw.RUNS[run][0]}/diag_state.*.data'):
            print(f'  skip {run}: no diag_state on disk', flush=True)
            continue
        _reduce(run).to_netcdf(f'{CACHE}/meridstruct_{run}.nc')
        print(f'  cached {run} -> meridstruct_{run}.nc', flush=True)


def _load(run):
    f = f'{CACHE}/meridstruct_{run}.nc'
    return xr.open_dataset(f) if os.path.exists(f) else None


# ---- L4 ingredients: eddy covariances for the energy conversion (cache pre-purge) ----
G_ACC, RHO0 = 9.81, 1035.0
STAG = {'XG': 'XC', 'YG': 'YC', 'Zl': 'Z', 'Zp1': 'Z', 'Zu': 'Z'}


def _center(ds, name):
    """Interpolate a C-grid field to cell centers (XC,YC,Z). Half-cell linear interp;
    the mean gradients/covariances are smooth so sub-cell staggering is negligible."""
    da = ds[name]
    for s, c in STAG.items():
        if s in da.dims:
            da = da.assign_coords({s: da[s].values.astype('float64')})   # Zl is big-endian
            tgt = ds[c].values.astype('float64')
            da = da.interp({s: tgt}).rename({s: c}).assign_coords({c: tgt})
    return da


def _reduce_l4(run):
    """Time-mean means + eddy covariances on the 3D TIW region (x-resolved), enough to
    build barotropic (−⟨u'v'⟩Ū_y …) and baroclinic (⟨w'b'⟩, ⟨v'b'⟩ via linearized EOS)
    conversions later. eddy ' = deviation from the 122-day time mean."""
    ds = tiw.load_run(run)
    reg = dict(Z=slice(0, ZMAX))
    w = tiw.wet_mask(ds, ds['THETA'])
    def C(name):
        return _center(ds, name).where(w).sel(**reg).sel(YC=slice(*LAT), XC=slice(*GEN_LON))
    U, V, W, TH, S = (C('UVEL'), C('VVEL'), C('WVEL'), C('THETA'), C('SALT'))
    m = {f'{n}bar': x.mean('time') for n, x in
         [('U', U), ('V', V), ('W', W), ('TH', TH), ('S', S)]}
    def cov(a, b, an, bn):
        return (a * b).mean('time') - m[f'{an}bar'] * m[f'{bn}bar']
    out = xr.Dataset({**m,
        'uv': cov(U, V, 'U', 'V'),
        'uu': cov(U, U, 'U', 'U'), 'vv': cov(V, V, 'V', 'V'),
        'wth': cov(W, TH, 'W', 'TH'), 'wS': cov(W, S, 'W', 'S'),
        'vth': cov(V, TH, 'V', 'TH'), 'vS': cov(V, S, 'V', 'S')})
    return out.compute()


def cache_l4(runs):
    for run in runs:
        if run not in tiw.RUNS or not glob.glob(f'{tiw.RUNS[run][0]}/diag_state.*.data'):
            print(f'  skip {run}: no diag_state on disk', flush=True)
            continue
        _reduce_l4(run).to_netcdf(f'{CACHE}/l4_{run}.nc')
        print(f'  cached {run} -> l4_{run}.nc', flush=True)


def _sigma(ds):
    """Potential density σθ (kg/m³ − 1000) from the mean θ,S section (gsw).
    Mean-state EOS: ρ(θ̄,S̄); the nonlinear-anomaly correction is 2nd order and
    negligible for the meridional CURVATURE we care about."""
    y = ds['YC'].values
    z = ds['Z'].values
    p = gsw.p_from_z(z, y.mean())                           # dbar, z<0
    lon = np.mean(GEN_LON) - 360.0
    Y, P = np.meshgrid(y, p)                                # (Z, YC) to match the section
    SP = ds['salt'].values
    SA = gsw.SA_from_SP(SP, P, lon, Y)
    CT = gsw.CT_from_pt(SA, ds['theta'].values)
    sig = gsw.sigma0(SA, CT)
    return xr.DataArray(sig, coords=ds['theta'].coords, dims=ds['theta'].dims)


def _smy(a):
    """Light 5-point running mean along YC (tames 2nd-derivative grid noise)."""
    return a.rolling(YC=5, center=True, min_periods=1).mean()


def _d2dy2(a):
    """∂²a/∂y² with y in metres (a has dim YC in degrees), lightly y-smoothed first."""
    a = _smy(a)
    y = a['YC'].values * DEG_M
    ax = a.dims.index('YC')
    return xr.apply_ufunc(lambda f: np.gradient(np.gradient(f, y, axis=ax), y, axis=ax), a)


def _present():
    return [(lab, r) for lab, r in CONTROLS if _load(r) is not None]


# ---- L1: background meridional structure & its correction ---------------------
def fig_structure():
    """ONE concept: what mean meridional structural change the assimilation makes.
    prior -> Full, then the increment. U shaded, σθ contours."""
    prior, full = _load('prior'), _load(ANCHOR)
    if prior is None or full is None:
        print('L1 structure: need prior + Full caches'); return
    Y, Z = prior['YC'].values, prior['Z'].values
    sig_p, sig_f = _sigma(prior), _sigma(full)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True, sharey=True)
    for ax, (ds, sig, ttl) in zip(axs[:2], [(prior, sig_p, 'prior (no DA)'),
                                            (full, sig_f, f'Full ({ANCHOR})')]):
        pc = ax.pcolormesh(Y, Z, ds['U'].values, cmap='RdBu_r', vmin=-1, vmax=1, shading='auto')
        cs = ax.contour(Y, Z, sig.values, levels=np.arange(21, 27, 0.5), colors='k', linewidths=.6)
        ax.clabel(cs, cs.levels[::2], fontsize=7, fmt='%.1f')
        ax.set_title(ttl)
    fig.colorbar(pc, ax=axs[:2], shrink=.75, label='zonal U (m/s)  [red=east EUC, blue=west SEC]')
    ax = axs[2]
    pcd = ax.pcolormesh(Y, Z, (full['U'] - prior['U']).values, cmap='RdBu_r',
                        vmin=-.2, vmax=.2, shading='auto')
    cs = ax.contour(Y, Z, (sig_f - sig_p).values, levels=np.linspace(-.5, .5, 11),
                    colors='k', linewidths=.6)
    ax.clabel(cs, fontsize=7, fmt='%.2f')
    ax.set_title('increment  (Full − prior)')
    fig.colorbar(pcd, ax=ax, shrink=.75, label='ΔU (m/s)')
    for ax in axs:
        ax.set_xlim(-6, 10); ax.set_ylim(ZMAX, 0); ax.set_xlabel('lat (°N)')
        ax.axvline(0, color='.4', lw=.5, ls=':')
    axs[0].set_ylabel('depth (m)')
    fig.suptitle(f'L1  Mean meridional structure, {GEN_LON[0]:.0f}–{GEN_LON[1]:.0f}°E, 122-day mean '
                 '— shading: U(y,z);  contours: σθ (Δσθ on the right)', y=1.0)
    fig.savefig(f'{FIGS}/L1_structure.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {FIGS}/L1_structure.png')


def fig_attribution():
    """ONE concept: WHICH control makes each structural change (bars vs prior)."""
    runs = _present()
    if len(runs) < 3:
        print('L1 attribution: need more caches'); return
    S = {lab: _scalars(_load(r)) for lab, r in runs}
    p = S['prior']
    specs = [('EUC_core', 'EUC core speed (m/s)', False),
             ('SEC_25m', 'SEC strength @25m (m/s, more −ve = stronger)', False),
             ('instab_min', 'min(β−Ū_yy)@75m  (×10⁻¹¹, lower = more unstable)', False),
             ('front_curv', 'density-front curvature @75m', False)]
    labs = [lab for lab, _ in runs]
    x = np.arange(len(labs))
    fig, axs = plt.subplots(1, len(specs), figsize=(4.6 * len(specs), 4.2))
    for ax, (key, title, _) in zip(axs, specs):
        vals = [S[l][key] for l in labs]
        cols = ['0.5' if l == 'prior' else ('k' if l == 'Full' else 'tab:blue') for l in labs]
        ax.bar(x, vals, color=cols)
        ax.axhline(p[key], color='0.5', lw=1, ls='--')          # prior reference
        ax.set_xticks(x); ax.set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
        ax.set_title(title, fontsize=9); ax.grid(axis='y', alpha=.3)
    fig.suptitle(f'L1  Structural attribution ({FAMILY}): which control moves the mean state '
                 'from prior (dashed) toward Full', y=1.02)
    fig.tight_layout()
    fig.savefig(f'{FIGS}/L1_attribution.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {FIGS}/L1_attribution.png')


def _curated():
    return [(lab, r) for lab, r in CURATED if _load(r) is not None]


def fig_curvature():
    """ONE concept: does the density front sharpen, and which control does it.
    ∂²σ/∂y² at the surface SEC flank (25 m) and the EUC flank (75 m), curated runs."""
    runs = _curated()
    if not runs:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, zt in zip(axs, [-25.0, -75.0]):
        for lab, r in runs:
            ds = _load(r); d2 = _d2dy2(_sigma(ds)).sel(Z=zt, method='nearest')
            ax.plot(ds['YC'].values, d2.values * 1e10, label=lab, lw=2, color=CCOL[lab])
        ax.axhline(0, color='k', lw=.6); ax.axvline(0, color='.6', lw=.6, ls=':')
        ax.set_title(f'{zt:.0f} m'); ax.set_xlim(-6, 10); ax.grid(alpha=.3)
        ax.set_xlabel('lat (°N)')
    axs[0].set_ylabel('∂²σθ/∂y²  (kg m⁻³ per (100 km)²)\nnegative = denser water to N (sharper front)')
    axs[1].legend(fontsize=9)
    fig.suptitle(f'L1  Meridional density-front curvature ({FAMILY})')
    fig.tight_layout()
    fig.savefig(f'{FIGS}/L1_curvature.png', dpi=140); plt.close(fig)
    print(f'-> {FIGS}/L1_curvature.png')


# ---- L2: barotropic instability criterion β − Ū_yy ----------------------------
def fig_instability():
    """ONE concept: does the corrected mean current satisfy the instability criterion,
    and which control flips it. β−Ū_yy at the surface SEC flank and the EUC flank."""
    runs = _curated()
    if not runs:
        print('L2: no caches'); return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, zt in zip(axs, [-25.0, -75.0]):
        for lab, r in runs:
            ds = _load(r)
            U = _smy(ds['U']).sel(Z=zt, method='nearest')
            ym = ds['YC'].values * DEG_M
            Uyy = np.gradient(np.gradient(U.values, ym), ym)
            ax.plot(ds['YC'].values, (BETA - Uyy) * 1e11, label=lab, lw=2, color=CCOL[lab])
        ax.axhline(0, color='k', lw=.9)       # β−U_yy<0 => Rayleigh–Kuo satisfied
        ax.axhline(BETA * 1e11, color='.6', lw=.9, ls='--')   # β (no shear = flat current)
        ax.axvline(0, color='.6', lw=.6, ls=':')
        ax.set_title(f'{zt:.0f} m'); ax.set_xlim(-6, 10); ax.grid(alpha=.3)
        ax.set_xlabel('lat (°N)')
    axs[0].set_ylabel('β − Ū_yy  (×10⁻¹¹ m⁻¹ s⁻¹)\n< 0 ⇒ Rayleigh–Kuo met (unstable)')
    axs[1].legend(fontsize=9)
    fig.suptitle(f'L2  Barotropic instability criterion ({FAMILY}).  dashed grey = β (flat flow); '
                 'dip below 0 ⇒ shear strong enough for instability  (equatorial QG caveat)')
    fig.tight_layout()
    fig.savefig(f'{FIGS}/L2_instability.png', dpi=140); plt.close(fig)
    print(f'-> {FIGS}/L2_instability.png')


# ---- L3: is the wind increment directly forcing TIW-band waves? ---------------
def _read_xx_uwind():
    """Applied zonal-wind increment (nrec,ny,nx) from the family's u-wind single run
    (fixed-increment ⇒ identical to the full-solution optimized xx_uwind; the anchor
    diags dir doesn't carry the ctrl files for noVel)."""
    d = tiw.RUNS[_uw][0]
    f = sorted(glob.glob(f'{d}/xx_uwind.0*.data'))
    f = [x for x in f if 'effective' not in x][-1]
    ny, nx = 336, 1128
    a = np.fromfile(f, '>f4').reshape(-1, ny, nx)
    YC = np.fromfile(f'{tiw.GRID}/YC.data', '>f4').reshape(ny, nx)[:, 0]
    XC = np.fromfile(f'{tiw.GRID}/XC.data', '>f4').reshape(ny, nx)[0, :]
    return a, YC, XC


def fig_wind_forcing():
    a, YC, XC = _read_xx_uwind()
    jy = (YC >= 2) & (YC <= 5)
    ix = (XC >= GEN_LON[0]) & (XC <= GEN_LON[1])
    # (a) record-mean increment map over the region
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.5))
    reg_y = (YC >= LAT[0]) & (YC <= LAT[1])
    reg_x = (XC >= 180) & (XC <= 282)
    amap = a.mean(0)[np.ix_(reg_y, reg_x)]
    ax = axs[0]
    pc = ax.pcolormesh(XC[reg_x], YC[reg_y], amap, cmap='RdBu_r',
                       vmin=-.3, vmax=.3, shading='auto')
    ax.add_patch(plt.Rectangle((GEN_LON[0], 2), GEN_LON[1] - GEN_LON[0], 3,
                               fill=False, ec='k', lw=1.5))
    ax.set_title('record-mean xx_uwind increment (m/s)\nblack box = TIW genesis band')
    ax.set_xlabel('lon (°E)'); ax.set_ylabel('lat (°N)')
    fig.colorbar(pc, ax=ax, shrink=.8)
    # (b) zonal-wavenumber PSD of the wind increment vs the TIW band + SST response
    ax = axs[1]
    w = a[:, jy, :][:, :, ix].mean(1)                      # (nrec, nx) at 2–5°N
    w = w - w.mean(1, keepdims=True)
    x = XC[ix]; dx = np.median(np.diff(x))
    k = np.fft.rfftfreq(w.shape[1], dx)[1:]                 # cycles/deg
    Pw = (np.abs(np.fft.rfft(w * np.hanning(w.shape[1])[None, :], axis=1))[:, 1:] ** 2).mean(0)
    ax.loglog(k, Pw / Pw.max(), 'k', lw=2, label='xx_uwind increment')
    # SST response (gridded cache), same lat band + lon window
    sstf = f'{CACHE}/grid_{ANCHOR}_sst.nc'
    if os.path.exists(sstf):
        s = xr.open_dataarray(sstf).sel(YC=slice(2, 5)).mean('YC').sel(XC=slice(*GEN_LON))
        sa = s.values - np.nanmean(s.values, 1, keepdims=True)
        sa = np.nan_to_num(sa)
        xs = s['XC'].values; dxs = np.median(np.diff(xs))
        ks = np.fft.rfftfreq(sa.shape[1], dxs)[1:]
        Ps = (np.abs(np.fft.rfft(sa * np.hanning(sa.shape[1])[None, :], axis=1))[:, 1:] ** 2).mean(0)
        ax.loglog(ks, Ps / Ps.max(), 'tab:red', lw=2, label=f'{ANCHOR} SST response')
    for wav in (700.0, 1600.0):
        ax.axvline(1.0 / (wav / (DEG_M / 1000.0)), color='cyan', lw=1.2, ls='--')
    ax.set_xlabel('zonal wavenumber (cycles/deg)')
    ax.set_ylabel('normalized PSD')
    ax.set_title('wind increment vs SST response\ncyan = TIW band (700–1600 km)')
    ax.legend(fontsize=9); ax.grid(which='both', alpha=.3)
    # variance fraction of the wind increment inside the TIW wavelength band
    kb = ((1.0 / (1600.0 / (DEG_M / 1000.0))) <= k) & (k <= 1.0 / (700.0 / (DEG_M / 1000.0)))
    frac = Pw[kb].sum() / Pw.sum()
    ax.text(.03, .05, f'wind-incr variance in TIW band: {frac*100:.1f}%',
            transform=ax.transAxes, fontsize=9,
            bbox=dict(fc='white', alpha=.8))
    fig.suptitle(f'L3  Direct-forcing test ({FAMILY}): zonal-wind increment scale vs the TIW band')
    fig.tight_layout()
    fig.savefig(f'{FIGS}/L3_wind_forcing.png', dpi=140); plt.close(fig)
    print(f'-> {FIGS}/L3_wind_forcing.png  (wind-incr TIW-band variance = {frac*100:.1f}%)')


# ---- L4: eddy energy conversion — where the TIWs draw their energy -------------
def _load_l4(run):
    f = f'{CACHE}/l4_{run}.nc'
    return xr.open_dataset(f) if os.path.exists(f) else None


def _conversions(l):
    """Barotropic KmKe = −[u'u'Ūx + u'v'(Ūy+V̄x) + v'v'V̄y] and baroclinic
    PeKe = −(g/ρ0)⟨w'ρ'⟩ (vertical eddy buoyancy flux), ρ' via linearized EOS.
    Returns (Z,YC,XC) fields in m²/s³ (W/kg)."""
    Z, Y = l['Z'].values, l['YC'].values
    dy = DEG_M
    dx = DEG_M * np.cos(np.deg2rad(l['YC']))                 # per-deg lon → m, lat-dependent
    Ux = l['Ubar'].differentiate('XC') / dx
    Uy = l['Ubar'].differentiate('YC') / dy
    Vx = l['Vbar'].differentiate('XC') / dx
    Vy = l['Vbar'].differentiate('YC') / dy
    KmKe = -(l['uu'] * Ux + l['uv'] * (Uy + Vx) + l['vv'] * Vy)
    # mean-state EOS derivatives (gsw on the mean only — cheap)
    P = xr.DataArray(gsw.p_from_z(Z, Y.mean()), coords={'Z': l['Z']}, dims='Z')
    lon = np.mean(GEN_LON) - 360.0
    SA = gsw.SA_from_SP(l['Sbar'], P, lon, l['YC'])
    CT = gsw.CT_from_pt(SA, l['THbar'])
    rho = gsw.rho(SA, CT, P)
    alpha = gsw.alpha(SA, CT, P)                             # −(1/ρ)∂ρ/∂CT
    beta = gsw.beta(SA, CT, P)                               # (1/ρ)∂ρ/∂SA
    wrho = -rho * alpha * l['wth'] + rho * beta * l['wS']    # ⟨w'ρ'⟩
    PeKe = -(G_ACC / RHO0) * wrho
    return KmKe, PeKe


def fig_energy():
    """ONE concept: which control turns on the TIW energy conversion, and where.
    Depth-integrated (0–120 m) barotropic & baroclinic conversion vs latitude."""
    runs = [(lab, r) for lab, r in CURATED if _load_l4(r) is not None]
    if len(runs) < 2:
        print('L4: need l4 caches'); return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for lab, r in runs:
        KmKe, PeKe = _conversions(_load_l4(r))
        for ax, C in zip(axs, [KmKe, PeKe]):
            c = C.sel(Z=slice(0, -120)).sel(XC=slice(*GEN_LON)).mean('XC').sortby('Z')
            prof = c.integrate('Z')                          # ∫dz 0–120 m (Z ascending ⇒ dz>0)
            ax.plot(C['YC'].values, prof.values * 1e4, label=lab, lw=2, color=CCOL[lab])
    for ax, ttl in zip(axs, ['barotropic  K_m→K_e = −u′ᵢu′ⱼ ∂Ūᵢ/∂xⱼ',
                             'baroclinic  P_e→K_e = −(g/ρ₀)⟨w′ρ′⟩']):
        ax.axhline(0, color='k', lw=.6); ax.axvline(0, color='.6', lw=.6, ls=':')
        ax.set_title(ttl, fontsize=10); ax.set_xlim(-6, 10); ax.grid(alpha=.3)
        ax.set_xlabel('lat (°N)')
    axs[0].set_ylabel('∫₀¹²⁰ᵐ conversion dz  (×10⁻⁴ m³ s⁻³)\n> 0 ⇒ energy into eddies')
    axs[1].legend(fontsize=9)
    fig.suptitle(f'L4  Eddy energy conversion ({FAMILY}): source of the TIW growth '
                 '(eddy = deviation from 122-day mean)')
    fig.tight_layout()
    fig.savefig(f'{FIGS}/L4_energy.png', dpi=140); plt.close(fig)
    print(f'-> {FIGS}/L4_energy.png')


# ---- cross-family comparison: same control, with vs without the velocity constraint ----
# (label, vel run key, noVel run key). Loads caches directly by key → family-agnostic.
PAIRS = [('θ', 'initialT', 'nv_initialT'), ('S', 'initialS', 'nv_initialS'),
         ('u-wind', 'zonalWind', 'nv_zonalWind'), ('sw', 'swdown', 'nv_swdown'),
         ('θ+S', 'theta_salt', 'nv_theta_salt'),
         ('θ+u', 'initialT_uwind', 'nv_initialT_uwind'),
         ('θ+S+u', 'theta_salt_uwind', 'nv_theta_salt_uwind'),
         ('Full', 'Vel', 'noVel')]


def _m_front(key):
    ds = _load(key); return _scalars(ds)['front_curv'] if ds is not None else np.nan


def _m_euc(key):
    ds = _load(key); return _scalars(ds)['EUC_core'] if ds is not None else np.nan


def _m_bt(key):
    l = _load_l4(key); return _band_conv(l)[0] * 1e4 if l is not None else np.nan


def fig_interaction():
    """ONE concept: θ×u-wind is a true interaction. Factorial plot — x = u-wind off/on,
    lines = θ off/on; parallel lines ⇒ additive, diverging ⇒ interaction. Vel solid,
    noVel dashed. The two metrics the synergy drives: density front & barotropic conversion."""
    cells = {  # (θ, u) → (vel key, noVel key)
        (0, 0): ('prior', 'prior'), (1, 0): ('initialT', 'nv_initialT'),
        (0, 1): ('zonalWind', 'nv_zonalWind'), (1, 1): ('initialT_uwind', 'nv_initialT_uwind')}
    metrics = [('density-front curvature @75 m', _m_front),
               ('barotropic conversion 2–6°N  [×10⁻⁴ m⁴ s⁻³]', _m_bt)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (ttl, fn) in zip(axs, metrics):
        for fam, famcol, ls in [(0, 'tab:blue', '-'), (1, 'tab:red', '--')]:
            for th, thc, thlab in [(0, '0.5', 'θ off'), (1, 'tab:green', 'θ on')]:
                y = [fn(cells[(th, u)][fam]) for u in (0, 1)]
                ax.plot([0, 1], y, ls, color=thc, lw=2, marker='o', ms=7,
                        label=f'{thlab}, {"Vel" if fam == 0 else "noVel"}')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['u-wind off', 'u-wind on'])
        ax.set_title(ttl, fontsize=10); ax.grid(alpha=.3); ax.margins(x=.15)
    axs[0].set_ylabel('metric value')
    axs[1].legend(fontsize=8, title='green rises steeply when u-wind is\nadded ON TOP of θ ⇒ θ×u synergy',
                  title_fontsize=7)
    fig.suptitle('θ×u-wind interaction: adding u-wind helps far more when θ is already on '
                 '(green line steepens) — in both families', y=1.0)
    fig.tight_layout()
    out = f'{HERE}/figs/comparison/mechanism'; os.makedirs(out, exist_ok=True)
    fig.savefig(f'{out}/interaction.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {out}/interaction.png')


def fig_compare_dumbbell():
    """ONE concept: Vel vs noVel per control as connected dots (dumbbell) — the shift
    reads directly, and 'no shift' (robust to the velocity constraint) is obvious too."""
    def msc(key, nm):
        ds = _load(key); return _scalars(ds)[nm] if ds is not None else np.nan
    def cv(key, k):
        l = _load_l4(key); return _band_conv(l)[k] * 1e4 if l is not None else np.nan
    panels = [('EUC core speed (m/s)', lambda k: msc(k, 'EUC_core')),
              ('density-front curvature @75 m', lambda k: msc(k, 'front_curv')),
              ('barotropic conv. 2–6°N', lambda k: cv(k, 0)),
              ('baroclinic conv. 2–6°N', lambda k: cv(k, 1))]
    labs = [p[0] for p in PAIRS]; y = np.arange(len(labs))[::-1]   # top-to-bottom
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.6), sharey=True)
    for ax, (ttl, fn) in zip(axs, panels):
        v = np.array([fn(vk) for _, vk, _ in PAIRS])
        n = np.array([fn(nk) for _, _, nk in PAIRS])
        ax.hlines(y, v, n, color='0.7', lw=2, zorder=1)
        ax.scatter(v, y, s=55, color='tab:blue', label='Vel', zorder=2)
        ax.scatter(n, y, s=55, color='tab:red', label='noVel', zorder=2)
        ax.axvline(fn('prior'), color='0.5', lw=1, ls='--')
        ax.set_title(ttl, fontsize=10); ax.grid(axis='x', alpha=.3)
    axs[0].set_yticks(y); axs[0].set_yticklabels(labs, fontsize=9)
    axs[0].legend(fontsize=8, loc='lower right')
    fig.suptitle('Vel vs noVel by control (dumbbell; dashed = prior) — long bar = velocity '
                 'constraint matters, dots together = robust', y=1.02)
    fig.tight_layout()
    out = f'{HERE}/figs/comparison/mechanism'; os.makedirs(out, exist_ok=True)
    fig.savefig(f'{out}/compare_dumbbell.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {out}/compare_dumbbell.png')


def fig_compare():
    """Vel vs noVel for the headline L1/L4 scalars — what the velocity constraint
    changes and (just as telling) what it leaves invariant."""
    def merid_scalar(key, name):
        ds = _load(key); return _scalars(ds)[name] if ds is not None else np.nan
    def conv(key, k):
        l = _load_l4(key); return _band_conv(l)[k] * 1e4 if l is not None else np.nan
    panels = [('EUC core speed (m/s)', lambda k: merid_scalar(k, 'EUC_core'), None),
              ('density-front curvature @75m', lambda k: merid_scalar(k, 'front_curv'), None),
              ('barotropic conv. 2–6°N', lambda k: conv(k, 0), None),
              ('baroclinic conv. 2–6°N', lambda k: conv(k, 1), None)]
    labs = [p[0] for p in PAIRS]; x = np.arange(len(labs)); w = 0.38
    pr_v = {'EUC core speed (m/s)': _scalars(_load('prior'))['EUC_core'],
            'density-front curvature @75m': _scalars(_load('prior'))['front_curv'],
            'barotropic conv. 2–6°N': _band_conv(_load_l4('prior'))[0] * 1e4,
            'baroclinic conv. 2–6°N': _band_conv(_load_l4('prior'))[1] * 1e4}
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.4))
    for ax, (ttl, fn, _) in zip(axs, panels):
        v = [fn(vk) for _, vk, _ in PAIRS]
        n = [fn(nk) for _, _, nk in PAIRS]
        ax.bar(x - w / 2, v, w, label='Vel', color='tab:blue')
        ax.bar(x + w / 2, n, w, label='noVel', color='tab:red')
        ax.axhline(pr_v[ttl], color='0.5', lw=1, ls='--', label='prior')
        ax.set_xticks(x); ax.set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
        ax.set_title(ttl, fontsize=10); ax.grid(axis='y', alpha=.3)
    axs[0].legend(fontsize=8)
    fig.suptitle('Vel vs noVel: structural fix & TIW energy conversion by control '
                 '(prior dashed) — what the velocity constraint changes vs leaves invariant', y=1.02)
    fig.tight_layout()
    out = f'{HERE}/figs/comparison/mechanism'; os.makedirs(out, exist_ok=True)
    fig.savefig(f'{out}/compare_families.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {out}/compare_families.png')


def _band_conv(l, lat=(2, 6)):
    """Conversion integrated over 0–120 m, GEN_LON, and the TIW lat band (m³s⁻³·m)."""
    out = []
    for C in _conversions(l):
        c = C.sel(Z=slice(0, -120)).sel(XC=slice(*GEN_LON)).mean('XC').sortby('Z') \
             .integrate('Z').sel(YC=slice(*lat))
        out.append(float(np.trapezoid(c.values, c['YC'].values) * DEG_M))
    return out                                               # [barotropic, baroclinic]


def fig_energy_attribution():
    """ONE concept: which control switches on the TIW-band energy conversion."""
    runs = [(lab, r) for lab, r in CONTROLS if _load_l4(r) is not None]
    if len(runs) < 3:
        print('L4 attribution: need l4 caches'); return
    B = {lab: _band_conv(_load_l4(r)) for lab, r in runs}
    labs = [lab for lab, _ in runs]; x = np.arange(len(labs))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, k, ttl in zip(axs, [0, 1], ['barotropic  K_m→K_e', 'baroclinic  P_e→K_e']):
        vals = [B[l][k] * 1e4 for l in labs]
        cols = ['0.5' if l == 'prior' else ('k' if l == 'Full' else 'tab:blue') for l in labs]
        ax.bar(x, vals, color=cols)
        ax.axhline(B['prior'][k] * 1e4, color='0.5', lw=1, ls='--')
        ax.set_xticks(x); ax.set_xticklabels(labs, rotation=45, ha='right', fontsize=8)
        ax.set_title(ttl, fontsize=10); ax.grid(axis='y', alpha=.3)
    axs[0].set_ylabel('∬ conversion dz dy  (2–6°N, 0–120 m)  [×10⁻⁴ m⁴ s⁻³]\n> 0 ⇒ energy into TIWs')
    fig.suptitle(f'L4  Energy-conversion attribution ({FAMILY}): which control feeds the TIWs '
                 '(prior dashed)', y=1.02)
    fig.tight_layout()
    fig.savefig(f'{FIGS}/L4_attribution.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {FIGS}/L4_attribution.png')


def _map_fields(run):
    """(lat,lon) maps from the x-resolved l4 cache: EKE (0–100 m mean), barotropic &
    baroclinic conversion (0–120 m integral). Light 2-D smoothing for display."""
    l = _load_l4(run)
    eke = (0.5 * (l['uu'] + l['vv'])).sel(Z=slice(0, -100)).mean('Z')
    KmKe, PeKe = _conversions(l)
    def colint(C):
        return C.sel(Z=slice(0, -120)).sortby('Z').integrate('Z')
    out = xr.Dataset({'EKE': eke, 'BT': colint(KmKe), 'BC': colint(PeKe)})
    return out.rolling(YC=5, XC=7, center=True, min_periods=1).mean()   # display smoothing


def fig_maps():
    """ONE concept: the spatial pattern of TIW energetics — prior vs Full vs increment."""
    prior, full = _map_fields('prior'), _map_fields(ANCHOR)
    X, Y = prior['XC'].values, prior['YC'].values
    cols = [('EKE', '½⟨u′²+v′²⟩ 0–100 m (m² s⁻²)', 'viridis', None),
            ('BT', 'barotropic conv. ∫dz (m³ s⁻³)', 'RdBu_r', None),
            ('BC', 'baroclinic conv. ∫dz (m³ s⁻³)', 'RdBu_r', None)]
    fig, axs = plt.subplots(3, 3, figsize=(16, 9), sharex=True, sharey=True)
    for j, (v, lbl, cmap, _) in enumerate(cols):
        hi = float(np.nanpercentile(np.abs(np.concatenate(
            [prior[v].values.ravel(), full[v].values.ravel()])), 98))
        lo = 0 if v == 'EKE' else -hi
        dmax = float(np.nanpercentile(np.abs((full[v] - prior[v]).values), 98))
        for i, (ds, ttl) in enumerate([(prior, 'prior'), (full, f'Full ({ANCHOR})')]):
            ax = axs[i, j]
            pc = ax.pcolormesh(X, Y, ds[v].values, cmap=cmap, vmin=lo, vmax=hi, shading='auto')
            if i == 0:
                fig.colorbar(pc, ax=axs[:2, j], shrink=.5, location='top', label=lbl)
        axd = axs[2, j]
        pcd = axd.pcolormesh(X, Y, (full[v] - prior[v]).values, cmap='RdBu_r',
                             vmin=-dmax, vmax=dmax, shading='auto')
        fig.colorbar(pcd, ax=axd, shrink=.7, label='Full − prior')
    for i, rlab in enumerate(['prior', f'Full ({ANCHOR})', 'increment']):
        axs[i, 0].set_ylabel(f'{rlab}\nlat (°N)')
    for ax in axs[2, :]:
        ax.set_xlabel('lon (°E)')
    for ax in axs.ravel():
        ax.axhline(0, color='k', lw=.4, ls=':'); ax.set_ylim(-6, 10)
    fig.suptitle(f'Spatial pattern of TIW energetics ({FAMILY}, {GEN_LON[0]:.0f}–{GEN_LON[1]:.0f}°E) '
                 '— EKE footprint & where the instability source turns on', y=1.0)
    fig.savefig(f'{FIGS}/maps_energetics.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {FIGS}/maps_energetics.png')


def _sigma3d(l):
    Z, Y = l['Z'].values, l['YC'].values
    P = xr.DataArray(gsw.p_from_z(Z, Y.mean()), coords={'Z': l['Z']}, dims='Z')
    SA = gsw.SA_from_SP(l['Sbar'], P, np.mean(GEN_LON) - 360.0, l['YC'])
    return gsw.sigma0(SA, gsw.CT_from_pt(SA, l['THbar']))


def _run_maps(run):
    """All (lat,lon) map quantities for one run, lightly smoothed for display."""
    l = _load_l4(run)
    sig = _sigma3d(l).sel(Z=slice(0, -50)).mean('Z')
    KmKe, PeKe = _conversions(l)
    ci = lambda C: C.sel(Z=slice(0, -120)).sortby('Z').integrate('Z')
    da = lambda v, z: l[v].sel(Z=slice(0, z)).mean('Z')
    d = xr.Dataset({
        'SST': da('THbar', -10), 'dsigdy': sig.differentiate('YC') / DEG_M,
        'EKE': 0.5 * (da('uu', -100) + da('vv', -100)),
        'BT': ci(KmKe), 'BC': ci(PeKe),
        'uv': da('uv', -100), 'vth': da('vth', -100),
        'U': da('Ubar', -30), 'V': da('Vbar', -30)})
    return d.rolling(YC=5, XC=7, center=True, min_periods=1).mean()


def _lim(arrs, div, p=98):
    if div:
        v = np.concatenate([np.abs(a.values).ravel() for a in arrs])
        hi = float(np.nanpercentile(v, p)); return (-hi, hi)
    v = np.concatenate([a.values.ravel() for a in arrs])
    return (float(np.nanpercentile(v, 100 - p)), float(np.nanpercentile(v, p)))


def _mapf(ax, X, Y, C, cmap, vmin, vmax):
    pc = ax.pcolormesh(X, Y, C, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
    ax.axhline(0, color='k', lw=.4, ls=':'); ax.set_ylim(-6, 10)
    return pc


def _prior_full_diff(quantities, fname, title, quiver=None):
    """Generic prior / Full / (Full−prior) × quantities map grid."""
    P, F = _run_maps('prior'), _run_maps(ANCHOR)
    X, Y = P['XC'].values, P['YC'].values
    nq = len(quantities)
    fig, axs = plt.subplots(3, nq, figsize=(5.2 * nq, 9), sharex=True, sharey=True, squeeze=False)
    for j, (v, lbl, div, cmap) in enumerate(quantities):
        lo, hi = _lim([P[v], F[v]], div)
        dlo, dhi = _lim([F[v] - P[v]], True)
        for i, (ds, rlab) in enumerate([(P, 'prior'), (F, f'Full ({ANCHOR})')]):
            pc = _mapf(axs[i, j], X, Y, ds[v].values, cmap, lo, hi)
            if quiver and v == quiver:
                s = slice(None, None, 12)
                axs[i, j].quiver(X[s], Y[::6], ds['U'].values[::6, s], ds['V'].values[::6, s],
                                 scale=6, width=.004, alpha=.7)
        fig.colorbar(pc, ax=axs[:2, j], shrink=.5, location='top', label=lbl)
        pcd = _mapf(axs[2, j], X, Y, (F[v] - P[v]).values, 'RdBu_r', dlo, dhi)
        fig.colorbar(pcd, ax=axs[2, j], shrink=.7, label='Full − prior')
    for i, rlab in enumerate(['prior', f'Full ({ANCHOR})', 'increment']):
        axs[i, 0].set_ylabel(f'{rlab}\nlat (°N)')
    for ax in axs[2, :]:
        ax.set_xlabel('lon (°E)')
    fig.suptitle(f'{title} ({FAMILY}, {GEN_LON[0]:.0f}–{GEN_LON[1]:.0f}°E)', y=1.0)
    fig.savefig(f'{FIGS}/{fname}', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {FIGS}/{fname}')


def fig_maps_meanstate():
    _prior_full_diff(
        [('SST', 'mean SST 0–10 m (°C)  + surface-current quiver', False, 'turbo'),
         ('dsigdy', '∂σθ/∂y 0–50 m (kg m⁻³ per m)', True, 'RdBu_r')],
        'maps_meanstate.png', 'Mean SST / density front & surface currents', quiver='SST')


def fig_maps_fluxes():
    _prior_full_diff(
        [('uv', "Reynolds stress ⟨u'v'⟩ 0–100 m (m² s⁻²)", True, 'RdBu_r'),
         ('vth', "meridional eddy heat flux ⟨v'θ'⟩ 0–100 m (°C m s⁻¹)", True, 'RdBu_r')],
        'maps_fluxes.png', 'TIW eddy momentum & heat-flux footprint')


def fig_maps_attribution():
    """Spatial attribution: rows = prior, θ, θ+u, Full; cols = EKE, BT, BC."""
    runs = [('prior', 'prior'), ('θ', f'{PFX}initialT'),
            ('θ+u', f'{PFX}initialT_uwind'), ('Full', ANCHOR)]
    M = {lab: _run_maps(r) for lab, r in runs if _load_l4(r) is not None}
    labs = [lab for lab, r in runs if lab in M]
    X, Y = M[labs[0]]['XC'].values, M[labs[0]]['YC'].values
    cols = [('EKE', 'EKE (m² s⁻²)', False, 'viridis'),
            ('BT', 'barotropic conv. ∫dz', True, 'RdBu_r'),
            ('BC', 'baroclinic conv. ∫dz', True, 'RdBu_r')]
    fig, axs = plt.subplots(len(labs), 3, figsize=(16, 3.1 * len(labs)), sharex=True, sharey=True)
    for j, (v, lbl, div, cmap) in enumerate(cols):
        lo, hi = _lim([M[l][v] for l in labs], div)
        for i, lab in enumerate(labs):
            pc = _mapf(axs[i, j], X, Y, M[lab][v].values, cmap, lo, hi)
            if i == 0:
                fig.colorbar(pc, ax=axs[:, j], shrink=.4, location='top', label=lbl)
    for i, lab in enumerate(labs):
        axs[i, 0].set_ylabel(f'{lab}\nlat (°N)')
    for ax in axs[-1, :]:
        ax.set_xlabel('lon (°E)')
    fig.suptitle(f'Spatial attribution of TIW energetics ({FAMILY}): prior → θ → θ+u → Full', y=1.0)
    fig.savefig(f'{FIGS}/maps_attribution.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {FIGS}/maps_attribution.png')


def fig_sections_lon():
    """lon-resolved lat–depth sections of EKE & conversion at 140°W and 110°W
    (Full shaded, prior gray contours) — vs the zonal-mean L1/L4 sections."""
    LONS = [('140°W', 220.0), ('110°W', 250.0)]
    lp, lf = _load_l4('prior'), _load_l4(ANCHOR)
    def sects(l):
        KmKe, PeKe = _conversions(l)
        eke = 0.5 * (l['uu'] + l['vv'])
        return {'EKE': eke, 'BT': KmKe, 'BC': PeKe}
    SP, SF = sects(lp), sects(lf)
    rows = [('EKE', 'EKE (m² s⁻²)', 'viridis', False),
            ('BT', 'barotropic conv. (m² s⁻³)', 'RdBu_r', True),
            ('BC', 'baroclinic conv. (m² s⁻³)', 'RdBu_r', True)]
    Y, Z = lf['YC'].values, lf['Z'].values
    fig, axs = plt.subplots(3, 2, figsize=(12, 10), sharex=True, sharey=True)
    for i, (v, lbl, cmap, div) in enumerate(rows):
        f0 = SF[v].sel(XC=[lo for _, lo in LONS], method='nearest')
        lo_, hi_ = _lim([f0], div)
        for j, (llab, lon) in enumerate(LONS):
            fsec = SF[v].sel(XC=lon, method='nearest')
            psec = SP[v].sel(XC=lon, method='nearest')
            pc = axs[i, j].pcolormesh(Y, Z, fsec.values, cmap=cmap, vmin=lo_, vmax=hi_, shading='auto')
            axs[i, j].contour(Y, Z, psec.values, levels=6, colors='k', linewidths=.5, alpha=.5)
            axs[i, j].set_xlim(-4, 9); axs[i, j].set_ylim(-250, 0)
            if i == 0:
                axs[i, j].set_title(llab)
        fig.colorbar(pc, ax=axs[i, :], shrink=.7, label=lbl)
    for ax in axs[:, 0]:
        ax.set_ylabel('depth (m)')
    for ax in axs[-1, :]:
        ax.set_xlabel('lat (°N)')
    fig.suptitle(f'Lat–depth sections at 140°W & 110°W ({FAMILY}): Full (shaded), prior (contours)', y=1.0)
    fig.savefig(f'{FIGS}/sections_lon.png', dpi=140, bbox_inches='tight'); plt.close(fig)
    print(f'-> {FIGS}/sections_lon.png')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if cmd == 'cache':
        runs = sys.argv[2:] or [r for _, r in CONTROLS]
        cache_merid(runs)
    elif cmd == 'cache_l4':
        runs = sys.argv[2:] or [r for _, r in CONTROLS]
        cache_l4(runs)
    elif cmd == 'l1':
        fig_structure(); fig_attribution(); fig_curvature()
    elif cmd == 'l2':
        fig_instability()
    elif cmd == 'l3':
        fig_wind_forcing()
    elif cmd == 'l4':
        fig_energy(); fig_energy_attribution()
    elif cmd == 'maps':
        fig_maps(); fig_maps_meanstate(); fig_maps_fluxes()
        fig_maps_attribution(); fig_sections_lon()
    elif cmd == 'compare':
        fig_compare(); fig_interaction(); fig_compare_dumbbell()
    else:
        fig_structure(); fig_attribution(); fig_curvature()
        fig_instability(); fig_wind_forcing(); fig_energy(); fig_energy_attribution()
        fig_maps()
