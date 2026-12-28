#!/usr/bin/env python3
"""Corrected parallaxes, inflated uncertainties and distances for PaStA.

Answers referee 1 (aa62784-26), point 1a.  Writes distances_v2.npz and
distance_revision_stats.txt; it does not touch pasta1_public.fits.  The
selection is NOT redefined (user's decision, 2026-10-23): the catalogue
keeps its 9,705,879 rows, selected on the archive values, and sources
whose corrected parallax significance falls below 5 are flagged.

Inputs
------
pasta1_public.fits  parallax, parallax_error, ruwe, distance (= 1/parallax)
gaia_extras.fits    row-aligned Gaia DR3 columns from
                    fetch_gaia_astrometric_extras.py

Method
------
1. Zero point.  Lindegren et al. (2021), through the gaiadr3_zeropoint
   package (get_zpt; subtract from the archive parallax).  The recipe is
   calibrated for 6 < G < 21 and 1.1 < nu_eff < 1.9 (5p) or
   1.24 < pseudocolour < 1.72 (6p).  Outside that range the fit is an
   extrapolation, so those sources are left UNCORRECTED (zpt = 0) and
   flagged; so are the 214 sources without G.

2. Uncertainty inflation, two variants.
   A (baseline): El-Badry, Rix & Heintz (2021, MNRAS 506, 2269), Eq. 16,
      f(G) = A exp[-(G-G0)^2/b^2] + p0 + p1 G + p2 G^2,
      A = 0.21, G0 = 12.65, b = 0.90, p0 = 1.141, p1 = 0.0040,
      p2 = -0.00062.  The PDF text extraction loses minus signs and
      decimal points; the signs were restored by requiring f(18) ~ 1.01
      and a peak of ~1.3 at G ~ 13, as their Fig. 23 shows (p1 < 0
      would give f(18) = 0.87, which the figure rules out).  Valid for
      7 < G < 21 and ruwe < 1.4, which every PaStA source satisfies; G
      is clamped to [7, 21].  Native (Vega) phot_g_mean_mag is used.
   B (upper bound): as A, but for ruwe > 1.25 the factor of El-Badry
      (2025, OJAp 8; arXiv:2504.11528), Eqs. 3-4,
      f = 1 + (f_max - 1)(1 - exp[-alpha (ruwe - 1)]),
      f_max = f0 (plx / 10 mas)^beta (sigma_eta(G) / 0.1 mas)^gamma,
      alpha = 2.77, f0 = 3.73, beta = 0.065, gamma = -0.056, with
      sigma_eta(G) the per-CCD along-scan uncertainty tabulated in
      gaiamock (al_uncertainty_per_ccd_interp).  El-Badry (2025)
      recommends this only for "significantly inflated" RUWE and quotes
      1.25 as the sky-averaged threshold; it was calibrated on
      unresolved binaries, so for PaStA it is an upper bound, not a
      best estimate.  max(A, B) is taken so B never deflates.

3. Distance.  Weiler (2025, arXiv:2505.16588), Eqs. 32-35: the posterior
   for a prior uniform in positive parallax, whose quantile function is
   D(F) = 1 / (plx + sigma C(x, F)), x = plx/sigma,
   C(x, p) = sqrt(2) erfinv(1 - p [1 + erf(x / sqrt 2)]).
   The point estimate is the median (p = 1/2), the interval the
   quantiles at Phi(-1) and Phi(+1).  1 - p[1 + erf] is evaluated as
   (1 - 2p) + p erfc(x / sqrt 2) to avoid cancellation at large x.
   NOTE: at x > 5 the median differs from 1/plx by < 1e-6 (relative), so
   for PaStA the estimator changes the interval, not the distance.  The
   distance changes only through the zero point.

Verification (run with --selftest; printed at every run)
------------------------------------------------------------------
- the Weiler quantiles are checked against direct numerical integration
  of the posterior pdf (their Eq. 30) for x = 0.5, 1, 3, 5, 20;
- limits: D(x -> inf) -> 1/plx, D(plx = 0) = 1/(sigma sqrt2 erfinv(1/2));
- f_A(18) and the peak of f_A are printed against the values read off
  El-Badry et al. (2021) Fig. 23.
The zero point itself is null-tested separately on Gaia-CRF3 quasars
(test_zeropoint_quasars.py).
"""
import sys

import numpy as np
from astropy.io import fits
from scipy import integrate
from scipy.special import erf, erfc, erfinv
from scipy.stats import norm

PUBLIC = 'pasta1_public.fits'
EXTRAS = 'gaia_extras.fits'
OUT = 'distances_v2.npz'
STATS = 'distance_revision_stats.txt'

ZP_INVALID, NO_G = 1, 2          # bits of zp_flag
SNR_A, SNR_B = 1, 2              # bits of snr_flag: corrected plx/sigma < 5


def f_eb21(g):
    g = np.clip(g, 7.0, 21.0)
    return (0.21 * np.exp(-(g - 12.65) ** 2 / 0.90 ** 2)
            + 1.141 + 0.0040 * g - 0.00062 * g ** 2)


def sigma_eta(g):
    gv = [4, 5, 6, 7, 8.2, 8.4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    se = [0.4, 0.35, 0.15, 0.17, 0.23, 0.13, 0.13, 0.135, 0.125, 0.13,
          0.15, 0.23, 0.36, 0.63, 1.05, 2.05, 4.1]
    return np.interp(g, gv, se)


def f_eb25(ruwe, plx, g):
    fmax = 3.73 * (np.clip(plx, 1e-3, None) / 10.0) ** 0.065 \
        * (sigma_eta(g) / 0.1) ** -0.056
    return np.where(ruwe > 1.0,
                    1.0 + (fmax - 1.0) * (1.0 - np.exp(-2.77 * (ruwe - 1.0))),
                    1.0)


def weiler_quantile(plx, sig, p):
    """Distance (units of 1/plx) at posterior quantile p, Weiler (2025)."""
    x = plx / sig
    arg = (1.0 - 2.0 * p) + p * erfc(x / np.sqrt(2.0))
    return 1.0 / (plx + sig * np.sqrt(2.0) * erfinv(arg))


def weiler_pdf(d, plx, sig):
    return (np.sqrt(2.0 / np.pi) / sig / (1.0 + erf(plx / (np.sqrt(2) * sig)))
            / d ** 2 * np.exp(-(1.0 / d - plx) ** 2 / (2.0 * sig ** 2)))


def selftest(log):
    log('--- self-test: Weiler quantiles against the integrated pdf ---')
    ok = True
    sig = 1.0
    for x in (0.5, 1.0, 3.0, 5.0, 20.0):
        plx = x * sig
        for p in (norm.cdf(-1), 0.5, norm.cdf(1)):
            d = weiler_quantile(plx, sig, p)
            # P(D < d) = P(u > 1/d) with u = 1/D, pdf in u = f_D(1/u) / u^2
            cdf, _ = integrate.quad(
                lambda u: weiler_pdf(1.0 / u, plx, sig) / u ** 2,
                1.0 / d, np.inf)
            bad = abs(cdf - p) > 1e-6
            ok &= not bad
            log(f'  x={x:5.1f} p={p:.4f}  D={d:10.6f}  '
                f'integrated CDF={cdf:.6f}{"  <-- FAIL" if bad else ""}')
    d0 = weiler_quantile(0.0, sig, 0.5)
    ref = 1.0 / (sig * np.sqrt(2) * erfinv(0.5))
    log(f'  plx=0: D={d0:.6f}, 1/(sigma sqrt2 erfinv(1/2))={ref:.6f}')
    ok &= abs(d0 - ref) < 1e-9
    for x in (5.0, 26.7):
        rel = weiler_quantile(x, 1.0, 0.5) * x - 1.0
        log(f'  x={x}: D*plx - 1 = {rel:.2e}  (median vs 1/plx)')
    g = np.linspace(7, 21, 1401)
    fa = f_eb21(g)
    log(f'  f_EB21(18) = {f_eb21(np.array(18.0)):.3f} [Fig. 23: ~1.01]; '
        f'peak {fa.max():.3f} at G={g[fa.argmax()]:.2f} [Fig. 23: ~1.3 at ~13]')
    log(f'  self-test {"PASSED" if ok else "FAILED"}')
    return ok


def pct(a, q):
    return np.nanpercentile(a, q)


def main():
    lines = []

    def log(s=''):
        print(s, flush=True)
        lines.append(s)

    if not selftest(log):
        sys.exit('self-test failed; no numbers written')
    if '--selftest' in sys.argv:
        return

    from zero_point import zpt
    zpt.load_tables()

    with fits.open(PUBLIC, memmap=True) as h:
        d = h[1].data
        sid = np.asarray(d['source_id'], dtype=np.int64)
        plx = np.asarray(d['parallax'], float)
        eplx = np.asarray(d['parallax_error'], float)
        ruwe = np.asarray(d['ruwe'], float)
        dist0 = np.asarray(d['distance'], float)
    with fits.open(EXTRAS, memmap=True) as h:
        e = h[1].data
        assert np.array_equal(np.asarray(e['source_id'], dtype=np.int64), sid)
        gmag = np.asarray(e['phot_g_mean_mag'], float)
        nu = np.asarray(e['nu_eff_used_in_astrometry'], float)
        pc = np.asarray(e['pseudocolour'], float)
        elat = np.asarray(e['ecl_lat'], float)
        aps = np.asarray(e['astrometric_params_solved'], int)
        bj = np.asarray(e['r_med_geo'], float)
        bjp = np.asarray(e['r_med_photogeo'], float)

    n = sid.size
    log(f'\nN = {n:,}')
    log(f'astrometric_params_solved: 31 (5p) {np.sum(aps == 31):,}, '
        f'95 (6p) {np.sum(aps == 95):,}, other {np.sum((aps != 31) & (aps != 95)):,}')
    log(f'check: distance == 1000/parallax to {np.nanmax(np.abs(dist0 * plx / 1000 - 1)):.1e}')

    # 1. zero point
    hasg = np.isfinite(gmag)
    valid = hasg & (gmag > 6) & (gmag < 21) & (
        ((aps == 31) & (nu > 1.1) & (nu < 1.9)) |
        ((aps == 95) & (pc > 1.24) & (pc < 1.72)))
    zp = np.zeros(n)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        zp[valid] = zpt.get_zpt(gmag[valid], nu[valid], pc[valid],
                                elat[valid], aps[valid], _warnings=False)
    bad = valid & ~np.isfinite(zp)
    zp[bad] = 0.0
    valid &= ~bad
    zp_flag = np.where(valid, 0, ZP_INVALID) | np.where(hasg, 0, NO_G)
    zp_flag = zp_flag.astype(np.uint8)
    plx_c = plx - zp

    log('\n--- 1. Lindegren et al. (2021) zero point ---')
    log(f'  corrected: {valid.sum():,}; left uncorrected (outside calibration): '
        f'{(~valid & hasg).sum():,}; no G: {(~hasg).sum():,}')
    oor = ~valid & hasg
    log(f'    of which G<=6: {np.sum(oor & (gmag <= 6)):,}, G>=21: {np.sum(oor & (gmag >= 21)):,}, '
        f'colour out of range: {np.sum(oor & (gmag > 6) & (gmag < 21)):,}')
    z = zp[valid]
    log(f'  ZP (mas): median {np.median(z):+.4f}, 16/84 {pct(z, 16):+.4f}/{pct(z, 84):+.4f}, '
        f'1/99 {pct(z, 1):+.4f}/{pct(z, 99):+.4f}')
    log('  ZP median by G (native):')
    for lo, hi in [(6, 10), (10, 12), (12, 13), (13, 14), (14, 15), (15, 16),
                   (16, 17), (17, 18), (18, 19), (19, 21)]:
        m = valid & (gmag >= lo) & (gmag < hi)
        if m.any():
            log(f'    {lo:4.0f}-{hi:<4.0f} N={m.sum():>9,}  median {np.median(zp[m]):+.4f}  '
                f'16/84 {pct(zp[m], 16):+.4f}/{pct(zp[m], 84):+.4f}')

    # 2. inflation
    fa = np.where(hasg, f_eb21(np.where(hasg, gmag, 15.0)), 1.0)
    fb = np.where(hasg & (ruwe > 1.25),
                  np.maximum(fa, f_eb25(ruwe, plx_c, np.where(hasg, gmag, 15.0))),
                  fa)
    eplx_a, eplx_b = eplx * fa, eplx * fb
    snr0, snra, snrb = plx / eplx, plx_c / eplx_a, plx_c / eplx_b
    snr_flag = (np.where(snra < 5, SNR_A, 0) | np.where(snrb < 5, SNR_B, 0)).astype(np.uint8)

    log('\n--- 2. uncertainty inflation ---')
    log(f'  f_A (El-Badry+21): median {np.median(fa):.3f}, range {fa.min():.3f}-{fa.max():.3f}')
    m = ruwe > 1.25
    log(f'  ruwe > 1.25: {m.sum():,} ({100 * m.mean():.2f} per cent); '
        f'f_B there median {np.median(fb[m]):.3f}, range {fb[m].min():.3f}-{fb[m].max():.3f}')
    log(f'  archive plx/sigma: median {np.median(snr0):.1f}, min {snr0.min():.3f}')
    log(f'  corrected plx/sigma (A): median {np.median(snra):.1f}')
    log(f'  zero point alone raises plx/sigma for {np.sum(plx_c > plx):,} '
        f'and lowers it for {np.sum(plx_c < plx):,}')
    for lab, s in [('zero point only', plx_c / eplx), ('A', snra), ('B', snrb)]:
        k = s < 5
        log(f'  plx/sigma < 5 after correction [{lab}]: {k.sum():,} '
            f'({100 * k.mean():.2f} per cent); < 4: {np.sum(s < 4):,}; < 3: {np.sum(s < 3):,}')

    # 3. distances
    dmed = 1000.0 * weiler_quantile(plx_c, eplx_a, 0.5)
    dlo = 1000.0 * weiler_quantile(plx_c, eplx_a, norm.cdf(-1))
    dhi = 1000.0 * weiler_quantile(plx_c, eplx_a, norm.cdf(1))
    inv = 1000.0 / plx_c
    log('\n--- 3. distances (Weiler 2025 median, corrected plx, sigma variant A) ---')
    rel = dmed / inv - 1
    log(f'  Weiler median vs 1/plx_corr: max |rel diff| {np.nanmax(np.abs(rel)):.2e}')
    log(f'  new: median {np.median(dmed):,.0f} pc, IQR {pct(dmed, 25):,.0f}-{pct(dmed, 75):,.0f}, '
        f'95th {pct(dmed, 95):,.0f}, 99th {pct(dmed, 99):,.0f}, min {dmed.min():.1f}, '
        f'max {dmed.max():,.0f}')
    log(f'  old: median {np.median(dist0):,.0f} pc, IQR {pct(dist0, 25):,.0f}-{pct(dist0, 75):,.0f}, '
        f'95th {pct(dist0, 95):,.0f}, 99th {pct(dist0, 99):,.0f}, min {dist0.min():.1f}, '
        f'max {dist0.max():,.0f}')
    for lim in (5000, 10000):
        log(f'  beyond {lim / 1000:.0f} kpc: old {100 * np.mean(dist0 > lim):.2f}, '
            f'new {100 * np.mean(dmed > lim):.2f} per cent')
    dd = dmed / dist0 - 1
    log(f'  d_new/d_old - 1: median {np.median(dd):+.4f}, 16/84 {pct(dd, 16):+.4f}/{pct(dd, 84):+.4f}, '
        f'1/99 {pct(dd, 1):+.4f}/{pct(dd, 99):+.4f}')
    log(f'  |change| > 5 per cent: {np.sum(np.abs(dd) > 0.05):,} ({100 * np.mean(np.abs(dd) > 0.05):.1f}); '
        f'> 10: {np.sum(np.abs(dd) > 0.10):,} ({100 * np.mean(np.abs(dd) > 0.10):.2f})')
    dM = 5 * np.log10(dmed / dist0)
    log(f'  Delta M_G = 5 log(d_new/d_old): median {np.median(dM):+.3f}, 1/99 '
        f'{pct(dM, 1):+.3f}/{pct(dM, 99):+.3f} mag')
    log('  by archive parallax:')
    log('    plx (mas)      N        dd/d med   16/84            rel. interval half-width med')
    hw = (dhi - dlo) / 2 / dmed
    for lo, hi in [(0, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1), (1, 2), (2, 100)]:
        m = (plx >= lo) & (plx < hi)
        log(f'    {lo:4.1f}-{hi:<5.1f} {m.sum():>9,}  {np.median(dd[m]):+.4f}   '
            f'{pct(dd[m], 16):+.4f}/{pct(dd[m], 84):+.4f}   {np.median(hw[m]):.3f}')

    log('\n--- 4. comparison with Bailer-Jones et al. (2021) ---')
    hb = np.isfinite(bj)
    log(f'  r_med_geo available: {hb.sum():,}; r_med_photogeo: {np.isfinite(bjp).sum():,}')
    log('    plx (mas)      N       BJgeo/d_old  BJgeo/d_new  (median; 16/84 of new)')
    for lo, hi in [(0, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1), (1, 2), (2, 100)]:
        m = hb & (plx >= lo) & (plx < hi)
        ro, rn = bj[m] / dist0[m], bj[m] / dmed[m]
        log(f'    {lo:4.1f}-{hi:<5.1f} {m.sum():>9,}   {np.median(ro):.4f}      {np.median(rn):.4f}  '
            f'{pct(rn, 16):.4f}/{pct(rn, 84):.4f}')

    np.savez_compressed(
        OUT, source_id=sid, zpt=zp.astype(np.float32), zp_flag=zp_flag,
        parallax_corr=plx_c, parallax_error_a=eplx_a.astype(np.float32),
        parallax_error_b=eplx_b.astype(np.float32),
        dist=dmed, dist_lo=dlo, dist_hi=dhi, snr_flag=snr_flag)
    log(f'\nwrote {OUT}')
    with open(STATS, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'wrote {STATS}')


if __name__ == '__main__':
    main()
