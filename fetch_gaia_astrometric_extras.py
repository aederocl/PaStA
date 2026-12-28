#!/usr/bin/env python3
"""Fetch the Gaia DR3 columns that the released PaStA table does not carry.

Referee 1 (aa62784-26, point 1a) asks for the Lindegren et al. (2021)
parallax zero point, parallax-uncertainty inflation and a better distance
estimator.  The zero-point recipe needs phot_g_mean_mag (native Gaia
system), nu_eff_used_in_astrometry, pseudocolour, ecl_lat and
astrometric_params_solved, none of which are in pasta1_public.fits.  The
sky-dependent RUWE threshold of Castro-Ginard et al. (2024) needs the
Gaia position, which we also take here at the Gaia reference epoch.

Method
------
The 9,705,879 source_ids of pasta1_public.fits are uploaded to the ESA
Gaia archive in chunks and joined to gaiadr3.gaia_source, with a LEFT
OUTER JOIN to external.gaiaedr3_distance (Bailer-Jones et al. 2021), so
that a source without a BJ21 distance is kept with nulls rather than
silently dropped.

Since archive release 2026-10-14 an anonymous query returns at most
50,000 rows (measured: a 500,000-row upload is accepted whole, but a
TOP 60000 select on it returns 50,000).  The chunk size is therefore
50,000.  Each chunk is written to gaia_extras_chunks/ and skipped if
already present, so the script resumes after an interruption.  A chunk
whose row count differs from its upload is an error, not a warning.

The final table gaia_extras.fits is sorted to the row order of
pasta1_public.fits and the script checks that source_id agrees row by
row, that it is unique, and that no source is missing.

Usage:  python3 fetch_gaia_astrometric_extras.py [--assemble-only]
"""
import os
import sys
import time

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

PUBLIC = 'pasta1_public.fits'
CHUNKDIR = 'gaia_extras_chunks'
OUT = 'gaia_extras.fits'
CHUNK = 50_000

QUERY = """SELECT u.source_id, g.phot_g_mean_mag, g.nu_eff_used_in_astrometry,
 g.pseudocolour, g.ecl_lat, g.astrometric_params_solved, g.ra, g.dec,
 d.r_med_geo, d.r_lo_geo, d.r_hi_geo,
 d.r_med_photogeo, d.r_lo_photogeo, d.r_hi_photogeo
FROM tap_upload.ids AS u
JOIN gaiadr3.gaia_source AS g ON g.source_id = u.source_id
LEFT OUTER JOIN external.gaiaedr3_distance AS d ON d.source_id = u.source_id"""


def fetch(ids):
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    os.makedirs(CHUNKDIR, exist_ok=True)
    nchunk = (ids.size + CHUNK - 1) // CHUNK
    for k in range(nchunk):
        out = os.path.join(CHUNKDIR, f'chunk_{k:04d}.fits')
        if os.path.exists(out):
            continue
        sub = ids[k * CHUNK:(k + 1) * CHUNK]
        up = os.path.join(CHUNKDIR, 'upload.xml')
        Table({'source_id': sub}).write(up, format='votable',
                                        tabledata_format='binary2',
                                        overwrite=True)
        for attempt in range(5):
            try:
                t0 = time.time()
                job = Gaia.launch_job_async(QUERY, upload_resource=up,
                                            upload_table_name='ids',
                                            verbose=False)
                r = job.get_results()
                break
            except Exception as exc:
                print(f'chunk {k}: attempt {attempt + 1} failed: {exc}',
                      flush=True)
                time.sleep(30 * (attempt + 1))
        else:
            sys.exit(f'chunk {k}: giving up')
        if len(r) != sub.size:
            sys.exit(f'chunk {k}: {len(r)} rows returned for {sub.size} '
                     'uploaded -- row cap or missing sources')
        r.write(out, overwrite=True)
        print(f'chunk {k + 1}/{nchunk}: {len(r)} rows, '
              f'{time.time() - t0:.1f} s', flush=True)


def assemble(ids):
    files = sorted(f for f in os.listdir(CHUNKDIR) if f.startswith('chunk_'))
    t = vstack([Table.read(os.path.join(CHUNKDIR, f)) for f in files])
    t.sort('source_id')
    sid = np.asarray(t['source_id'], dtype=np.int64)
    if np.unique(sid).size != sid.size:
        sys.exit('duplicate source_id in fetched table')
    pos = np.searchsorted(sid, ids)
    pos[pos == sid.size] = 0
    missing = sid[pos] != ids
    if missing.any():
        sys.exit(f'{missing.sum()} PaStA sources missing from the fetch')
    t = t[pos]
    assert np.array_equal(np.asarray(t['source_id'], dtype=np.int64), ids)
    t.meta['COMMENT'] = ['Gaia DR3 columns for pasta1_public.fits, '
                         'row-aligned; fetched by '
                         'fetch_gaia_astrometric_extras.py']
    t.write(OUT, overwrite=True)
    print(f'{OUT}: {len(t)} rows, row-aligned with {PUBLIC}')
    for c in ('nu_eff_used_in_astrometry', 'pseudocolour', 'r_med_geo',
              'r_med_photogeo'):
        col = t[c]
        nnull = int(np.ma.count_masked(col)) if hasattr(col, 'mask') else \
            int(np.isnan(np.asarray(col, float)).sum())
        print(f'  {c}: {nnull} null')
    aps = np.asarray(t['astrometric_params_solved'])
    for v in np.unique(aps):
        print(f'  astrometric_params_solved = {v}: {(aps == v).sum()}')


if __name__ == '__main__':
    with fits.open(PUBLIC, memmap=True) as h:
        ids = np.asarray(h[1].data['source_id'], dtype=np.int64)
    if '--assemble-only' not in sys.argv:
        fetch(ids)
    assemble(ids)
