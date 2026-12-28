"""
Derive the publishable PaStA Paper I table from pasta1_internal.fits.

Publishable table keeps only:
  - a single coordinate pair, at the Gaia reference epoch (J2016.0) --
    the GALEX/AllWISE-specific epoch flavours were for internal
    crossmatch QC only and are dropped here.
  - magnitudes in the AB system only, for every band (AB is the
    physical system that maps directly onto Jy via F_nu = 3631 * 10^(-0.4*AB)).
  - parallax, proper motions, ruwe, distance, quality/variability flags,
    and the outlier flag.

No atmospheric parameters (Teff, logg, [Fe/H], extinction, AP_origin):
those live in Morgan's Paper II table, keyed on source_id + coordinates.

Run build_pasta1_internal.py first to produce pasta1_internal.fits.

Metadata
--------
The released file is self-describing: every column carries a unit and a
description, and the primary header records the provenance, the epoch, the
photometric system, the selection criteria and the null conventions. This
matters because the whole point of the released table is that it is
harmonised, and a bare FITS file does not say so anywhere -- a reader who
downloads it without the paper beside them would have no way to know that
the magnitudes are AB rather than the native systems, or that a W3 or W4
magnitude with a null uncertainty is an upper limit rather than a
measurement.

Two modes:

    python make_pasta1_public.py
        Full derivation from pasta1_internal.fits.

    python make_pasta1_public.py --annotate
        Apply the metadata to an existing pasta1_public.fits without
        re-deriving it. Header-only: the data are streamed through
        untouched, so this needs no more memory than a file copy. Used to
        annotate the released file in place rather than rebuilding a 3.5 GB
        intermediate.

The AllWISE flag descriptions below are taken verbatim from the VizieR
ReadMe of II/328 (allwise), not from memory.

Version 1.1 (referee 1, aa62784-26)
-----------------------------------
v1.0 took ra_2016/dec_2016 from pasta1_internal.fits, where they had been
recovered by inverting the epoch transform ASSUMED to have built raj2000/
dej2000 in pasta.fits. The transform actually used was ra + 16 pmra and
dec + 16 pmra (wrong sign, and pmra in Dec), so the v1.0 positions were
ra + 32 pmra and dec + 16 (pmra + pmdec): median 0.16 arcsec off Gaia,
up to 7 arcsec (measured 2026-10-23 and 2026-11-10, zero residual).
v1.1 takes ra/dec straight from the Gaia archive (gaia_extras.fits,
row-aligned, written by fetch_gaia_astrometric_extras.py).

v1.1 also adds, all row-aligned and checked on source_id:
  - corrected parallax, zero point, inflated uncertainty and Weiler (2025)
    distance with its 16/84 interval, from distances_v2.npz
    (make_corrected_distances.py); `distance` is now that median, not
    1000/parallax;
  - the local RUWE threshold of Castro-Ginard et al. (2024), with
    crowding, from gaiaunlimited. The selection stays ruwe < 1.4;
  - outlier_flag from outlier_flag.npz, matched on source_id, rather than
    the copy in pasta1_internal.fits. The flag depends on the distances, so
    the build is run twice: once to put the new distances in, then
    make_sed_regions.py and make_outlier_flag.py, then again.
The cross-match itself is unchanged in v1.1: the same 9,705,879 sources
and the same counterparts.
"""
import os
import shutil
import sys
import time

import numpy as np
from astropy.io import fits
from astropy.io.fits.convenience import table_to_hdu
from astropy.table import Table

INPUT_FITS = "pasta1_internal.fits"
EXTRAS_FITS = "gaia_extras.fits"
DISTANCES_NPZ = "distances_v2.npz"
OUTLIER_FLAG_NPZ = "outlier_flag.npz"
OUTPUT_FITS = "pasta1_public.fits"
EXTNAME = "PASTA"
VERSION = "1.1"

AB_BANDS = ["FUV", "NUV", "G", "BP", "RP", "W1", "W2", "W3", "W4", "J", "H", "Ks"]

FLAG_COLS = [
    "phot_variable_flag", "non_single_star", "has_xp_sampled",
    "has_epoch_photometry", "var", "qpm", "qph", "fdet", "outlier_flag",
]

# Which survey each band comes from, for the column descriptions.
BAND_SURVEY = {
    "FUV": "GALEX AIS", "NUV": "GALEX AIS",
    "G": "Gaia DR3", "BP": "Gaia DR3", "RP": "Gaia DR3",
    "W1": "AllWISE", "W2": "AllWISE", "W3": "AllWISE", "W4": "AllWISE",
    "J": "2MASS", "H": "2MASS", "Ks": "2MASS",
}

# name -> (unit, description).  Bands are added programmatically below.
COLUMN_META = {
    "source_id": ("", "Gaia DR3 source identifier"),
    "ra_2016": ("deg", "Right ascension, ICRS, at epoch J2016.0"),
    "dec_2016": ("deg", "Declination, ICRS, at epoch J2016.0"),
    "ra_error": ("mas", "Standard error of right ascension"),
    "dec_error": ("mas", "Standard error of declination"),
    "parallax": ("mas", "Gaia DR3 absolute stellar parallax"),
    "parallax_error": ("mas", "Standard error of parallax"),
    "PMRA": ("mas/yr", "Proper motion in RA, mu_alpha* = mu_alpha cos(delta)"),
    "PMRA_ERROR": ("mas/yr", "Standard error of PMRA"),
    "PMDEC": ("mas/yr", "Proper motion in declination"),
    "PMDEC_ERROR": ("mas/yr", "Standard error of PMDEC"),
    "ruwe": ("", "Gaia DR3 renormalised unit weight error (selection: <1.4)"),
    "ruwe_thr_local": ("", "Local RUWE threshold, Castro-Ginard+2024, with crowding"),
    "parallax_zp": ("mas", "Parallax zero point, Lindegren+2021 (0 where zp_flag>0)"),
    "parallax_corr": ("mas", "Corrected parallax, parallax - parallax_zp"),
    "parallax_error_corr": ("mas", "Inflated parallax error, El-Badry+2021 Eq. 16"),
    "distance": ("pc", "Distance, median of Weiler (2025) posterior, corrected parallax"),
    "distance_lo": ("pc", "Distance, 15.87th percentile of the same posterior"),
    "distance_hi": ("pc", "Distance, 84.13th percentile of the same posterior"),
    "zp_flag": ("", "0 ok; 1 outside Lindegren+2021 range, uncorrected; 3 same, no G"),
    "plx_snr_flag": ("", "Corrected plx/err<5: 0 no; 2 El-Badry 2025 bound only; 3 also +2021"),
    "phot_variable_flag": ("", "Gaia DR3 photometric variability flag"),
    "non_single_star": ("", "Gaia DR3 non-single-star flag (1 astrom, 2 spec, 4 ecl)"),
    "has_xp_sampled": ("", "Gaia DR3 sampled BP/RP spectrum available"),
    "has_epoch_photometry": ("", "Gaia DR3 epoch photometry available"),
    "var": ("", "AllWISE variability flag, one char per band W1-W4 (var_flg)"),
    "qpm": ("", "AllWISE motion estimation quality, format NQDDD (pmcode)"),
    "qph": ("", "AllWISE photometric quality per band W1-W4; U = upper limit"),
    "fdet": ("", "AllWISE bands with w?snr>2, bit-encoded (bits 0-3 = W1-W4)"),
    "outlier_flag": ("", "PaStA photometric outlier flag, 9 bits; see Paper I Table E.1"),
}

for _b in AB_BANDS:
    COLUMN_META[_b] = ("mag", "%s %s magnitude, AB system" % (BAND_SURVEY[_b], _b))
    COLUMN_META["e_" + _b] = ("mag", "Uncertainty on %s" % _b)


PROVENANCE = [
    "",
    "The Panchromatic Stellar Atlas (PaStA), Paper I release.",
    "",
    "A cross-match of Gaia DR3, the GALEX All-sky Imaging Survey and",
    "AllWISE (which carries the 2MASS J, H, Ks photometry), giving twelve",
    "bands from 0.15 to 22 micron for 9,705,879 sources over 26,785 deg^2",
    "(64.9 per cent of the sky).",
    "",
    "HARMONISATION -- the two things that make this table different from",
    "its parent catalogues, and that a bare FITS file would not otherwise",
    "record:",
    "",
    "  1. ONE EPOCH. A single position, at the Gaia DR3 reference epoch",
    "     J2016.0, in the ICRS. The survey-specific positions used during",
    "     the cross-match are not carried through.",
    "  2. ONE PHOTOMETRIC SYSTEM. All twelve bands are AB, so a single",
    "     zero point applies throughout:  F_nu = 3631 Jy * 10^(-0.4 m_AB).",
    "     The native systems (Vega for the eight non-GALEX bands) have",
    "     already been converted; see Paper I, Sect. 3.3 and Table 2.",
    "",
    "SELECTION. Gaia DR3 sources with parallax_over_error > 5 and",
    "ruwe < 1.4, having a GALEX AIS NUV detection. Cross-match radius",
    "0.97 arcsec, nearest neighbour.",
    "",
    "NULL CONVENTIONS -- read this before using W3 or W4.",
    "",
    "  A band counts as MEASURED if, and only if, its uncertainty is",
    "  finite. AllWISE reports a magnitude for undetected sources but sets",
    "  the uncertainty to null, and that magnitude is then a 95 per cent",
    "  confidence UPPER LIMIT, not a measurement (see qph: U). Treating",
    "  those values as detections produces a spurious mid-infrared excess.",
    "  Measured fractions: W3 40.2 per cent, W4 5.3 per cent. W1 and W2",
    "  are essentially complete. NUV is present for every source by",
    "  construction; FUV for only 4.1 per cent.",
    "",
    "  No signal-to-noise cut is applied on top of that, deliberately:",
    "  GALEX and Gaia never null an uncertainty, so cutting there would",
    "  bias the medians high.",
    "",
    "  214 sources have no G and no BP (Gaia astrometry-only sources).",
    "",
    "POSITIONS (v1.1). ra_2016/dec_2016 are the Gaia DR3 archive ra/dec.",
    "In v1.0 they were not: an epoch propagation error displaced them by",
    "a median 0.16 arcsec. Use v1.1 positions only.",
    "",
    "PARALLAX AND DISTANCE (v1.1). parallax and parallax_error are the",
    "archive values, on which the selection was made. parallax_corr",
    "subtracts the Lindegren et al. (2021) zero point (median -0.036 mas);",
    "parallax_error_corr applies the El-Badry et al. (2021) inflation.",
    "distance is the median of the Weiler (2025) posterior for the",
    "corrected parallax, distance_lo/hi its 16th/84th percentiles. At",
    "plx/err > 5 the median equals 1000/parallax_corr to 2e-5. The",
    "selection was not redefined: plx_snr_flag marks sources whose",
    "corrected significance falls below 5.",
    "",
    "RUWE (v1.1). The selection is ruwe < 1.4; ruwe_thr_local gives the",
    "sky-dependent DR3 threshold of Castro-Ginard et al. (2024), always",
    "lower. ruwe > ruwe_thr_local marks a likely non-single photocentre.",
    "",
    "EXTINCTION is NOT applied. Colours and magnitudes are as observed.",
    "Dereddened photometry and atmospheric parameters are the subject of",
    "Paper II (Camargo et al.).",
    "",
]


def build_primary_header():
    """Provenance header for the primary HDU."""
    hdr = fits.Header()
    hdr["ORIGIN"] = ("CEFCA / IAG-USP", "Institutions responsible")
    hdr["CREATOR"] = ("make_pasta1_public.py", "Script that wrote this file")
    hdr["VERSION"] = (VERSION, "PaStA Paper I release version")
    hdr["DATE"] = (time.strftime("%Y-%m-%dT%H:%M:%S"), "File creation date (UTC offset local)")
    hdr["RADESYS"] = ("ICRS", "Astrometric reference frame")
    hdr["EPOCH"] = (2016.0, "Epoch of the tabulated positions (Julian yr)")
    hdr["MAGSYS"] = ("AB", "Photometric system of every magnitude column")
    hdr["NSOURCE"] = (9705879, "Number of sources")
    hdr["REFERENC"] = ("2026A&A...Ederoclite (PaStA I)", "Describing publication")
    hdr["CODEURL"] = ("https://github.com/aederocl/PaStA", "Code repository")
    hdr["CODEDOI"] = ("10.5281/zenodo.22110791", "Code archive (concept DOI)")
    for line in PROVENANCE:
        hdr.add_comment(line)
    return hdr


def apply_column_metadata(hdu):
    """Write TUNIT/TCOMM for every column of `hdu`, plus EXTNAME.

    Operates on the header only, so the data are never touched.
    """
    hdu.header["EXTNAME"] = EXTNAME
    missing = []
    for i, col in enumerate(hdu.columns, start=1):
        meta = COLUMN_META.get(col.name)
        if meta is None:
            missing.append(col.name)
            continue
        unit, description = meta
        if unit:
            hdu.header["TUNIT%d" % i] = (unit, "")
        hdu.header["TCOMM%d" % i] = (description, "")
    if missing:
        raise SystemExit("No metadata defined for columns: %s" % ", ".join(missing))
    return hdu


def annotate_existing(path=OUTPUT_FITS):
    """Add the metadata to an existing file, without re-deriving it."""
    if not os.path.exists(path):
        raise SystemExit("%s not found" % path)
    tmp = path + ".annotated.tmp"
    print("Annotating %s (header only; data streamed through) ..." % path)
    with fits.open(path, memmap=True) as hdul:
        hdu = apply_column_metadata(hdul[1])
        primary = fits.PrimaryHDU(header=build_primary_header())
        print("  writing %s ..." % tmp)
        fits.HDUList([primary, hdu]).writeto(tmp, overwrite=True)
    print("  replacing %s ..." % path)
    shutil.move(tmp, path)
    print("Done.")


def main():
    print("Reading %s ..." % INPUT_FITS)
    t = Table.read(INPUT_FITS)
    print("  {:,} rows".format(len(t)))

    sid = np.asarray(t["source_id"], dtype=np.int64)

    print("Reading %s (Gaia archive positions) ..." % EXTRAS_FITS)
    with fits.open(EXTRAS_FITS, memmap=True) as h:
        x = h[1].data
        if not np.array_equal(np.asarray(x["source_id"], dtype=np.int64), sid):
            raise SystemExit("%s is not row-aligned with %s" % (EXTRAS_FITS, INPUT_FITS))
        ra = np.asarray(x["ra"], dtype=np.float64)
        dec = np.asarray(x["dec"], dtype=np.float64)

    print("Reading %s ..." % DISTANCES_NPZ)
    dz = np.load(DISTANCES_NPZ)
    if not np.array_equal(dz["source_id"], sid):
        raise SystemExit("%s is not row-aligned with %s" % (DISTANCES_NPZ, INPUT_FITS))

    print("Querying the Castro-Ginard et al. (2024) RUWE thresholds ...")
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from gaiaunlimited.selectionfunctions.binaries import \
        BinarySystemsSelectionFunction
    thr = BinarySystemsSelectionFunction().query_RUWE(
        SkyCoord(ra * u.deg, dec * u.deg), crowding=True)

    print("Reading %s ..." % OUTLIER_FLAG_NPZ)
    fz = np.load(OUTLIER_FLAG_NPZ)
    order = np.argsort(fz["source_id"])
    pos = order[np.searchsorted(fz["source_id"], sid, sorter=order)]
    if not np.array_equal(fz["source_id"][pos], sid):
        raise SystemExit("%s does not cover every source" % OUTLIER_FLAG_NPZ)
    flag = fz["flag"][pos].astype(np.uint16)

    out = Table()
    out["source_id"] = t["source_id"]
    out["ra_2016"] = ra
    out["dec_2016"] = dec
    out["ra_error"] = t["ra_error"]
    out["dec_error"] = t["dec_error"]

    out["parallax"] = t["parallax"]
    out["parallax_error"] = t["parallax_error"]
    out["PMRA"] = t["PMRA"]
    out["PMRA_ERROR"] = t["PMRA_ERROR"]
    out["PMDEC"] = t["PMDEC"]
    out["PMDEC_ERROR"] = t["PMDEC_ERROR"]
    out["ruwe"] = t["ruwe"]
    out["ruwe_thr_local"] = np.asarray(thr, dtype=np.float32)
    out["parallax_zp"] = dz["zpt"]
    out["parallax_corr"] = dz["parallax_corr"]
    out["parallax_error_corr"] = dz["parallax_error_a"]
    out["distance"] = dz["dist"]
    out["distance_lo"] = dz["dist_lo"]
    out["distance_hi"] = dz["dist_hi"]
    out["zp_flag"] = dz["zp_flag"]
    out["plx_snr_flag"] = dz["snr_flag"]

    for band in AB_BANDS:
        out[band] = t["%s_ab" % band]
        out["e_%s" % band] = t["e_%s" % band]

    for col in FLAG_COLS:
        out[col] = flag if col == "outlier_flag" else t[col]

    print("Writing %s (%d columns, all magnitudes AB) ..." % (OUTPUT_FITS, len(out.colnames)))
    hdu = apply_column_metadata(table_to_hdu(out))
    primary = fits.PrimaryHDU(header=build_primary_header())
    fits.HDUList([primary, hdu]).writeto(OUTPUT_FITS, overwrite=True)
    print("Done.")


if __name__ == "__main__":
    if "--annotate" in sys.argv[1:]:
        annotate_existing()
    else:
        main()
