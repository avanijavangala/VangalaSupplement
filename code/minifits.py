"""
Minimal FITS binary-table reader. Written because astropy is not installable in
this container and the project venv on the device points at a framework Python
outside the shared folder.

Supports the subset the K2 and TESS light-curve products use: BINTABLE
extensions with scalar columns of type L, B, I, J, K, E, D, A, with TSCALn and
TZEROn applied when present. Verified against the known row counts and time
ranges of the files it is used on.
"""
import numpy as np

CARD = 80
BLOCK = 2880
_DT = {"L": ">i1", "B": ">u1", "I": ">i2", "J": ">i4", "K": ">i8",
       "E": ">f4", "D": ">f8"}


def _cards(buf, off):
    """Read an 80-char-card header starting at off; return (dict, new_off)."""
    hdr, raw = {}, []
    while True:
        block = buf[off:off + BLOCK]
        if len(block) < BLOCK:
            raise EOFError("truncated FITS header")
        off += BLOCK
        done = False
        for i in range(0, BLOCK, CARD):
            card = block[i:i + CARD].decode("ascii", "replace")
            raw.append(card)
            key = card[:8].strip()
            if key == "END":
                done = True
                break
            if card[8:10] != "= ":
                continue
            val = card[10:].split("/")[0].strip()
            if val.startswith("'"):
                val = val.strip("'").strip()
            elif val in ("T", "F"):
                val = (val == "T")
            else:
                try:
                    val = int(val)
                except ValueError:
                    try:
                        val = float(val.replace("D", "E"))
                    except ValueError:
                        pass
            hdr[key] = val
        if done:
            break
    return hdr, off


def read_bintables(path):
    """Return a list of (header, {column_name: ndarray}) for each BINTABLE."""
    with open(path, "rb") as fh:
        buf = fh.read()
    out, off = [], 0
    # primary header
    hdr, off = _cards(buf, 0)
    npix = 0
    if hdr.get("NAXIS", 0):
        npix = 1
        for a in range(1, hdr["NAXIS"] + 1):
            npix *= hdr.get(f"NAXIS{a}", 0)
        nbytes = npix * abs(hdr.get("BITPIX", 8)) // 8
        off += ((nbytes + BLOCK - 1) // BLOCK) * BLOCK

    while off < len(buf):
        try:
            hdr, off = _cards(buf, off)
        except EOFError:
            break
        nrow = hdr.get("NAXIS2", 0)
        rowlen = hdr.get("NAXIS1", 0)
        nbytes = nrow * rowlen
        if hdr.get("XTENSION", "").strip().upper() != "BINTABLE":
            off += ((nbytes + BLOCK - 1) // BLOCK) * BLOCK
            continue

        dtype, names = [], []
        for i in range(1, hdr.get("TFIELDS", 0) + 1):
            tform = str(hdr.get(f"TFORM{i}", "")).strip()
            name = str(hdr.get(f"TTYPE{i}", f"col{i}")).strip()
            rep, code = "", tform[-1:]
            j = 0
            while j < len(tform) and tform[j].isdigit():
                rep += tform[j]
                j += 1
            code = tform[j:j + 1]
            n = int(rep) if rep else 1
            if code == "A":
                dtype.append((name, f"S{n}"))
            elif code in _DT:
                dtype.append((name, _DT[code], (n,)) if n > 1 else (name, _DT[code]))
            else:                       # unsupported: skip as raw bytes
                dtype.append((name, f"V{n}"))
            names.append(name)

        rec = np.frombuffer(buf[off:off + nbytes], dtype=np.dtype(dtype), count=nrow)
        cols = {}
        for i, nm in enumerate(names, start=1):
            try:
                a = np.array(rec[nm])
            except Exception:
                continue
            if a.dtype.kind in "iub":
                a = a.astype(np.float64)
                scal = hdr.get(f"TSCAL{i}")
                zero = hdr.get(f"TZERO{i}")
                if scal is not None:
                    a = a * float(scal)
                if zero is not None:
                    a = a + float(zero)
            cols[nm] = a
        out.append((hdr, cols))
        off += ((nbytes + BLOCK - 1) // BLOCK) * BLOCK
    return out


def light_curve(path, prefer=("FCOR", "PDCSAP_FLUX", "FRAW", "SAP_FLUX", "FLUX")):
    """Return (time, flux, flux_err, quality) from the first usable BINTABLE."""
    for hdr, cols in read_bintables(path):
        up = {k.upper(): k for k in cols}
        tkey = next((k for k in ("TIME", "T", "BJD", "BJD_TDB") if k in up), None)
        if tkey is None:
            continue
        t = np.asarray(cols[up[tkey]], float).ravel()
        fl = None
        for cand in prefer:
            if cand in up:
                fl = np.asarray(cols[up[cand]], float).ravel()
                used = cand
                break
        if fl is None or len(fl) != len(t):
            continue
        e = (np.asarray(cols[up["FLUX_ERR"]], float).ravel()
             if "FLUX_ERR" in up else np.full_like(t, np.nan))
        q = (np.asarray(cols[up["QUALITY"]], float).ravel()
             if "QUALITY" in up else np.zeros_like(t))
        if len(e) != len(t):
            e = np.full_like(t, np.nan)
        if len(q) != len(t):
            q = np.zeros_like(t)
        return t, fl, e, q, used
    raise RuntimeError(f"no usable light-curve table in {path}")
