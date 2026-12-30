"""Read Bruker ParaVision 360 parameter files (method, acqp) and raw data (rawdata.job0/job1).

    from bruker_io import read_params, read_raw
    meth = read_params('E7/method')
    acqp = read_params('E7/acqp')
    k0   = read_raw('E7/rawdata.job0', meth)          # [Ns, Nc, Ne, Np]  complex
    k1   = read_raw('E7/rawdata.job1', meth, job=1)   # [Ns, Nc, Ne, 8]   RING spokes
"""
import re
import numpy as np

_NUM = re.compile(r'^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$')


def _value(tok):
    """one token: number if it looks like one, otherwise the text itself"""
    if _NUM.match(tok):
        f = float(tok)
        return int(f) if re.fullmatch(r'[+-]?\d+', tok) else f
    return tok


def _expand(body):
    """split an array body into values, expanding run-length @n*(x)"""
    out = []
    for tok in re.findall(r'@\d+\*\([^)]*\)|<[^>]*>|\S+', body):
        m = re.fullmatch(r'@(\d+)\*\(([^)]*)\)', tok)
        if m:
            out += [_value(m.group(2).strip())] * int(m.group(1))
        else:
            out.append(tok[1:-1] if tok.startswith('<') else _value(tok))
    return out


def read_params(path):
    """JCAMP-DX file -> dict. Scalars as int/float/str, arrays as numpy arrays
    in their stated shape, strings without <>, structs '( ... )' as raw text."""
    txt = open(path, encoding='latin-1').read()
    params = {}
    for name, raw in re.findall(r'^##\$([^=]+)=(.*?)(?=^##|^\$\$|\Z)', txt, re.S | re.M):
        raw = raw.strip()
        dims = re.match(r'^\(\s*([\d,\s]+)\)\s*\n(.*)$', raw, re.S)
        if dims:                                           # array: "( 2, 3 )" newline body
            shape = [int(d) for d in dims.group(1).split(',')]
            body = dims.group(2).replace('\n', ' ')
            if body.lstrip().startswith('<') and len(shape) == 1:   # one string, size = max length
                params[name] = re.sub(r'^<|>$', '', body.strip())
                continue
            vals = _expand(body)
            if all(isinstance(v, (int, float)) for v in vals) and len(vals) == int(np.prod(shape)):
                params[name] = np.array(vals).reshape(shape)
            else:
                params[name] = vals                          # strings or structs, as a list
        elif raw.startswith('<') and raw.endswith('>'):
            params[name] = raw[1:-1]
        else:
            params[name] = _value(raw) if ' ' not in raw else raw   # scalar, enum or struct text
    return params


def read_raw(path, meth, job=0, dtype='<i4'):
    """rawdata.jobN -> complex array [Ns, Nc, Ne, Nspokes] (MATLAB order).
    Ns = samples per spoke from the file size; job 1 = RING spokes (RingAngleList)."""
    r = np.fromfile(path, dtype=dtype).astype(np.float64)
    x = r[0::2] + 1j * r[1::2]
    Nc = int(meth['PVM_EncNReceivers'])
    Ne = int(meth['NEchoRad'])
    nS = len(meth['RingAngleList']) if job == 1 else int(meth['NPro'])
    Ns = x.size // (Nc * Ne * nS)
    if Ns * Nc * Ne * nS != x.size:
        raise ValueError(f'{path}: {x.size} points do not fit {nS} spokes x {Ne} echoes x {Nc} coils')
    # file order: samples fastest, then coils, echoes, spokes
    return x.reshape(nS, Ne, Nc, Ns).transpose(3, 2, 1, 0)
