from pathlib import Path

import numpy as np


SOFR_WORKBOOK = Path(__file__).with_name("USD_SOFR_VCUB_2026-11-20.xlsx")


def _term_months(label):
    import re
    match = re.fullmatch(r"(\d+)\s*(M|MO|MOS|MONTHS?|Y|YR|YRS|YEARS?)", str(label).strip(), re.I)
    if not match:
        return None
    number, unit = match.groups()
    return int(number) * (1 if unit.upper().startswith("M") else 12)


def load_market(workbook, expiry, tenor, forward_override=None):
    """Read one absolute-strike smile. F0, K are decimals; quoted normal IVs are annual bp."""
    from contextlib import closing
    from numbers import Real
    from openpyxl import load_workbook
    import warnings

    term, swap = _term_months(expiry), _term_months(tenor)
    if not term or not swap:
        raise ValueError("Use positive expiry and tenor labels such as '3M', '20Y' or '10Yr'.")
    with closing(load_workbook(workbook, read_only=True, data_only=True)) as book:
        sheets = { _term_months(s[7:-1]): s for s in book.sheetnames
                   if s.lower().startswith("expiry(") and s.endswith(")") }
        if term not in sheets:
            raise ValueError(f"No absolute-strike smile sheet for expiry {expiry}.")
        rows = iter(book[sheets[term]].values)
        header = next(rows)
        matches = [r for r in rows if _term_months(r[0]) == swap]
        if len(matches) != 1 or header.count("ATM") != 1:
            raise ValueError(f"Need one {tenor} smile row and one ATM column in {sheets[term]}.")
        row = matches[0]
        summary = list(book["strike"].values)

    atm_vol = row[header.index("ATM")]
    if not isinstance(atm_vol, Real) or not np.isfinite(atm_vol) or atm_vol <= 0:
        raise ValueError("The selected smile needs a positive finite ATM normal IV in bp.")
    columns = [j for j, h in enumerate(summary[0]) if _term_months(h) == swap]
    vol_rows = [i for i, r in enumerate(summary) if _term_months(r[0]) == term and r[1] == "Vol"]
    forward = None
    if len(columns) == 1 and len(vol_rows) == 1:
        j, i = columns[0], vol_rows[0]
        if i + 1 >= len(summary) or summary[i+1][1] != "Strike":
            raise ValueError(f"Missing matching Strike row below the {expiry} Vol row.")
        table_atm, table_fwd = summary[i][j], summary[i+1][j]
        if table_atm is not None and not np.isclose(table_atm, atm_vol, rtol=0, atol=1e-8):
            raise ValueError("ATM quotes disagree between the expiry sheet and the strike sheet.")
        if isinstance(table_fwd, Real) and np.isfinite(table_fwd):
            forward = float(table_fwd) / 100.0  # 4.41 in this tab means 4.41 percent.
    elif len(columns) > 1 or len(vol_rows) > 1:
        raise ValueError("The strike table has ambiguous forward lookup keys.")
    if forward_override is not None:
        forward = float(forward_override)
    if forward is None or not np.isfinite(forward):
        raise ValueError(f"No finite F0 for {expiry} x {tenor}. Supply forward_override in decimal rate units.")

    quotes = {}
    for k, v in zip(header[1:], row[1:]):
        if k == "ATM" or v is None:
            continue
        if not isinstance(k, Real) or not isinstance(v, Real) or not np.isfinite([k,v]).all() or v <= 0:
            raise ValueError(f"Invalid absolute strike/normal IV pair: {k!r}, {v!r}.")
        if np.isclose(k, forward, atol=1e-12, rtol=0):
            if not np.isclose(v, atm_vol, atol=1e-8, rtol=0):
                warnings.warn(f"Rounded F0={forward:g} coincides with absolute K={k:g}. "
                              f"Using the explicit ATM {atm_vol:g} bp once; the same-strike column "
                              f"quotes {v:g} bp. A more precise forward_override can separate them.",
                              stacklevel=2)
            continue
        if k in quotes:
            raise ValueError(f"Duplicate non-ATM strike {k:g} on the expiry sheet.")
        quotes[float(k)] = float(v)
    quotes[forward] = float(atm_vol)
    strikes = np.array(sorted(quotes))
    vols_bp = np.array([quotes[k] for k in strikes])
    return term/12.0, forward, strikes, vols_bp, int(np.searchsorted(strikes, forward))
