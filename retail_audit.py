"""Online Retail audit. Run python retail_audit.py --help for usage.

Author: Shivam S Garg | UCI Online Retail (D. Chen, 2015), CC BY 4.0.
Output tables are aggregates. No customer identifiers are exported.
"""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen
import zipfile
from io import BytesIO

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
SHA = "43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d"
FIELDS = ["InvoiceNo", "StockCode", "Description", "Quantity",
          "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
KEYS = ["CustomerID", "StockCode"]


def fetch(path):
    """Fetch the public workbook on explicit request, with a hash check."""
    if path.exists():
        raise FileExistsError(f"{path} already exists. Pass the path directly.")
    with urlopen(URL, timeout=180) as response:
        with zipfile.ZipFile(BytesIO(response.read())) as z:
            raw = z.read("Online Retail.xlsx")
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("The UCI workbook differs from the study version.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def load(path):
    """Only use the original eight fields. Ignore exported indexes and totals."""
    dtype = {k: "string" for k in ["InvoiceNo", "CustomerID", "StockCode"]}
    if path.suffix.lower() == ".xlsx":
        return pd.read_excel(path, usecols=FIELDS, dtype=dtype, engine="openpyxl")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=FIELDS, dtype=dtype, encoding="utf-8-sig")
    raise ValueError("Use UCI's workbook or a UTF-8 CSV with ISO dates.")


def prepare(raw):
    """Preserve source order. Reject bad dates or unexpected numeric precision."""
    d = raw[FIELDS].copy()
    for k in ["InvoiceNo", "CustomerID", "StockCode", "Country", "Description"]:
        d[k] = d[k].astype("string")
        d.loc[d[k].str.strip().eq("").fillna(False), k] = pd.NA
    d["CustomerID"] = d.CustomerID.str.replace(r"^([0-9]+)\.0$", r"\1", regex=True)
    d["InvoiceDate"] = pd.to_datetime(d.InvoiceDate, errors="raise")
    for k in ["UnitPrice", "Quantity"]:
        d[k] = pd.to_numeric(d[k], errors="raise")
    if d.empty or d[["InvoiceDate", "StockCode", "InvoiceNo", "UnitPrice", "Quantity"]].isna().any().any():
        raise ValueError("Check source keys, dates, quantities and prices.")
    if not np.isfinite(d[["Quantity", "UnitPrice"]].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite numeric input.")
    if (d.Quantity % 1 != 0).any():
        raise ValueError("Quantities must be whole units.")
    d["Quantity"] = d.Quantity.astype("int64")
    scaled = d.UnitPrice * 1000
    if not np.allclose(scaled, scaled.round(), atol=1e-6, rtol=0):
        raise ValueError("Price has more than three decimal places.")
    # Use integer thousandths of a pound for additions and equality checks.
    d["mills"] = scaled.round().astype("int64") * d.Quantity
    d["positive"] = d.mills.clip(lower=0)
    d["negative"] = d.mills.clip(upper=0)
    d["missing"] = d.CustomerID.isna()
    d["unlinked"] = d.mills.where(d.missing, 0)
    d["identity"] = np.where(d.missing, "Missing", "Known")
    d["month"] = d.InvoiceDate.dt.strftime("%Y-%m")
    d["cancel"] = d.InvoiceNo.str.upper().str.startswith("C")
    d["repeat"] = d.duplicated(FIELDS, keep="first")
    return d


def by_group(d, key):
    tab = d.groupby(key, dropna=False).agg(
        lines=("InvoiceNo", "size"), invoices=("InvoiceNo", "nunique"),
        codes=("StockCode", "nunique"), ids=("CustomerID", "nunique"),
        missing=("missing", "sum"), positive=("positive", "sum"),
        negative=("negative", "sum"), net=("mills", "sum"),
        unlinked=("unlinked", "sum"), mean_price=("UnitPrice", "mean"))
    tab["missing_pct"] = 100 * tab.missing / tab.lines
    for col in ["positive", "negative", "net", "unlinked"]:
        tab[col] = tab[col] / 1000
    return tab.reset_index()


def pair_check(d):
    """Separate no positive history from a shortfall with some history."""
    known = d.loc[~d.missing]
    p = known.groupby(KEYS).agg(units=("Quantity", "sum"),
                                 largest=("Quantity", "max"), net=("mills", "sum"))
    short = p[p.units < 0]
    return dict(pairs=len(p), short=len(short), no_positive=int(short.largest.le(0).sum()),
                partial=int(short.largest.gt(0).sum()),
                customers=short.index.get_level_values(0).nunique(),
                zero_qty_negative=int(((p.units == 0) & (p.net < 0)).sum()))

def same_day(items):
    """Conservative pairing. One positive and one later C line per exact key/day."""
    x = items.loc[~items.missing].copy()
    x["day"] = x.InvoiceDate.dt.normalize()
    x["units_abs"] = x.Quantity.abs()
    x["price_mills"] = (x.UnitPrice * 1000).round().astype("int64")
    k = KEYS + ["day", "units_abs", "price_mills"]
    x = x[x.duplicated(k, keep=False)].sort_values("InvoiceDate")
    g = x.groupby(k).agg(n=("mills", "size"), first=("mills", "first"),
                         last=("mills", "last"), c1=("cancel", "first"),
                         c2=("cancel", "last"), t1=("InvoiceDate", "first"),
                         t2=("InvoiceDate", "last"))
    hit = g[(g.n == 2) & (g["first"] > 0) & (g["last"] < 0)
            & ~g.c1 & g.c2 & (g.t1 < g.t2)].copy()
    hit["minutes"] = (hit.t2 - hit.t1).dt.total_seconds() / 60
    hit["lag"] = pd.cut(hit.minutes, [0, 15, 60, 360, 1440],
                        labels=["0-15 min", "15-60 min", "1-6 h", "6-24 h"])
    t = hit.groupby("lag", observed=False).agg(pairs=("first", "size"),
                                              value=("first", "sum"))
    t["value"] /= 1000
    return t.reset_index()


def basket_tables(positive):
    """Pair analysis over 60 frequently invoiced codes, with binary presence."""
    b = positive[["InvoiceNo", "StockCode"]].drop_duplicates()
    count = b.groupby("StockCode").size().sort_values(ascending=False, kind="stable")
    popular = count.head(60).index
    mat = (b[b.StockCode.isin(popular)].assign(flag=1)
           .pivot(index="InvoiceNo", columns="StockCode", values="flag")
           .fillna(0).astype("int64"))
    both = mat.T @ mat
    n = b.InvoiceNo.nunique()
    rows = []
    for i, a in enumerate(mat.columns):
        for c in mat.columns[i+1:]:
            overlap = int(both.loc[a, c])
            if overlap >= 100:
                rows.append([a, c, n, count[a], count[c], overlap, overlap/n,
                             overlap/count[a], overlap*n/(count[a]*count[c])])
    return pd.DataFrame(rows, columns=["a", "b", "invoices", "a_count", "b_count",
        "together", "support", "confidence", "lift"]).sort_values("lift", ascending=False).head(15)


def run(raw):
    d = prepare(raw)
    tables = {k: by_group(d, k) for k in ["identity", "month", "Country"]}
    inv = d.groupby("InvoiceNo").agg(ids=("CustomerID", "nunique"),
                                    gaps=("missing", "sum"), net=("mills", "sum"),
                                    line_max=("positive", "max"), line_min=("negative", "min"))
    cust = d.groupby("CustomerID").agg(net=("mills", "sum"), high=("mills", "max"))
    desc = d.groupby("StockCode").Description.nunique()
    blank = d[d.Description.isna()].copy()
    blank["options"] = blank.StockCode.map(desc).clip(upper=2)
    tables["labels"] = blank.groupby("options").agg(
        codes=("StockCode", "nunique"), lines=("StockCode", "size"),
        zero=("UnitPrice", lambda s: s.eq(0).sum()), missing=("missing", "sum")).reset_index()
    special = ~d.StockCode.str.fullmatch(r"[0-9]{5}[a-zA-Z]*")
    tables["other_codes"] = by_group(d[special], "StockCode")
    d["series"] = np.select([d.cancel.to_numpy(bool), d.InvoiceNo.str.startswith("A").to_numpy(bool)],
                            ["C", "A"], default="Other")
    tables["prefix"] = by_group(d, "series")
    # Public UCI examples used in the report. Exclude customer numbers.
    examples = ["541431", "C541433", "556442", "556444", "C556445",
                "556446", "C556448", "A563185", "A563186", "A563187",
                "581483", "C581484"]
    cases = d[d.InvoiceNo.isin(examples)].sort_values("InvoiceDate").copy()
    cases["amount"] = cases.mills / 1000
    tables["cases"] = cases[["InvoiceDate","InvoiceNo","StockCode",
                             "Description","Quantity","UnitPrice","amount"]]
    # This is a transparent proxy, not a verified product catalogue.
    items = d[~special & d.UnitPrice.gt(0)].copy()
    sales = items[(items.Quantity > 0) & ~items.cancel]
    known = sales[~sales.missing]
    kitems = items[~items.missing]
    tables["pairs"] = pd.DataFrame([dict(scope=k, **pair_check(frame)) for k,frame in
        [("all", d), ("item", items), ("item_first", items[~items.repeat])]])
    tables["clock"] = same_day(items)
    events = (kitems.groupby(KEYS+["InvoiceDate"], sort=True).Quantity.sum()
              .groupby(level=[0,1]).cumsum())
    min_run = events.groupby(level=[0,1]).min()
    end = events.groupby(level=[0,1]).last()
    flagged = min_run < 0
    # No contributing stock codes or IDs are invented for unidentified lines.
    profiles = known.groupby("CustomerID").agg(
        frequency=("InvoiceNo","nunique"), amount=("mills","sum"),
        first=("InvoiceDate","min"), last=("InvoiceDate","max"))
    profiles["band"] = pd.cut(profiles.frequency,[0,1,2,5,10,np.inf],
                              labels=["1","2","3-5","6-10","11+"])
    freq = profiles.groupby("band",observed=False).agg(
        customers=("frequency","size"), amount=("amount","sum"))
    freq["amount"] /= 1000
    tables["frequency"] = freq.reset_index()
    # First observed activity by calendar month. Require an observed next month.
    activity = known[["CustomerID","month"]].drop_duplicates().copy()
    first = activity.groupby("CustomerID").month.min()
    activity["first_month"] = activity.CustomerID.map(first)
    activity["gap"] = (pd.PeriodIndex(activity.month,freq="M").asi8 -
                       pd.PeriodIndex(activity.first_month,freq="M").asi8)
    co = activity.groupby(["first_month","gap"]).size().unstack(fill_value=0)
    cohort = pd.DataFrame({"initial": co[0]})
    last_period = d.InvoiceDate.max().to_period("M")
    for lag in [1, 3, 6]:
        col = "month_" + str(lag)
        cohort[col] = co[lag] if lag in co else 0
        cohort.loc[pd.PeriodIndex(co.index, freq="M")+lag >= last_period,col] = np.nan
    tables["cohort"] = cohort.reset_index()
    tables["baskets"] = basket_tables(sales)
    # Use most frequent exact description on positive lines, breaking ties alphabetically.
    names = (sales.groupby(["StockCode", "Description"]).size().reset_index(name="n")
             .sort_values(["StockCode","n","Description"],ascending=[True,False,True])
             .drop_duplicates("StockCode").set_index("StockCode").Description)
    prod = items.groupby("StockCode").agg(positive=("positive","sum"),negative=("negative","sum"),
        net=("mills","sum"), units=("Quantity","sum"))
    prod[["positive","negative","net"]] = prod[["positive","negative","net"]] / 1000
    prod["buy_invoices"] = sales.groupby("StockCode").InvoiceNo.nunique().reindex(prod.index,fill_value=0)
    prod["label"] = names
    tables["products"] = prod.sort_values("net",ascending=False).reset_index()
    tables["item_month"] = by_group(items,"month")
    # Keep sub-penny precision in the output. Only round for display.
    n_top = int(np.ceil(len(profiles)*0.2))
    def summarise(scope, frame):
        return {"scope":scope,"lines":len(frame),"invoices":frame.InvoiceNo.nunique(),
                "ids":frame.CustomerID.nunique(),"positive":frame.positive.sum()/1000,
                "negative":frame.negative.sum()/1000,"net":frame.mills.sum()/1000}
    tables["scopes"] = pd.DataFrame([summarise(k,v) for k,v in [
        ("all", d),("first_copy",d[~d.repeat]),("repeat",d[d.repeat]),("item",items),
        ("item_known",kitems),("buy",sales),("buy_known",known),("nonstandard",d[special]),
        ("zero_price",d[d.UnitPrice.eq(0)]),("negative_qty",d[d.Quantity.lt(0)]),
        ("negative_price",d[d.UnitPrice.lt(0)]),("no_label",blank),
        ("unidentified_buy",sales[sales.missing]),("negative_customer",d[d.CustomerID.isin(cust.index[cust.net<0])])]])
    # Aggregate sensitivities. Verify that groups reconcile to the raw ledger.
    metrics = dict(rows=len(d), fields=len(FIELDS), invoices=len(inv), codes=d.StockCode.nunique(),
        countries=d.Country.nunique(), ids=len(cust), start=str(d.InvoiceDate.min()), end=str(d.InvoiceDate.max()),
        days=(d.InvoiceDate.max().date()-d.InvoiceDate.min().date()).days+1,
        missing_id=d.missing.sum(), missing_label=len(blank), duplicate_extra=d.repeat.sum(),
        duplicate_all=d.duplicated(FIELDS,keep=False).sum(), zero_quantity=d.Quantity.eq(0).sum(),
        negative_quantity=d.Quantity.lt(0).sum(), zero_price=d.UnitPrice.eq(0).sum(),
        negative_price=d.UnitPrice.lt(0).sum(), max_quantity=d.Quantity.max(), min_quantity=d.Quantity.min(),
        max_price=d.UnitPrice.max(), min_price=d.UnitPrice.min(),
        net_mills=d.mills.sum(), negative_ids=cust.net.lt(0).sum(),
        only_negative=cust.high.lt(0).sum(), negative_pairs=tables["pairs"].iloc[0]["short"],
        missing_invoices=inv.ids.eq(0).sum(), mixed_single=((inv.ids==1)&(inv.gaps>0)).sum(),
        mixed_multiple=((inv.ids>1)&(inv.gaps>0)).sum(), multi_ids=inv.ids.gt(1).sum(),
        empty_value_missing_invoices=((inv.ids==0)&(inv.line_max==0)&(inv.line_min==0)).sum(),
        negative_without_c=(~d.cancel & d.Quantity.lt(0)).sum(),
        negative_non_c_zero=(~d.cancel & d.Quantity.lt(0) & d.UnitPrice.eq(0)).sum(),
        item_line_credit_pairs=(kitems.groupby(KEYS).Quantity.min()<0).sum(),
        zero_price_neg=(d.UnitPrice.eq(0)&d.Quantity.lt(0)).sum(),
        missing_desc_neg=blank.Quantity.lt(0).sum(), missing_desc_zero=blank.UnitPrice.eq(0).sum(),
        desc_id_gap=blank.missing.sum(), item_negative_ids=kitems.groupby("CustomerID").mills.sum().lt(0).sum(),
        item_negative_only=kitems.groupby("CustomerID").mills.max().lt(0).sum(),
        item_any_short=flagged.sum(), item_recovered=(flagged & end.ge(0)).sum(),
        top_group=n_top, top_amount=profiles.amount.nlargest(n_top).sum()/1000,
        buying_ids=len(profiles), repeat_ids=profiles.frequency.gt(1).sum(),
        item_codes=items.StockCode.nunique(), sales_codes=sales.StockCode.nunique(),
        subpenny=((d.UnitPrice-d.UnitPrice.round(2)).abs()>1e-8).sum())
    for name in ["month","identity","Country"]:
        assert tables[name].lines.sum()==len(d)
        assert round(tables[name].net.sum()*1000)==d.mills.sum()
    assert metrics["item_any_short"]-metrics["item_recovered"]==tables["pairs"].iloc[1]["short"]
    tables["metrics"] = pd.DataFrame(list(metrics.items()), columns=["metric","value"])
    return tables

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, help="Excel or CSV export")
    parser.add_argument("--download", action="store_true", help="Get a fresh UCI workbook")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.download and args.path:
        parser.error("Choose --download or a path.")
    path = args.path or Path("data/Online Retail.xlsx")
    if args.download:
        fetch(path)
    if not path.is_file():
        parser.error("Supply a workbook or run with --download.")
    print("Input SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())
    tables = run(load(path))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False, float_format="%.9f")
    print(tables["metrics"].to_string(index=False))
    print(f"Written {len(tables)} tables in {args.out}")


if __name__ == "__main__":
    main()
