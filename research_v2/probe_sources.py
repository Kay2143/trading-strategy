"""데이터 출처 확인용 (연구용). 어떤 데이터를 실제로 받을 수 있는지만 출력한다."""
import io, sys, traceback
import requests
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}

def show(name, fn):
    try:
        print(f"[OK] {name}: {fn()}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__} {e}"[:400])

def head(url):
    r = requests.get(url, headers=UA, timeout=30, stream=True)
    return f"{r.status_code} len={r.headers.get('content-length')}"

for br in ["master", "main"]:
    for y in [2013, 2020, 2026]:
        show(f"marcap {br} {y} csv.gz", lambda: head(f"https://raw.githubusercontent.com/FinanceData/marcap/{br}/data/marcap-{y}.csv.gz"))
for d in ["2015-06-01", "2018-06-01", "2021-06-01", "2024-06-03"]:
    show(f"krx listing cache {d}", lambda: head(f"https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing/krx/{d}.csv"))

def naver_frgn(page):
    r = requests.get(f"https://finance.naver.com/item/frgn.naver?code=005930&page={page}", headers=UA, timeout=30)
    r.encoding = "euc-kr"
    tabs = pd.read_html(io.StringIO(r.text))
    t = [x for x in tabs if x.shape[1] >= 9][0].dropna(how="all")
    return f"{r.status_code} rows={len(t)} first={t.iloc[0,0]} last={t.iloc[-1,0]} cols={list(t.columns)[:9]}"
for pg in [1, 60, 150]:
    show(f"naver frgn page {pg}", lambda: naver_frgn(pg))

def mstock():
    r = requests.get("https://m.stock.naver.com/api/stock/005930/trend?pageSize=60", headers=UA, timeout=30)
    j = r.json()
    return f"{r.status_code} n={len(j)} first={j[0] if j else None} last={j[-1].get('bizdate') if j else None}"
show("m.stock trend", mstock)

def pykrx_flow():
    from pykrx import stock
    df = stock.get_market_trading_value_by_date("20240102", "20240131", "005930")
    return f"rows={len(df)} cols={list(df.columns)}"
show("pykrx investor value", pykrx_flow)

def pykrx_all():
    from pykrx import stock
    df = stock.get_market_net_purchases_of_equities("20240102", "20240105", "KOSPI", "외국인")
    return f"rows={len(df)} cols={list(df.columns)[:6]}"
show("pykrx net purchases by investor", pykrx_all)

def fdr_delisted():
    import FinanceDataReader as fdr
    df = fdr.StockListing("KRX-DELISTING")
    return f"rows={len(df)} cols={list(df.columns)[:8]}"
show("fdr KRX-DELISTING", fdr_delisted)

def fdr_old():
    import FinanceDataReader as fdr
    df = fdr.DataReader("005930", "2014-01-01", "2014-02-01")
    return f"rows={len(df)} cols={list(df.columns)}"
show("fdr naver 2014", fdr_old)
