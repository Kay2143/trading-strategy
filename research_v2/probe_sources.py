"""데이터 출처 확인용 2차 (연구용)."""
import io, re
import requests
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.naver.com/"}

def show(name, fn):
    try:
        print(f"[OK] {name}: {fn()}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__} {e}"[:400])

def mstock(params):
    r = requests.get("https://m.stock.naver.com/api/stock/005930/trend", params=params, headers=UA, timeout=30)
    j = r.json()
    return f"{r.status_code} n={len(j)} first={j[0].get('bizdate') if j else None} last={j[-1].get('bizdate') if j else None}"
show("trend pageSize=500", lambda: mstock({"pageSize": 500}))
show("trend bizdate=20200102", lambda: mstock({"pageSize": 60, "bizdate": "20200102"}))
show("trend bizdate=20160104", lambda: mstock({"pageSize": 60, "bizdate": "20160104"}))
show("trend page=5", lambda: mstock({"pageSize": 60, "page": 5}))
show("trend startIdx", lambda: mstock({"pageSize": 60, "startIdx": 600}))

def frgn(page):
    r = requests.get("https://finance.naver.com/item/frgn.naver", params={"code": "005930", "page": page}, headers=UA, timeout=30)
    txt = r.content.decode("euc-kr", "replace")
    dates = re.findall(r"(20\d\d\.\d\d\.\d\d)", txt)
    return f"{r.status_code} bytes={len(txt)} dates={dates[:2]}..{dates[-1:] } title={re.findall('<title>(.*?)</title>', txt)[:1]}"
for pg in [1, 100, 200]:
    show(f"frgn page {pg}", lambda: frgn(pg))

def sise_day(page):
    r = requests.get("https://finance.naver.com/item/sise_day.naver", params={"code": "005930", "page": page}, headers=UA, timeout=30)
    txt = r.content.decode("euc-kr", "replace")
    dates = re.findall(r"(20\d\d\.\d\d\.\d\d)", txt)
    return f"{r.status_code} dates={dates[:1]}..{dates[-1:]}"
show("sise_day page 1", lambda: sise_day(1))

def fdr_hist():
    import FinanceDataReader as fdr
    a = fdr.DataReader("005930", "2014-01-01")
    b = fdr.DataReader("036570", "2012-01-01")
    return f"samsung rows={len(a)} first={a.index[0].date()}  ncsoft first={b.index[0].date()}"
show("fdr history", fdr_hist)

def fdr_delisted_price():
    import FinanceDataReader as fdr
    dl = fdr.StockListing("KRX-DELISTING")
    dl = dl[pd.to_datetime(dl["DelistingDate"]).dt.year.between(2018, 2024)]
    out = []
    for code in dl["Symbol"].astype(str).head(8):
        try:
            d = fdr.DataReader(code, "2015-01-01")
            out.append(f"{code}:{len(d)}")
        except Exception as e:
            out.append(f"{code}:ERR")
    return " ".join(out)
show("fdr delisted prices", fdr_delisted_price)

def fin():
    r = requests.get("https://m.stock.naver.com/api/stock/005930/finance/quarter", headers=UA, timeout=30)
    j = r.json()
    return f"{r.status_code} keys={list(j)[:6]} periods={[x.get('title') for x in j.get('financeInfo',{}).get('trTitleList',[])][:12]}"
show("naver quarterly finance", fin)
