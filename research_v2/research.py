"""
주식천재 새 신호 찾기 (연구용, 매매 권유 아님).

지금 봇과 다른 종류의 후보 신호 12개를 미리 정해 두고(아래 CANDIDATES),
같은 기준으로 검증한다. 후보와 통과 기준은 결과를 보기 전에 고정했다.

- 데이터: FinanceDataReader 일봉(네이버, 종목당 최근 약 3000거래일 = 2014년 9월부터),
          네이버 증권 종목별 투자자 매매동향(외국인/기관/개인 순매수 수량, 외국인 보유율)
- 유니버스: 오늘 시총 상위 POOL개 보통주 중, 날마다 직전 60일 평균 거래대금 상위 300개
            (그날 알 수 있던 정보로만 고름. 상장폐지 종목 시세는 구할 수 없어 생존 편향은 남음)
- 진입: 신호일(t) 다음 거래일 시가, 청산: t+h 거래일 종가, 비용 왕복 약 0.43%
- 비교: 같은 날 유니버스 전체 평균(시장 흐름과 생존 편향을 함께 걷어냄), 코스피
- 기간 분리: 개발 구간 2015-10 ~ 2021-12, 검증 구간 2022-01 ~ 최근 (검증 구간은 후보 선정에 쓰지 않음)
- 통과 기준 (두 구간 모두):
    1) 같은 날 유니버스 대비 초과수익의 t값(월별 묶음) >= 2 (기대 방향 기준)
    2) 검증 구간 표본 200건 이상
    3) 매수 신호는 검증 구간 비용 뺀 평균 수익이 플러스
  t값 2를 두 구간에서 따로 넘을 확률은 우연이면 1/1000 정도라, 후보 12개를 시험해도 우연 통과는 드묾.

텔레그램을 보내지 않고, 저장소에 아무것도 커밋하지 않는다. 결과는 research_out/에 남긴다.
"""

import argparse
import concurrent.futures as cf
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HORIZONS = [5, 10, 20]
BUY_COST = 0.00015 + 0.0010
SELL_COST = 0.00015 + 0.0020 + 0.0010
GLITCH_MOVE = 0.32
UNIVERSE_N = 300
TOP_N = 10
IS_END = pd.Timestamp("2021-12-31")
OOS_START = pd.Timestamp("2022-01-01")
EVAL_START = pd.Timestamp("2015-10-01")
FLOW_START = "20150101"
PASS_T = 2.0
MIN_OOS_N = 200

# (열 이름, 설명, 기대 방향 +1=사라 -1=마라, 주 보유일)
CANDIDATES = [
    ("s_fo_both", "외국인·기관 3일 연속 동반 순매수, 5일 순매수가 거래대금의 10% 이상 (강도 상위 10)", +1, 10),
    ("s_frgn20", "외국인 20일 순매수 강도 상위 10", +1, 20),
    ("s_org20", "기관 20일 순매수 강도 상위 10", +1, 20),
    ("s_hold20", "외국인 보유율 20일 증가폭 상위 10", +1, 20),
    ("s_indiv5", "개인 5일 순매수 강도 상위 10 (피할 신호)", -1, 10),
    ("s_mom", "12-1개월 모멘텀 상위 10", +1, 20),
    ("s_hi52", "52주 최고가 근접도 상위 10", +1, 20),
    ("s_rev5", "5일 수익률 하위 10 (단기 반등)", +1, 5),
    ("s_lowvol", "60일 변동성 하위 10", +1, 20),
    ("s_volspike", "거래량 3배 이상 + 3% 이상 상승 + 고가 근처 마감 (거래량 상위 10)", +1, 10),
    ("s_surge5", "5일 수익률 상위 10, 단기 급등 (피할 신호)", -1, 10),
    ("s_combo", "외국인+기관 20일 순매수 상위 20% 이면서 12-1 모멘텀 상위 30% (수급 상위 10)", +1, 20),
]

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


# ---------------------------------------------------------------- 데이터 수집

def _num(x):
    if x is None:
        return np.nan
    s = str(x).replace(",", "").replace("+", "").replace("%", "").strip()
    try:
        return float(s)
    except ValueError:
        return np.nan


def fetch_flow_one(code: str, start: str = FLOW_START) -> pd.DataFrame | None:
    import requests
    url = f"https://m.stock.naver.com/api/stock/{code}/trend"
    headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://m.stock.naver.com/"}
    rows, biz = [], None
    sess = requests.Session()
    for _ in range(80):
        params = {"pageSize": 60}
        if biz:
            params["bizdate"] = biz
        j = None
        for attempt in range(4):
            try:
                r = sess.get(url, params=params, headers=headers, timeout=20)
                if r.status_code == 200:
                    j = r.json()
                    break
            except Exception:
                pass
            time.sleep(1.5 * (attempt + 1))
        if not j:
            break
        rows.extend(j)
        last = j[-1].get("bizdate")
        if not last or last <= start or last == biz:
            break
        biz = last
    if not rows:
        return None
    df = pd.DataFrame({
        "date": pd.to_datetime([r.get("bizdate") for r in rows], format="%Y%m%d", errors="coerce"),
        "frgn_q": [_num(r.get("foreignerPureBuyQuant")) for r in rows],
        "org_q": [_num(r.get("organPureBuyQuant")) for r in rows],
        "ind_q": [_num(r.get("individualPureBuyQuant")) for r in rows],
        "hold": [_num(r.get("foreignerHoldRatio")) for r in rows],
    }).dropna(subset=["date"])
    df = df.drop_duplicates("date").set_index("date").sort_index()
    return df


def load_data(pool: int, cache: Path, workers: int):
    import FinanceDataReader as fdr
    from market_data import get_universe, fetch_all

    cache.mkdir(parents=True, exist_ok=True)
    pc, fc = cache / "prices.pkl", cache / "flows.pkl"
    uni = get_universe(pool)
    codes = uni["Code"].astype(str).tolist()
    names = dict(zip(uni["Code"].astype(str), uni["Name"]))

    prices = pickle.loads(pc.read_bytes()) if pc.exists() else {}
    need = [c for c in codes if c not in prices]
    if need:
        t0 = time.time()
        prices.update(fetch_all(need, start="2012-01-01"))
        print(f"시세 {len(need)}개 수집 ({time.time()-t0:.0f}초)")
        pc.write_bytes(pickle.dumps(prices))

    flows = pickle.loads(fc.read_bytes()) if fc.exists() else {}
    need = [c for c in codes if c in prices and c not in flows]
    if need:
        t0 = time.time()
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (c, df) in enumerate(zip(need, ex.map(fetch_flow_one, need))):
                if df is not None:
                    flows[c] = df
                if (i + 1) % 50 == 0:
                    print(f"  수급 {i+1}/{len(need)} ({time.time()-t0:.0f}초)", flush=True)
        print(f"수급 {len(need)}개 수집 ({time.time()-t0:.0f}초), 받은 종목 {len(flows)}")
        fc.write_bytes(pickle.dumps(flows))

    bench = fdr.DataReader("KS11", "2012-01-01")
    return codes, names, prices, flows, bench


# ---------------------------------------------------------------- 지표와 신호

def stock_frame(code: str, px: pd.DataFrame, fl: pd.DataFrame | None) -> pd.DataFrame:
    px = px[["Open", "High", "Low", "Close", "Volume"]].copy()
    px = px[~px.index.duplicated(keep="last")].sort_index()
    c, v = px["Close"], px["Volume"]
    out = pd.DataFrame(index=px.index)
    out["code"] = code
    out["Close"] = c
    tv = c * v
    out["tv60"] = tv.rolling(60).mean()
    ret1 = c.pct_change()
    out["ret1"] = ret1
    out["ret5"] = c / c.shift(5) - 1
    out["mom"] = c.shift(21) / c.shift(252) - 1
    out["prox52"] = c / c.rolling(252).max()
    out["vol60"] = ret1.rolling(60).std()
    out["vratio"] = v / v.rolling(20).mean().shift(1)
    rng = (px["High"] - px["Low"]).replace(0, np.nan)
    out["rangepos"] = (c - px["Low"]) / rng
    out["atr20"] = (pd.concat([px["High"] - px["Low"], (px["High"] - c.shift()).abs(),
                               (px["Low"] - c.shift()).abs()], axis=1).max(axis=1)).rolling(20).mean() / c

    if fl is not None and len(fl):
        fl = fl.reindex(px.index)
        fv, ov, iv = fl["frgn_q"] * c, fl["org_q"] * c, fl["ind_q"] * c
        has = fl["frgn_q"].notna()
        tv20, tv5 = tv.rolling(20).sum(), tv.rolling(5).sum()
        out["has_flow"] = has.rolling(20).min().fillna(0).astype(bool)
        out["frgn20"] = fv.rolling(20).sum() / tv20
        out["org20"] = ov.rolling(20).sum() / tv20
        out["fo20"] = (fv + ov).rolling(20).sum() / tv20
        out["fo5"] = (fv + ov).rolling(5).sum() / tv5
        out["ind5"] = iv.rolling(5).sum() / tv5
        both = ((fl["frgn_q"] > 0) & (fl["org_q"] > 0)).astype(float).where(has)
        out["both3"] = both.rolling(3).min().eq(1)
        out["hold20"] = fl["hold"] - fl["hold"].shift(20)
    else:
        out["has_flow"] = False
        for k in ["frgn20", "org20", "fo20", "fo5", "ind5", "hold20"]:
            out[k] = np.nan
        out["both3"] = False

    nxt_open = px["Open"].shift(-1)
    halted = (v <= 0) | (px["Open"] <= 0)
    daily_move = ret1.abs()
    out["entry"] = nxt_open
    for h in HORIZONS:
        exit_close = c.shift(-h)
        bad = (daily_move.rolling(h).max().shift(-h).gt(GLITCH_MOVE)
               | halted.shift(-1).fillna(True).astype(bool)
               | halted.astype(int).rolling(h).max().shift(-h).fillna(1).astype(bool))
        net = exit_close * (1 - SELL_COST) / (nxt_open * (1 + BUY_COST)) - 1
        ok = nxt_open.gt(0) & exit_close.gt(0) & ~bad
        out[f"net_{h}"] = net.where(ok) * 100
    return out


def build_panel(codes, prices, flows) -> pd.DataFrame:
    frames = [stock_frame(c, prices[c], flows.get(c)) for c in codes if c in prices]
    panel = pd.concat(frames)
    panel.index.name = "date"
    panel = panel.reset_index()
    # 그날 알 수 있던 거래대금으로 유니버스를 고른다
    ok = panel["tv60"].notna() & panel["mom"].notna() & panel["vol60"].notna()
    panel["tv_rank"] = panel["tv60"].where(ok).groupby(panel["date"]).rank(ascending=False, method="first")
    panel["in_uni"] = panel["tv_rank"].le(UNIVERSE_N)
    return panel


def add_signals(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel
    u = p["in_uni"]
    fu = u & p["has_flow"]
    g = p["date"]

    def top(score, mask, n=TOP_N, ascending=False):
        r = p[score].where(mask & p[score].notna()).groupby(g).rank(ascending=ascending, method="first")
        return r.le(n)

    def pct(score, mask):
        return p[score].where(mask).groupby(g).rank(pct=True)

    p["s_fo_both"] = top("fo5", fu & p["both3"] & p["fo5"].ge(0.10))
    p["s_frgn20"] = top("frgn20", fu)
    p["s_org20"] = top("org20", fu)
    p["s_hold20"] = top("hold20", fu)
    p["s_indiv5"] = top("ind5", fu)
    p["s_mom"] = top("mom", u)
    p["s_hi52"] = top("prox52", u)
    p["s_rev5"] = top("ret5", u, ascending=True)
    p["s_lowvol"] = top("vol60", u, ascending=True)
    spike = u & p["vratio"].ge(3) & p["ret1"].ge(0.03) & p["rangepos"].ge(0.75)
    p["s_volspike"] = top("vratio", spike)
    p["s_surge5"] = top("ret5", u)
    combo = fu & pct("fo20", fu).ge(0.80) & pct("mom", fu).ge(0.70)
    p["s_combo"] = top("fo20", combo)
    return p


# ---------------------------------------------------------------- 통계

def attach_bench(ev: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    bench = bench[~bench.index.duplicated(keep="last")].sort_index()
    prev_close = bench["Close"].shift(1)
    b_open = bench["Open"].where((bench["Open"] / prev_close - 1).abs() < 0.10) if "Open" in bench else prev_close
    b_entry = b_open.fillna(prev_close).shift(-1)
    for h in HORIZONS:
        b_ret = (bench["Close"].shift(-h) / b_entry - 1) * 100
        ev[f"kospi_{h}"] = ev["date"].map(b_ret)
    ma200 = bench["Close"].rolling(200).mean()
    ev["kospi_up"] = ev["date"].map(bench["Close"] > ma200)
    return ev


def tstat_monthly(x: pd.Series, dates: pd.Series) -> float:
    m = x.groupby(pd.DatetimeIndex(dates.values).to_period("M")).mean().dropna()
    if len(m) < 6 or m.std(ddof=1) == 0:
        return np.nan
    return m.mean() / (m.std(ddof=1) / np.sqrt(len(m)))


def stats(ev: pd.DataFrame, h: int) -> dict:
    net, vu, ks = ev[f"net_{h}"], ev[f"vsuni_{h}"], ev[f"kospi_{h}"]
    ok = net.notna() & vu.notna()
    net, vu, ks, d = net[ok], vu[ok], ks[ok], ev.loc[ok, "date"]
    if len(net) == 0:
        return {"n": 0}
    return {
        "n": len(net), "days": d.nunique(),
        "win": (net > 0).mean() * 100,
        "mean": net.mean(), "median": net.median(),
        "vs_kospi": (net - ks).mean(), "beat_kospi": ((net - ks) > 0).mean() * 100,
        "vs_uni": vu.mean(), "beat_uni": (vu > 0).mean() * 100,
        "t": tstat_monthly(vu, d),
    }


def fmt(r: dict) -> str:
    if r.get("n", 0) == 0:
        return "표본 없음"
    return (f"{r['n']}건, 승률 {r['win']:.1f}%, 평균 {r['mean']:+.2f}%, 중앙값 {r['median']:+.2f}%, "
            f"코스피대비 {r['vs_kospi']:+.2f}%, 유니버스대비 {r['vs_uni']:+.2f}% (이긴비율 {r['beat_uni']:.0f}%), t {r['t']:+.2f}")


def evaluate(panel: pd.DataFrame, bench: pd.DataFrame):
    p = panel[panel["in_uni"] & (panel["date"] >= EVAL_START)].copy()
    day_base = {h: p.groupby("date")[f"net_{h}"].mean() for h in HORIZONS}
    for h in HORIZONS:
        p[f"vsuni_{h}"] = p[f"net_{h}"] - p["date"].map(day_base[h])
    p = attach_bench(p, bench)
    p["period"] = np.where(p["date"] <= IS_END, "IS", "OOS")

    rows, md = [], []
    base_is, base_oos = p[p["period"] == "IS"], p[p["period"] == "OOS"]
    md.append("## 기준선 (유니버스 아무 종목이나)\n")
    for h in HORIZONS:
        md.append(f"- {h}일: 개발 {fmt(stats(base_is, h))} / 검증 {fmt(stats(base_oos, h))}")
    md.append("")

    for col, label, direction, mh in CANDIDATES:
        ev = p[p[col]]
        r_is, r_oos = stats(ev[ev["period"] == "IS"], mh), stats(ev[ev["period"] == "OOS"], mh)
        t_is = direction * r_is.get("t", np.nan) if r_is.get("n") else np.nan
        t_oos = direction * r_oos.get("t", np.nan) if r_oos.get("n") else np.nan
        passed = (np.nan_to_num(t_is) >= PASS_T and np.nan_to_num(t_oos) >= PASS_T
                  and r_oos.get("n", 0) >= MIN_OOS_N
                  and (direction < 0 or r_oos.get("mean", -1) > 0))
        rows.append({"signal": col, "label": label, "direction": direction, "h": mh,
                     **{f"is_{k}": v for k, v in r_is.items()}, **{f"oos_{k}": v for k, v in r_oos.items()},
                     "passed": passed})
        md.append(f"### {label} ({'사라' if direction > 0 else '마라'} 후보, 주 보유 {mh}일) → {'통과' if passed else '탈락'}\n")
        for h in HORIZONS:
            a, b = stats(ev[ev["period"] == "IS"], h), stats(ev[ev["period"] == "OOS"], h)
            md.append(f"- {h}일 개발(2015-10~2021): {fmt(a)}")
            md.append(f"- {h}일 검증(2022~): {fmt(b)}")
        for flag, nm in [(True, "코스피 200일선 위"), (False, "코스피 200일선 아래")]:
            sub = ev[ev["kospi_up"] == flag]
            md.append(f"- {nm} ({mh}일, 전체 기간): {fmt(stats(sub, mh))}")
        yr = ev.groupby(ev["date"].dt.year)[f"vsuni_{mh}"].mean()
        md.append("- 연도별 유니버스대비(%): " + ", ".join(f"{y} {v:+.1f}" for y, v in yr.items()))
        md.append("")
    return pd.DataFrame(rows), "\n".join(md), p


def summary_table(res: pd.DataFrame) -> str:
    lines = ["| 신호 | 방향 | 보유일 | 개발 승률 | 개발 유니버스대비 / t | 검증 표본 | 검증 승률 | 검증 평균 | 검증 유니버스대비 / t | 판정 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in res.iterrows():
        def g(k, f="{:+.2f}"):
            v = r.get(k)
            return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)
        lines.append(f"| {r['label']} | {'사라' if r['direction']>0 else '마라'} | {r['h']} | {g('is_win','{:.1f}%')} | "
                     f"{g('is_vs_uni')}% / {g('is_t')} | {g('oos_n','{:.0f}')} | {g('oos_win','{:.1f}%')} | {g('oos_mean')}% | "
                     f"{g('oos_vs_uni')}% / {g('oos_t')} | {'통과' if r['passed'] else '탈락'} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 합성 데이터 (로컬 점검용)

def synthetic(n_codes=60, n_days=2900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2014-09-25", periods=n_days)
    prices, flows = {}, {}
    for i in range(n_codes):
        code = f"{i:06d}"
        r = rng.normal(0.0003, 0.02, n_days)
        c = 10000 * np.exp(np.cumsum(r))
        o = c * (1 + rng.normal(0, 0.003, n_days))
        px = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.01, "Low": np.minimum(o, c) * 0.99,
                           "Close": c, "Volume": rng.integers(1e5, 1e6, n_days)}, index=idx)
        prices[code] = px
        fq = rng.normal(0, 5e4, n_days)
        flows[code] = pd.DataFrame({"frgn_q": fq, "org_q": rng.normal(0, 3e4, n_days),
                                    "ind_q": -fq, "hold": 20 + np.cumsum(rng.normal(0, 0.05, n_days))}, index=idx)
    bench = pd.DataFrame({"Open": 2000.0, "Close": 2000 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n_days)))}, index=idx)
    bench["Open"] = bench["Close"].shift(1).fillna(2000)
    return list(prices), {c: c for c in prices}, prices, flows, bench


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=600)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cache", default="research_cache")
    ap.add_argument("--out", default="research_out")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.synthetic:
        codes, names, prices, flows, bench = synthetic()
        global UNIVERSE_N
        UNIVERSE_N = 40
    else:
        codes, names, prices, flows, bench = load_data(a.pool, Path(a.cache), a.workers)

    flow_span = [(df.index.min(), df.index.max()) for df in flows.values() if len(df)]
    print(f"시세 {len(prices)}개, 수급 {len(flows)}개, 코스피 {bench.index[0].date()}~{bench.index[-1].date()}")
    if flow_span:
        print(f"수급 시작일 중앙값 {pd.Series([s for s,_ in flow_span]).median().date()}, 마지막 {max(e for _,e in flow_span).date()}")

    t0 = time.time()
    panel = add_signals(build_panel(codes, prices, flows))
    print(f"패널 {len(panel)}행 ({time.time()-t0:.0f}초)")
    res, detail, ev = evaluate(panel, bench)

    md = ["# 주식천재 새 신호 검증 (연구용)\n",
          "과거 데이터로 계산한 결과예요. 과거 승률이 앞으로의 수익을 보장하지 않고, 매매 권유가 아니에요.\n",
          "## 요약 (주 보유일 기준)\n", summary_table(res), detail]
    report = "\n".join(md)
    (out / "report.md").write_text(report, encoding="utf-8")
    res.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    keep = ["date", "code", "period", "kospi_up"] + [c for c, *_ in CANDIDATES] + \
           [f"{k}_{h}" for k in ("net", "vsuni", "kospi") for h in HORIZONS]
    ev[ev[[c for c, *_ in CANDIDATES]].any(axis=1)][keep].to_csv(out / "signal_events.csv.gz", index=False)
    print(report)


if __name__ == "__main__":
    main()
