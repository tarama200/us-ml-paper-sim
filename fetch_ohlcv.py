"""Download daily adjusted Open, Close, Volume from Yahoo Finance (from 2015-01-01)
for tickers.txt plus SPY and RSP, saving to data/daily_ohlcv.pkl.
"""
import os
import pathlib
import shutil
import tempfile
import time

import certifi

# Fix curl_cffi SSL error (curl 77) when venv path contains non-ASCII characters on Windows
_ascii_ca = pathlib.Path(tempfile.gettempdir()) / "yf_cacert.pem"
shutil.copyfile(certifi.where(), _ascii_ca)
os.environ["CURL_CA_BUNDLE"] = str(_ascii_ca)
os.environ["SSL_CERT_FILE"] = str(_ascii_ca)

import pandas as pd
import yfinance as yf

HERE = pathlib.Path(__file__).parent


def main():
    t0 = time.time()
    tickers = [t.strip() for t in (HERE / "tickers.txt").read_text().split() if t.strip()]
    for extra in ("SPY", "RSP"):
        if extra not in tickers:
            tickers.append(extra)
    rows = []
    chunk_size = 100
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i:i + chunk_size]
        x = yf.download(
            chunk,
            start="2015-01-01",
            auto_adjust=True,
            progress=False,
            group_by="ticker",
            threads=True,
        )
        for t in chunk:
            try:
                s = (x[t] if len(chunk) > 1 else x).dropna(subset=["Close", "Open"])
            except KeyError:
                continue
            if len(s) == 0:
                continue
            rows.append(
                pd.DataFrame(
                    {
                        "ticker": t,
                        "bar_date": s.index,
                        "adj_open": s["Open"].values.astype("float32"),
                        "adj_close": s["Close"].values.astype("float32"),
                        "volume": s["Volume"].fillna(0).values.astype("float32"),
                    }
                )
            )
        print(f"[INFO] {min(i + chunk_size, len(tickers))}/{len(tickers)} ({time.time() - t0:.0f}s)", flush=True)
    (HERE / "data").mkdir(exist_ok=True)
    df = pd.concat(rows, ignore_index=True)
    df["bar_date"] = pd.to_datetime(df["bar_date"]).dt.tz_localize(None)
    df.to_pickle(HERE / "data" / "daily_ohlcv.pkl")
    print(f"[DONE] {len(df):,} rows, {df['ticker'].nunique()} tickers -> data/daily_ohlcv.pkl ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
