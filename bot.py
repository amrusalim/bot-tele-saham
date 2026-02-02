import os
import asyncio
import numpy as np
import pandas as pd
import yfinance as yf
import mplfinance as mpf
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command

load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


# =========================
# DATA SOURCE (IDX via yfinance)
# =========================
def get_ohlc(symbol: str, interval: str, period: str):
    """
    symbol: BBCA / TLKM / BBRI
    interval: 5m, 1h, 4h, 1d, 1wk
    period: 7d, 60d, 1y, dst
    """
    ticker = symbol.upper().replace(".JK", "") + ".JK"

    df = yf.download(
        ticker,
        interval=interval,
        period=period,
        progress=False,
        group_by="column",
        auto_adjust=False,
    )

    # rapikan MultiIndex kolom jika muncul
    if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
        df.columns = df.columns.get_level_values(0)

    df = df.dropna()

    # pastikan kolom OHLC ada
    needed = {"Open", "High", "Low", "Close", "Volume"}
    if not needed.issubset(set(df.columns)):
        return pd.DataFrame()

    return df


# =========================
# INDICATOR: MACD
# =========================
def add_macd(df: pd.DataFrame, fast=12, slow=26, signal=9):
    """
    MACD = EMA(fast) - EMA(slow)
    Signal = EMA(MACD, signal)
    Histogram = MACD - Signal
    """
    close = df["Close"]

    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()

    df["MACD"] = ema_fast - ema_slow
    df["MACD_SIGNAL"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

    return df

def macd_signal_summary(df: pd.DataFrame):
    """
    Deteksi MACD cross:
    Bullish cross: MACD sebelumnya <= Signal dan sekarang > Signal
    Bearish cross: MACD sebelumnya >= Signal dan sekarang < Signal
    """
    if df.empty or len(df) < 35:
        return {
            "signal": "Data belum cukup",
            "detail": "Butuh lebih banyak data untuk analisis MACD.",
            "status": "neutral"
        }

    macd_prev = df["MACD"].iloc[-2]
    sig_prev  = df["MACD_SIGNAL"].iloc[-2]

    macd_now = df["MACD"].iloc[-1]
    sig_now  = df["MACD_SIGNAL"].iloc[-1]

    hist_prev = df["MACD_HIST"].iloc[-2]
    hist_now  = df["MACD_HIST"].iloc[-1]

    # Deteksi cross
    if macd_prev <= sig_prev and macd_now > sig_now:
        return {
            "signal": "✅ Bullish Cross",
            "detail": "MACD menembus ke atas Signal (potensi momentum naik).",
            "status": "bullish"
        }
    elif macd_prev >= sig_prev and macd_now < sig_now:
        return {
            "signal": "❌ Bearish Cross",
            "detail": "MACD menembus ke bawah Signal (potensi momentum turun).",
            "status": "bearish"
        }

    # Tidak ada cross, lihat bias
    if macd_now > sig_now:
        bias = "Bullish bias"
        status = "bullish"
    elif macd_now < sig_now:
        bias = "Bearish bias"
        status = "bearish"
    else:
        bias = "Netral"
        status = "neutral"

    # Histogram menguat / melemah
    if abs(hist_now) > abs(hist_prev):
        hist_state = "menguat"
    else:
        hist_state = "melemah"

    return {
        "signal": f"ℹ️ No Cross ({bias})",
        "detail": f"Histogram {hist_state}.",
        "status": status
    }


    
# =========================
# TIMEFRAME MAPPING
# =========================
def timeframe_to_yf(tf: str):
    """
    Input user: 5m, 1h, 4h, 1d, 1w
    Output: interval, period (yang aman untuk yfinance)
    """
    tf = tf.lower()

    if tf == "5m":
        return "5m", "7d"      # intraday pendek
    if tf == "1h":
        return "60m", "60d"    # yfinance pakai 60m
    if tf == "4h":
        return "60m", "60d"    # ambil 60m lalu kita biarkan (lebih stabil)
    if tf == "1d":
        return "1d", "6mo"
    if tf == "1w":
        return "1wk", "2y"

    return None, None


# =========================
# CHART MAKER (Candlestick + Volume + MACD)
# =========================
def make_chart(df: pd.DataFrame, symbol: str, tf: str, filename: str):
    # tambahkan MACD
    df = add_macd(df)

    # Panel indikator
    apds = [
        mpf.make_addplot(df["MACD"], panel=1, ylabel="MACD"),
        mpf.make_addplot(df["MACD_SIGNAL"], panel=1),
        mpf.make_addplot(df["MACD_HIST"], type="bar", panel=1),
    ]

    style = mpf.make_mpf_style(base_mpf_style="yahoo")

    mpf.plot(
        df,
        type="candle",
        volume=True,          # ✅ volume di bawah chart utama
        addplot=apds,         # ✅ MACD panel tambahan
        style=style,
        title=f"{symbol} (IDX) - {tf.upper()}",
        ylabel="Price",
        savefig=dict(fname=filename, dpi=150, bbox_inches="tight"),
    )


    
@dp.message(Command("signal"))
async def signal(message: types.Message):
    args = message.text.split()
    if len(args) < 2:
        await message.answer("Format: /signal BBCA")
        return

    code = args[1].upper().replace(".JK", "")

    # default analisis pakai 1D (stabil)
    df = get_ohlc(code, interval="1d", period="8mo")
    if df.empty or len(df) < 30:
        await message.answer(f"Data untuk {code} tidak cukup / tidak tersedia.")
        return

    # hitung MACD
    df = add_macd(df)

    # Harga & perubahan
    last_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    change = last_close - prev_close
    pct = (change / prev_close) * 100

    # Angka MACD terakhir
    macd_now = float(df["MACD"].iloc[-1])
    sig_now = float(df["MACD_SIGNAL"].iloc[-1])
    hist_now = float(df["MACD_HIST"].iloc[-1])

    # Summary signal
    s = macd_signal_summary(df)

    # Profesional message
    text = (
        f"📌 **{code} (IDX) — SIGNAL 1D**\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💰 **Harga terakhir:** {last_close:,.0f}\n"
        f"📈 **Perubahan:** {change:,.0f} ({pct:.2f}%)\n\n"
        f"📉 **MACD:** {macd_now:.2f}\n"
        f"📍 **Signal:** {sig_now:.2f}\n"
        f"📊 **Histogram:** {hist_now:.2f}\n\n"
        f"🧭 **Status:** {s['signal']}\n"
        f"📝 {s['detail']}\n\n"
        f"_Catatan: ini analisis teknikal sederhana, bukan rekomendasi investasi._"
    )

    await message.answer(text, parse_mode="Markdown")



# =========================
# BOT COMMANDS
# =========================
@dp.message(Command("start", "menu", "help"))
async def menu(message: types.Message):
    await message.answer(
        "📊 **Bot Chart Saham IDX** ✅\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        "📌 Perintah Utama:\n"
        "• `/price BBCA`\n"
        "• `/chart BBCA 1d`\n"
        "• `/chart BBCA 5m`\n"
        "• `/chart BBCA 1h`\n"
        "• `/chart BBCA 4h`\n"
        "• `/chart BBCA 1w`\n"
        "• `/signal BBCA`\n\n"
        "⏱️ Timeframe tersedia:\n"
        "`5m | 1h | 4h | 1d | 1w`\n\n"
        "_Data: Yahoo Finance (BBCA.JK)_",
        parse_mode="Markdown"
    )


@dp.message(Command("price"))
async def price(message: types.Message):
    args = message.text.split()
    if len(args) < 2:
        await message.answer("Format: /price BBCA")
        return

    code = args[1].upper().replace(".JK", "")

    # ambil data harian biar stabil untuk price
    df = get_ohlc(code, interval="1d", period="7d")
    if df.empty or len(df) < 2:
        await message.answer(f"Data harga {code} tidak tersedia / kosong.")
        return

    last_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])

    change = last_close - prev_close
    pct = (change / prev_close) * 100

    await message.answer(
        f"📌 {code} (IDX)\n"
        f"Last: {last_close:,.0f}\n"
        f"Change: {change:,.0f} ({pct:.2f}%)"
    )


@dp.message(Command("chart"))
async def chart(message: types.Message):
    args = message.text.split()
    if len(args) < 2:
        await message.answer("Format: /chart BBCA 1d")
        return

    code = args[1].upper().replace(".JK", "")
    tf = args[2].lower() if len(args) >= 3 else "1d"

    interval, period = timeframe_to_yf(tf)
    if interval is None:
        await message.answer("Timeframe tidak valid. Pilih: 5m | 1h | 4h | 1d | 1w")
        return

    df = get_ohlc(code, interval=interval, period=period)
    if df.empty:
        await message.answer(f"Data chart {code} ({tf}) kosong / tidak tersedia.")
        return

    # Untuk 4h: karena yfinance tidak menyediakan 4h langsung,
    # kita resample dari 60m -> 4H
    if tf == "4h":
        df = df.resample("4H").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()

        if df.empty:
            await message.answer(f"Gagal membuat chart 4H untuk {code}.")
            return

    filename = f"{code}_{tf}_chart.png"

    try:
        make_chart(df, code, tf, filename)
    except Exception as e:
        await message.answer(f"Gagal membuat chart: {e}")
        return

    try:
        photo = types.FSInputFile(path=filename)
        last_price = float(df["Close"].iloc[-1])
        await message.answer_photo(
            photo=photo,
            caption=f"📊 {code} (IDX) - {tf.upper()}\nLast: {last_price:,.0f}\n✅ Volume + MACD"
        )
    except Exception as e:
        await message.answer(f"Gagal kirim chart: {e}")
        return
    finally:
        # hapus file agar tidak numpuk
        try:
            os.remove(filename)
        except:
            pass


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
