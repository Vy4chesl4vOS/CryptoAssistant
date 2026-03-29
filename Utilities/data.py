import pandas as pd
import ccxt


def get_data_df(exchange_id, symbol, timeframe, since, limit=1000):
    exchange = getattr(ccxt, exchange_id)({'enableRateLimit': True})
    if isinstance(since, str):
        since = exchange.parse8601(since)
    exchange.load_markets()
    
    all_ohlcv = []
    while True:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since, limit)
        if not ohlcv:
            break
        all_ohlcv += ohlcv
        since = ohlcv[-1][0] + 1
        if len(ohlcv) < limit:
            break
    
    # Date Open High Low Close Volume
    df = pd.DataFrame(all_ohlcv, columns=['Date', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['Date'] = pd.to_datetime(df['Date'], unit='ms')
    #df['Date'] = df['Date'].dt.tz_convert('Europe/Moscow')
    df = df.drop_duplicates('Date').reset_index(drop=True)
    return df