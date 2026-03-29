import pandas as pd
import pandas_ta as ta
import numpy as np
import Utilities.data as data


class FeatureEngineering:

    def __init__(self, symbol: str, timeframe: str, since, horizon, treshold=0.005):
        self.timeframe = timeframe
        self.horizon = horizon
        self.treshold = treshold
        self.df = data.get_data_df('binance', symbol, timeframe, since)
        self.df = self.build_features(self.df)

    def build_features(self, df) -> pd.DataFrame:
        # Features Signals 
        df = self._add_rsi(df)
        df = self._add_macd(df)
        df = self._add_adx(df)
        df = self._add_volume(df)
        df = self._add_bolling_bands(df)
        df = self._add_price_features(df)
        df = self._add_time_features(df)
        df = self._add_atr_volatility(df)
        # Cleaning
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()

        return df 

    def get_data_for_prediction(self) -> pd.DataFrame:
        return self.df
    
    def get_data_for_train(self) -> pd.DataFrame:
        df_copy = self.df.copy()
        df_copy = self.build_targets(df_copy)
        return df_copy
    
    def get_data_for_model_train(self, train_data):
        df = train_data.reset_index(drop=True)
        df = df.set_index('Date')

        FEATURES = [column for column in df.columns if column not in ['target', 'Open', 'High', 'Low', 'Close', 'Volume']]
        X = df[FEATURES].values
        y = df['target'].values

        return [X, y]
    
    def get_data_for_model_prediction(self, prediction_data, lookback=1):
        df = prediction_data.reset_index(drop=True)
        df = df.set_index('Date')

        FEATURES = [column for column in df.columns if column not in ['target', 'Open', 'High', 'Low', 'Close', 'Volume']]
        X = df[FEATURES].iloc[-lookback:].values

        return X

    def build_targets(self, df):
        future_close = df["Close"].shift(-self.horizon)
        fwd_return = (future_close - df["Close"]) / df["Close"]
        df['target'] = np.where(
        fwd_return > self.treshold, 2,
                    np.where(fwd_return < -self.treshold, 0, 1)
                ).astype(int)
        
        return df

    def _add_rsi(self, df):
        if self.timeframe == '1h':
            period_slow = 21
            period_fast = 9
        elif self.timeframe == '4h':
            period_slow = 14
            period_fast = 7
        elif self.timeframe == '1d': 
            period_slow = 14
            period_fast = 10 
        df['rsi_slow'] = ta.rsi(df['Close'], period_slow) / 100
        df['rsi_fast']  = ta.rsi(df['Close'], period_fast) / 100
        df['rsi_cross'] = df['rsi_slow'] - df['rsi_fast']

        return df
    
    def _add_macd(self, df):
        macd = ta.macd(df["Close"], fast=12, slow=26, signal=9)
        df["macd"]        = macd["MACD_12_26_9"] / df["Close"]
        df["macd_signal"] = macd["MACDs_12_26_9"] / df["Close"]
        df["macd_hist"]   = macd["MACDh_12_26_9"] / df["Close"]

        return df
    
    def _add_adx(self, df):
        adx = ta.adx(df["High"], df["Low"], df["Close"], length=14)
        df["adx_14"]  = adx["ADX_14"] / 100
        df["dmp_14"]  = adx["DMP_14"] / 100 
        df["dmn_14"]  = adx["DMN_14"] / 100 

        return df
    
    def _add_atr_volatility(self, df):
        atr = ta.atr(df["High"], df["Low"], df["Close"], length=14)
        df["atr_14"]     = atr / df["Close"]

        # Историческая волатильность
        log_ret = np.log(df["Close"] / df["Close"].shift(1))
        df["hist_vol_10"] = log_ret.rolling(10).std()
        df["hist_vol_20"] = log_ret.rolling(20).std()

        return df
    
    def _add_volume(self, df):
        vol_sma20 = ta.sma(df["Volume"], length=20)
        vol_sma10 = ta.sma(df["Volume"], length=10)

        df["vol_sma20_ratio"] = df["Volume"] / vol_sma20.replace(0, np.nan)
        df["vol_sma10_ratio"] = df["Volume"] / vol_sma10.replace(0, np.nan)

        obv = ta.obv(df["Close"], df["Volume"])
        obv_ma   = ta.sma(obv, length=20)
        obv_std  = obv.rolling(20).std()
        df["obv_norm"] = (obv - obv_ma) / obv_std.replace(0, np.nan)

        return df
    
    def _add_bolling_bands(self, df):
        bbands = ta.bbands(df["Close"], length=20, std=2)
        bb_upper = bbands["BBU_20_2.0_2.0"]
        bb_mid   = bbands["BBM_20_2.0_2.0"]
        bb_lower = bbands["BBL_20_2.0_2.0"]
        bb_width = bbands["BBB_20_2.0_2.0"] 
        bb_pct   = bbands["BBP_20_2.0_2.0"] 

        df["bb_upper"] = (bb_upper - df["Close"]) / df["Close"]
        df["bb_lower"] = (df["Close"] - bb_lower) / df["Close"]
        df["bb_mid"]   = (df["Close"] - bb_mid)   / bb_mid
        df["bb_pct"]   = bb_pct        
        df["bb_width"] = bb_width / 100 

        return df
    
    def _add_price_features(self, df):
        df["log_ret"] = np.log(df["Close"] / df["Close"].shift(1))
        df["log_ret_2"] = np.log(df["Close"] / df["Close"].shift(2))
        df["log_ret_5"] = np.log(df["Close"] / df["Close"].shift(5))
        df["log_ret_10"] = np.log(df["Close"] / df["Close"].shift(10))

        hl = df["High"] - df["Low"]
        df["range_pct"] = hl / df["Close"]
        df["close_vs_high"] = (df["High"] - df["Close"]) / hl.replace(0, np.nan)
        df["close_vs_low"] = (df["Close"] - df["Low"]) / hl.replace(0, np.nan)

        body = abs(df["Close"] - df["Open"])
        df["body_pct"] = body / hl.replace(0, np.nan)
        df["upper_wick"] = (df["High"] - df[["Open", "Close"]].max(axis=1)) / hl.replace(0, np.nan)
        df["lower_wick"] = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / hl.replace(0, np.nan)

        return df
    
    def _add_time_features(self, df):
        date_col = pd.to_datetime(df['Date'])  # берём из колонки

        df["hour_sin"]   = np.sin(2 * np.pi * date_col.dt.hour / 24)
        df["hour_cos"]   = np.cos(2 * np.pi * date_col.dt.hour / 24)
        df["dow_sin"]    = np.sin(2 * np.pi * date_col.dt.dayofweek / 7)
        df["dow_cos"]    = np.cos(2 * np.pi * date_col.dt.dayofweek / 7)
        df["is_weekend"] = (date_col.dt.dayofweek >= 5).astype(float)

        return df