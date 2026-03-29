import Models.model_lgbm as lgbmm
import Models.model_lstm as lstmm
import Models.model_tcn as tcnm
import features_engineering
import joblib
import torch


class PipelinePredictions:

    def get_results(self, currency, time_frame, horizon=4):
        self.refresh_data(currency=currency, time_frame=time_frame, horizon=horizon)

        self.tag = f"{currency.replace('/','_')}_{time_frame}"
        
        # TCN
        tcn        = tcnm.TCNPredictor(lookback=30)
        tcn.scaler = joblib.load(f"SavedModels/tcn_scaler_{self.tag}.pkl")
        tcn.model  = tcnm.CryptoTCN(self.X.shape[1])
        tcn.model.load_state_dict(torch.load(f"SavedModels/tcn_{self.tag}.pt", map_location="cpu"))
        tcn.model.eval()

        # LSTM
        lstm        = lstmm.LSTMPredictor(lookback=120)
        lstm.scaler = joblib.load(f"SavedModels/lstm_scaler_{self.tag}.pkl")
        lstm.model  = lstmm.CryptoLSTM(self.X.shape[1])
        lstm.model.load_state_dict(torch.load(f"SavedModels/lstm_{self.tag}.pt", map_location="cpu"))
        lstm.model.eval()

        # LGBM
        lgbm = lgbmm.LGBMPredictor()
        lgbm.model = joblib.load(f"SavedModels/lgbm_{self.tag}.pkl")

        # Predictions
        tcn_predictions = tcn.predict_proba_live(self.X_live)
        lstm_predictions = lstm.predict_proba_live(self.X_live)
        lgbm_predictions = lgbm.predict_proba(self.X_live_lgbm)

        return {'TCN': tcn_predictions, 'LSTM': lstm_predictions, 'LGBM': lgbm_predictions}



    def refresh_data(self, currency, time_frame, horizon=4):
        TF_CONFIG = {
            "4h": {"since": "2021-01-01T00:00:00Z", "treshold": 0.01},
            "1d": {"since": "2018-01-01T00:00:00Z", "treshold": 0.015},
        }
        self.data = features_engineering.FeatureEngineering(currency, time_frame, TF_CONFIG[time_frame]["since"], horizon=horizon, treshold=TF_CONFIG[time_frame]["treshold"])
        self.train_data = self.data.get_data_for_train()
        self.prediction_data = self.data.get_data_for_prediction()
        self.X, self.y = self.data.get_data_for_model_train(self.train_data)[0], self.data.get_data_for_model_train(self.train_data)[1]
        self.X_live = self.data.get_data_for_model_prediction(self.prediction_data, 120)
        self.X_live_lgbm = self.data.get_data_for_model_prediction(self.prediction_data, 1)

