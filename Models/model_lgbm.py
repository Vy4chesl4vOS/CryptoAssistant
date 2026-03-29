import lightgbm as lgbm # type: ignore
import numpy as np # type: ignore


class LGBMPredictor:

    params = {
        'objective':        'multiclass',
        'num_class':        3,
        'verbosity':        -1,
        'n_estimators':     500,
        'max_depth':        4,
        'learning_rate':    0.03,
        'num_leaves':       20,
        'min_child_samples': 50,
        'subsample':        0.73,
        'colsample_bytree': 0.97,
        'reg_alpha':        0.0014194598,
        'reg_lambda':       0.005,
        'class_weight':     'balanced',
        'random_state':     42,
    }

    def __init__(self):
        self.model = lgbm.LGBMClassifier(**self.params)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        preds = self.model.predict(X)
        return preds
    
    def predict_proba(self, X):
        preds = self.model.predict_proba(X)
        return preds 

