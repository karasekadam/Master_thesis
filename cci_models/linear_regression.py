import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

# linear algebra shared by the cci models: standardization of the regressors, ols and ridge regression


# mean and std of the values (of every column of a frame or array), a std that is zero or nan is 1, so that constant
# values stay finite after the standardization, pandas gives the sample std, numpy the population std
def standardization(values: pd.DataFrame | pd.Series | np.ndarray) -> tuple:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    if isinstance(std, pd.Series):
        std = std.where(std > 1e-12, 1.0)
    elif np.ndim(std) == 0:
        std = float(std) if std > 1e-12 else 1.0
    else:
        std = np.where(std > 1e-12, std, 1.0)
    return mean, std


# least squares coefficients of y (vector or matrix) on the regressors x
def ols(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(x, y, rcond=None)[0]


# ridge regression of y on the free regressors x (e.g. the constant and the cci lags, not penalized) and the penalized
# regressors z (||y - Xb - Zw||^2 + penalty * ||w||^2), x is partialled out of y and z (frisch-waugh-lovell), the ridge
# on the residuals gives w, b is then the ols of the rest of y, returns (b, w)
def partialled_ridge(x: np.ndarray, z: np.ndarray, y: np.ndarray, penalty: float) -> tuple[np.ndarray, np.ndarray]:
    if z.shape[1] == 0:
        return ols(x, y), np.zeros(0)
    y_residual = y - x @ ols(x, y)
    z_residual = z - x @ ols(x, z)
    ridge = Ridge(alpha=penalty, fit_intercept=False)
    ridge.fit(z_residual, y_residual)
    return ols(x, y - z @ ridge.coef_), ridge.coef_
