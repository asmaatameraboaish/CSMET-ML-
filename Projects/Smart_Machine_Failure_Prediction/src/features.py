"""
Feature engineering module for Predictive Maintenance.
Contains domain-specific feature transformers based on industrial physical relationships.
"""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer to create physically meaningful domain features:
    1. Temp_diff: Process temperature minus Air temperature (critical for Heat Dissipation Failure - HDF)
    2. Power: Torque * Rotational Speed (critical for Power Failure - PWF)
    3. Overstrain: Tool Wear * Torque (critical for Overstrain Failure - OSF)
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Create a copy to prevent SettingWithCopy warnings
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            # If numpy array, convert back to DataFrame if column names are known,
            # but in standard pipeline X passed here will be DataFrame.
            df = pd.DataFrame(X)

        # 1. Temperature difference (Heat dissipation)
        df['Temp_diff'] = df['Process temperature [K]'] - df['Air temperature [K]']

        # 2. Power proxy (Torque [Nm] * Speed [rpm])
        # Mechanical power is proportional to Torque * Angular Velocity (rpm * 2*pi/60)
        df['Power'] = df['Torque [Nm]'] * df['Rotational speed [rpm]']

        # 3. Overstrain proxy (Tool Wear [min] * Torque [Nm])
        df['Overstrain'] = df['Tool wear [min]'] * df['Torque [Nm]']

        return df

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return None
        return list(input_features) + ['Temp_diff', 'Power', 'Overstrain']
