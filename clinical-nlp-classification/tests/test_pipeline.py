
import pandas as pd
from src.data.simulate import simulate

def test_simulate_has_columns():
    df = simulate(50, 3, seed=1)
    assert {"text","label"} <= set(df.columns)
    assert len(df) == 50
