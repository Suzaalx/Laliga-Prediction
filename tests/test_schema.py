import pandas as pd
import pytest
from pandera.errors import SchemaError

from laliga_pipeline.data_schema import MatchSchema


def _row(**kw):
    row = {"Date": pd.Timestamp("2024-08-15"), "Season": "2024-25", "HomeTeam": "barcelona",
           "AwayTeam": "real-madrid", "FTHG": 2, "FTAG": 1, "FTR": "H",
           "MatchId": "2024-25:barcelona:real-madrid"}
    row.update(kw)
    return pd.DataFrame([row])


def test_schema_validates_minimal_row():
    assert "Date" in MatchSchema.validate(_row()).columns


@pytest.mark.parametrize("bad", [{"HomeTeam": "Barcelona"}, {"FTHG": -1}, {"FTR": "X"}, {"Season": "2024"}])
def test_schema_rejects_bad_rows(bad):
    with pytest.raises(SchemaError):
        MatchSchema.validate(_row(**bad))
