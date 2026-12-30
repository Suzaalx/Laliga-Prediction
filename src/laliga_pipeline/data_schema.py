"""Column contract for a loaded match table (output of loaders.load_all)."""
import pandera as pa
from pandera import Check, Column

from .teams import TEAMS

MatchSchema = pa.DataFrameSchema(
    {
        "Date": Column(pa.DateTime, nullable=False),
        "Season": Column(pa.String, Check.str_matches(r"^\d{4}-\d{2}$"), nullable=False),
        "HomeTeam": Column(pa.String, Check.isin(list(TEAMS)), nullable=False),
        "AwayTeam": Column(pa.String, Check.isin(list(TEAMS)), nullable=False),
        "FTHG": Column(pa.Int, Check.ge(0), nullable=False),
        "FTAG": Column(pa.Int, Check.ge(0), nullable=False),
        "FTR": Column(pa.String, Check.isin(["H", "D", "A"]), nullable=False),
        "MatchId": Column(pa.String, unique=True, nullable=False),
    },
    strict=False,
)
