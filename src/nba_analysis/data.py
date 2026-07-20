"""Fetch and cache NBA player game logs via nba_api.

The cache lives in <project root>/data/cache/ as one parquet file per
(player, season, season type). Completed seasons never change, so cached
files are reused indefinitely; pass refresh=True to re-download (do this
for the in-progress season to pick up new games).

Seasons are identified by their ending year: 2025 means the 2024-25
season. API-native strings like "2024-25" are also accepted as-is.

Game logs come from the PlayerGameLogs endpoint rather than the older
PlayerGameLog. The latter silently returns corrupt results for some players
-- as of July 2026 it returns a single phantom game for Luka Doncic's 2025-26
regular season instead of his 64 real ones, with no error raised. PlayerGameLogs
returns row counts matching the official leaderboard's games played, and is
worth verifying against get_league_leaders(...)['GP'] if a log ever looks short.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamelog, leagueleaders, playergamelogs
from nba_api.stats.static import players

# src/nba_analysis/data.py -> project root is two parents up from this file's dir
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

# Be polite to stats.nba.com: minimum gap between consecutive requests.
_REQUEST_DELAY_SECONDS = 0.6
_last_request_time = 0.0


def _throttle() -> None:
    """Sleep just enough to keep network requests _REQUEST_DELAY_SECONDS apart."""
    global _last_request_time
    elapsed = time.monotonic() - _last_request_time
    if elapsed < _REQUEST_DELAY_SECONDS:
        time.sleep(_REQUEST_DELAY_SECONDS - elapsed)
    _last_request_time = time.monotonic()


def get_player_id(name: str) -> int:
    """Resolve a full player name (e.g. 'Nikola Jokic') to an NBA player ID.

    Matching is case-insensitive and diacritic-tolerant on nba_api's side,
    so 'nikola jokic' works even though the official name is 'Nikola Jokić'.
    """
    matches = players.find_players_by_full_name(name)
    if not matches:
        raise ValueError(f"No player found matching {name!r}")
    if len(matches) > 1:
        options = ", ".join(p["full_name"] for p in matches)
        raise ValueError(f"Ambiguous name {name!r}; matches: {options}")
    return matches[0]["id"]


def normalize_season(season: int | str) -> str:
    """Convert a season's ending year to the NBA API format.

    2025 -> '2024-25' (the season that ends in 2025). Strings are assumed
    to already be API-formatted and pass through unchanged.
    """
    if isinstance(season, int):
        return f"{season - 1}-{str(season)[-2:]}"
    return season


def _cache_path(player_id: int, season: str, season_type: str) -> Path:
    tag = season_type.replace(" ", "")
    return CACHE_DIR / f"{player_id}_{season}_{tag}.parquet"


def get_game_log(
    player: str | int,
    season: int | str,
    season_type: str = "Regular Season",
    refresh: bool = False,
) -> pd.DataFrame:
    """Return one season of game logs for a player, using the local cache.

    Parameters
    ----------
    player : full name (str) or NBA player ID (int)
    season : ending year (2025 = the 2024-25 season) or API string '2024-25'
    season_type : 'Regular Season', 'Playoffs', or 'Pre Season'
    refresh : force a re-download even if a cached copy exists
    """
    player_id = get_player_id(player) if isinstance(player, str) else player
    season = normalize_season(season)
    path = _cache_path(player_id, season, season_type)

    if path.exists() and not refresh:
        return pd.read_parquet(path)

    _throttle()
    df = playergamelogs.PlayerGameLogs(
        player_id_nullable=player_id,
        season_nullable=season,
        season_type_nullable=season_type,
    ).get_data_frames()[0]

    # Tidy up: proper dtypes and chronological order. GAME_DATE arrives ISO-8601.
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.sort_values("GAME_DATE").reset_index(drop=True)
    df["SEASON"] = season
    df["SEASON_TYPE"] = season_type

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def get_league_leaders(
    season: int | str,
    stat: str = "PTS",
    season_type: str = "Regular Season",
    per_mode: str = "PerGame",
    refresh: bool = False,
) -> pd.DataFrame:
    """Return the league leaders for a stat, ranked, using the local cache.

    NBA.com applies its own qualification rule (a minimum number of games), so
    low-minute outliers with gaudy per-game rates are already excluded.

    Parameters
    ----------
    season : ending year (2026 = the 2025-26 season) or API string '2025-26'
    stat : stat to rank by, e.g. 'FTA', 'PTS', 'REB'
    season_type : 'Regular Season' or 'Playoffs'
    per_mode : 'PerGame' or 'Totals'
    refresh : force a re-download even if a cached copy exists
    """
    season = normalize_season(season)
    tag = season_type.replace(" ", "")
    path = CACHE_DIR / f"leaders_{season}_{tag}_{stat}_{per_mode}.parquet"

    if path.exists() and not refresh:
        return pd.read_parquet(path)

    _throttle()
    df = leagueleaders.LeagueLeaders(
        season=season,
        season_type_all_star=season_type,
        stat_category_abbreviation=stat,
        per_mode48=per_mode,
    ).get_data_frames()[0]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def get_game_logs(
    player: str | int,
    seasons: int | str | list[int | str],
    season_type: str = "Regular Season",
    refresh: bool = False,
) -> pd.DataFrame:
    """Return game logs for one or more seasons, concatenated chronologically.

    `seasons` may be a single season (2025 or '2024-25') or a list of them.
    """
    if isinstance(seasons, (int, str)):
        seasons = [seasons]

    frames = [
        get_game_log(player, season, season_type, refresh=refresh)
        for season in seasons
    ]
    return pd.concat(frames, ignore_index=True)


def get_league_game_log(
    season: int | str,
    season_type: str = "Regular Season",
    refresh: bool = False,
) -> pd.DataFrame:
    """Return every team-game for a whole season, using the local cache.

    This is the league-wide analogue of get_game_log: one row per team per
    game, so each game appears twice (once from each team's side). The
    PLUS_MINUS column is that team's final scoring margin, so |PLUS_MINUS|
    is the game's final point difference. Use get_game_margins for a tidy
    one-row-per-game margin table.

    Parameters
    ----------
    season : ending year (2026 = the 2025-26 season) or API string '2025-26'
    season_type : 'Regular Season' or 'Playoffs'
    refresh : force a re-download even if a cached copy exists
    """
    season = normalize_season(season)
    tag = season_type.replace(" ", "")
    path = CACHE_DIR / f"leaguegames_{season}_{tag}.parquet"

    if path.exists() and not refresh:
        return pd.read_parquet(path)

    _throttle()
    df = leaguegamelog.LeagueGameLog(
        season=season,
        season_type_all_star=season_type,
    ).get_data_frames()[0]

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df = df.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    df["SEASON"] = season
    df["SEASON_TYPE"] = season_type

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def get_game_margins(
    seasons: int | str | list[int | str],
    season_type: str = "Regular Season",
    refresh: bool = False,
) -> pd.DataFrame:
    """Return one row per game with its final point difference (margin).

    Collapses the two team rows per game from get_league_game_log into a
    single row, keeping the winning side's positive margin. The `MARGIN`
    column is therefore the absolute final point difference (>= 1; NBA games
    cannot end tied). `seasons` may be a single season or a list of them.

    Games that were scheduled but never played are dropped. They show up in the
    league log as all-zero rows with a null W/L; across the last twenty seasons
    the only one is 2012-13's BOS/IND game of 2013-04-16, cancelled after the
    Boston Marathon bombing. Left in, it becomes a phantom margin of 0, which
    silently poisons any model whose support starts at 1 -- the geometric and
    the shifted negative binomial both return a log-likelihood of -inf.

    Note the test is W/L and points, deliberately not minutes: MIN is zero for
    every row before roughly 1970, so filtering on it would silently discard the
    entire early history rather than one cancelled game.
    """
    if isinstance(seasons, (int, str)):
        seasons = [seasons]

    frames = []
    for season in seasons:
        games = get_league_game_log(season, season_type, refresh=refresh)
        games = games[games["WL"].notna() & (games["PTS"] > 0)]
        # One row per game: the winner's margin is the positive PLUS_MINUS.
        margins = (
            games.groupby("GAME_ID")
            .agg(
                GAME_DATE=("GAME_DATE", "first"),
                SEASON=("SEASON", "first"),
                MARGIN=("PLUS_MINUS", lambda s: int(s.abs().iloc[0])),
            )
            .reset_index()
        )
        frames.append(margins)

    return pd.concat(frames, ignore_index=True).sort_values(
        ["GAME_DATE", "GAME_ID"]
    ).reset_index(drop=True)
