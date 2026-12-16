"""Tests for the auto-expiring bowl-season opt-out / winter-portal adjustment."""

from __future__ import annotations

from datetime import date

from cfb_engine.config import Config, ModelParams
from cfb_engine.data.cfbd import CFBDClient, RatingBook, TeamRating
from cfb_engine.data.injuries import InjuryRow
from cfb_engine.data.portal import build_winter_portal_book, winter_portal_note
from cfb_engine.data.starters import Starter
from cfb_engine.market.board import GameOdds
from cfb_engine.market.ev import MarketQuote
from cfb_engine.models.montecarlo import MonteCarlo
from cfb_engine.pipeline import Pipeline
from cfb_engine.schemas import Game, TeamGameInfo


def _make_game(home: str = "Tulsa", away: str = "Kennesaw State") -> Game:
    return Game(
        game_id="g1",
        game_date=date(2026, 12, 16),
        commence_time_utc="2026-12-16T01:00:00Z",
        home=TeamGameInfo(name=home, abbrev="TLS", is_home=True),
        away=TeamGameInfo(name=away, abbrev="KNST", is_home=False),
    )


def _make_odds(home_spread: float = -4.0, total: float = 53.5) -> GameOdds:
    odds = GameOdds(matchup="KNST @ TLS")
    odds.add_ml("TLS", MarketQuote("draftkings", -190.0))
    odds.add_ml("KNST", MarketQuote("draftkings", 160.0))
    odds.add_spread(home_spread, "TLS", MarketQuote("draftkings", -110.0))
    odds.add_spread(home_spread, "KNST", MarketQuote("draftkings", -110.0))
    odds.add_total(total, True, MarketQuote("draftkings", -110.0))
    odds.add_total(total, False, MarketQuote("draftkings", -110.0))
    return odds


def test_bowl_window_activates_for_bowls_and_auto_expires() -> None:
    pipe = Pipeline(Config(model=ModelParams(bowl_expires="2027-01-25")))
    # Regular season & conference championship week: off
    assert not pipe._is_bowl_slate(date(2026, 10, 17))
    assert not pipe._is_bowl_slate(date(2026, 12, 5))
    assert not pipe._is_bowl_slate(date(2026, 12, 11))
    # Bowl window (Dec 12 .. Jan 25): on
    assert pipe._is_bowl_slate(date(2026, 12, 12))
    assert pipe._is_bowl_slate(date(2026, 12, 16))
    assert pipe._is_bowl_slate(date(2027, 1, 1))
    assert pipe._is_bowl_slate(date(2027, 1, 25))
    # Expired after Jan 25, 2027: off (including next season's Dec 2027 bowls)
    assert not pipe._is_bowl_slate(date(2027, 1, 26))
    assert not pipe._is_bowl_slate(date(2027, 12, 18))

    disabled = Pipeline(Config(model=ModelParams(bowl_expires="")))
    assert not disabled._is_bowl_slate(date(2026, 12, 16))


def test_winter_portal_book_filters_strictly_by_date_and_summarizes() -> None:
    entries: list[dict[str, object]] = [
        # Pre-winter (old spring window): ignored
        {"firstName": "Old", "lastName": "Guy", "position": "QB", "origin": "Tulsa", "transferDate": "2026-04-20T00:00:00Z", "stars": 3},
        # Winter portal before slate: kept
        {"firstName": "Baylor", "lastName": "Hayes", "position": "QB", "origin": "Tulsa", "transferDate": "2026-12-01T02:00:00Z", "stars": None},
        {"firstName": "Tyson", "lastName": "Williams", "position": "CB", "origin": "Tulsa", "transferDate": "2026-12-09T02:00:00Z", "stars": 3},
        # Future entry after slate date: dropped (no lookahead)
        {"firstName": "Future", "lastName": "Exit", "position": "WR", "origin": "Tulsa", "transferDate": "2026-12-20T02:00:00Z", "stars": 4},
    ]
    book = build_winter_portal_book(entries, 2026, through_date="2026-12-16")
    assert len(book["tulsa"]) == 2
    assert [e.player for e in book["tulsa"]] == ["Baylor Hayes", "Tyson Williams"]
    note = winter_portal_note(book, "Tulsa", "Kennesaw State")
    assert note == "Bowl portal: Tulsa 2 out incl. QB Baylor Hayes"


def test_bowl_pricing_pulls_toward_market_and_discounts_portal_qb_on_ratings_half() -> None:
    cfg = Config(
        model=ModelParams(
            n_sims=2000,
            market_blend=0.35,
            bowl_market_blend=0.60,
            bowl_qb_out_pts=2.2,
            bowl_expires="2027-01-25",
        ),
        injury_qb_pts=0.0,
    )
    pipe = Pipeline(cfg)
    game = _make_game()
    # Ratings say Tulsa by much more than the market (-4.0) because ratings don't see opt-outs.
    ratings = RatingBook(
        ratings={
            "tulsa": TeamRating("Tulsa", offense=35.0, defense=20.0),
            "kennesaw state": TeamRating("Kennesaw State", offense=22.0, defense=30.0),
        },
        league_avg=26.5,
    )
    odds = _make_odds(home_spread=-4.0, total=53.5)
    mc = MonteCarlo(cfg.model)

    reg_recs = pipe._price_game(game, odds, ratings, {}, mc, bowl_active=False)
    reg_tls_ats = next(r for r in reg_recs if r.market == "game_ats" and r.selection.startswith("TLS"))

    winter_portal = build_winter_portal_book(
        [
            {"firstName": "Baylor", "lastName": "Hayes", "position": "QB", "origin": "Tulsa", "transferDate": "2026-12-01T00:00:00Z", "stars": 3},
        ],
        2026,
        through_date="2026-12-16",
    )
    starters = {
        "tulsa": Starter(player_id="p1", name="Baylor Hayes", attempts=250, share=0.92, missed_last_week=False),
    }
    bowl_recs = pipe._price_game(
        game,
        odds,
        ratings,
        {},
        mc,
        starters=starters,
        bowl_active=True,
        winter_portal=winter_portal,
    )
    bowl_tls_ats = next(r for r in bowl_recs if r.market == "game_ats" and r.selection.startswith("TLS"))

    # Higher market blend + ratings-side QB penalty should noticeably reduce Tulsa's model prob vs regular season.
    assert bowl_tls_ats.model_prob < reg_tls_ats.model_prob - 0.04
    assert any("Bowl opt-out blend: 60% market" in r for r in bowl_tls_ats.reasons)
    assert any("Bowl portal: Tulsa 1 out incl. QB Baylor Hayes" in r for r in bowl_tls_ats.reasons)
    assert any("TLS bowl QB out (Baylor Hayes, portal): -0.9 ratings-side" in r for r in bowl_tls_ats.reasons)


def test_bowl_qb_injury_absence_caught_when_not_in_portal() -> None:
    cfg = Config(model=ModelParams(n_sims=2000, bowl_market_blend=0.60, bowl_qb_out_pts=2.2))
    pipe = Pipeline(cfg)
    game = _make_game()
    ratings = RatingBook(
        ratings={
            "tulsa": TeamRating("Tulsa", offense=30.0, defense=24.0),
            "kennesaw state": TeamRating("Kennesaw State", offense=25.0, defense=27.0),
        },
        league_avg=26.5,
    )
    odds = _make_odds(home_spread=-4.0, total=53.5)
    mc = MonteCarlo(cfg.model)
    starters = {
        "tulsa": Starter(player_id="p1", name="Baylor Hayes", attempts=200, share=0.85, missed_last_week=False),
    }
    injuries = {
        "tulsa": [
            InjuryRow(
                player="Baylor Hayes",
                player_id="1",
                team="tulsa",
                position="QB",
                designation="Out",
                injury_type="Opt Out",
                expected_return="",
                game_start="",
            )
        ]
    }
    recs = pipe._price_game(
        game, odds, ratings, {}, mc, injuries=injuries, starters=starters, bowl_active=True
    )
    tls_ats = next(r for r in recs if r.market == "game_ats" and r.selection.startswith("TLS"))
    assert any("TLS bowl QB out (Baylor Hayes, injury): -0.9 ratings-side" in r for r in tls_ats.reasons)


def test_winter_portal_cfbd_ttl_uses_short_default_not_long_ttl() -> None:
    cli = CFBDClient(api_key="test", cache_dir=None)
    assert cli._ttl("/player/portal", {"year": 2027}) == cli.cache_ttl
    assert cli._ttl("/player/portal", {"year": 2025}) == 30 * 86400


def test_neutral_site_bowl_does_not_over_subtract_hfa() -> None:
    from cfb_engine.features.context import GameContext

    cfg = Config(model=ModelParams(n_sims=4000, bowl_market_blend=0.60, home_field_pts=2.4))
    pipe = Pipeline(cfg)
    game = _make_game()
    ratings = RatingBook(
        ratings={
            "tulsa": TeamRating("Tulsa", offense=27.0, defense=27.0),
            "kennesaw state": TeamRating("Kennesaw State", offense=27.0, defense=27.0),
        },
        league_avg=27.0,
    )
    odds = _make_odds(home_spread=0.0, total=54.0)
    mc = MonteCarlo(cfg.model)
    ctx_book = {frozenset({"tulsa", "kennesaw state"}): GameContext(neutral_site=True)}
    recs = pipe._price_game(game, odds, ratings, ctx_book, mc, bowl_active=True)
    tls_ml = next(r for r in recs if r.market == "game_ml" and r.selection.startswith("TLS"))
    # Equal teams at a neutral site with a pick'em spread must stay ~50%, not biased -1.44 pts away.
    assert abs(tls_ml.model_prob - 0.5) < 0.03


def test_regular_season_game_on_dec_12_skips_bowl_pricing(monkeypatch) -> None:
    from cfb_engine.data.cfbd import GameMeta

    cfg = Config(model=ModelParams(n_sims=1000, bowl_expires="2027-01-25"))
    pipe = Pipeline(cfg)
    schedule = [
        GameMeta(
            home="Navy",
            away="Army",
            start_date="2026-12-12T20:00:00.000Z",
            neutral_site=True,
            venue_id=None,
            week=16,
            season_type="regular",
        ),
        GameMeta(
            home="Tulsa",
            away="Kennesaw State",
            start_date="2026-12-12T23:00:00.000Z",
            neutral_site=True,
            venue_id=None,
            week=1,
            season_type="postseason",
        ),
    ]
    monkeypatch.setattr(pipe.cfbd, "fetch_schedule", lambda season: schedule)
    reg_pairs = pipe._regular_season_pairs(2026, date(2026, 12, 12))
    assert frozenset({"navy", "army"}) in reg_pairs
    assert frozenset({"tulsa", "kennesaw state"}) not in reg_pairs


def test_bowl_portal_qb_priced_even_when_injury_feed_disabled(monkeypatch) -> None:
    from cfb_engine.data.advanced import AdvancedBook
    from cfb_engine.schemas import Slate

    cfg = Config(
        injury_feed=False,
        ensemble=False,
        efficiency=False,
        vsin_splits=False,
        espn_color=False,
        model=ModelParams(n_sims=1000, bowl_market_blend=0.60, bowl_qb_out_pts=2.2),
    )
    pipe = Pipeline(cfg)
    game = _make_game()
    odds = _make_odds(home_spread=-4.0, total=53.5)
    ratings = RatingBook(
        ratings={
            "tulsa": TeamRating("Tulsa", offense=30.0, defense=24.0),
            "kennesaw state": TeamRating("Kennesaw State", offense=25.0, defense=27.0),
        },
        league_avg=26.5,
    )
    wp = build_winter_portal_book(
        [{"firstName": "Baylor", "lastName": "Hayes", "origin": "Tulsa", "position": "QB", "stars": 3, "transferDate": "2026-12-01T12:00:00.000Z"}],
        season=2026,
        through_date="2026-12-15",
    )
    starters = {
        "tulsa": Starter(player_id="p1", name="Baylor Hayes", attempts=200, share=0.85, missed_last_week=False),
    }
    monkeypatch.setattr(pipe.cfbd, "available", lambda: False)
    monkeypatch.setattr(pipe.cfbd, "fetch_ratings", lambda season: ratings)
    monkeypatch.setattr(pipe.cfbd, "fetch_schedule", lambda season: [])
    monkeypatch.setattr(pipe.cfbd, "fetch_portal", lambda season: {})
    monkeypatch.setattr(pipe.cfbd, "fetch_winter_portal", lambda season, d: wp)
    monkeypatch.setattr(pipe.cfbd, "fetch_starters", lambda season, w: starters)
    monkeypatch.setattr(
        pipe.cfbd, "fetch_advanced", lambda season: AdvancedBook({}, 0.0, 0.0, 0.0, 0.0)
    )
    recs = pipe.run(
        date(2026, 12, 15),
        slate=Slate(slate_date=date(2026, 12, 15), games=[game]),
        board={game.matchup(): odds},
        early=True,
    )
    tls_ats = next(r for r in recs if r.market == "game_ats" and r.selection.startswith("TLS"))
    assert any("TLS bowl QB out (Baylor Hayes, portal): -0.9 ratings-side" in r for r in tls_ats.reasons)
