"""PDF card: form/streak maths, league ranks, rendering, and email attachment."""

from __future__ import annotations

from datetime import date as Date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from nhl_engine import email, report
from nhl_engine.audit.ledger import LedgerRow
from nhl_engine.config import Config, Credentials, Delivery
from nhl_engine.data.availability import Availability, append
from nhl_engine.features.props import GoalieProjection, SkaterProjection
from nhl_engine.features.starters import Starter
from nhl_engine.pipeline import GameCard, PropContext, SlateCard, TeamInputs
from tests.nhl.test_phase2 import LEAGUE, STRONG, WEAK, _inputs, _sim

SLATE = Date(2026, 10, 10)


def _games(rows: list[tuple[str, str, int, int]]) -> pd.DataFrame:
    recs = []
    for i, (d, ha, gf, ga) in enumerate(rows):
        for sit in ("all", "5on5"):
            recs.append(
                {
                    "gameId": i,
                    "gameDate": Date.fromisoformat(d),
                    "season": 2026,
                    "situation": sit,
                    "home_or_away": ha,
                    "goalsFor": gf,
                    "goalsAgainst": ga,
                }
            )
    return pd.DataFrame(recs)


def test_team_form_streak_and_splits():
    mp = MagicMock()
    mp.team_games.return_value = _games(
        [
            ("2026-10-01", "HOME", 4, 1),
            ("2026-10-02", "AWAY", 2, 3),
            ("2026-10-04", "HOME", 3, 3),  # goal tie -> shootout, not a W/L
            ("2026-10-05", "AWAY", 5, 2),
            ("2026-10-07", "HOME", 2, 1),
            ("2026-10-08", "AWAY", 1, 0),
            ("2026-10-09", "HOME", 6, 2),
            ("2026-10-10", "HOME", 0, 9),  # slate day -> excluded
        ]
    )
    f = report.team_form(mp, "X", SLATE, season=2026)
    assert f.games == 7 and f.record == "5-1"  # situation rows not double counted
    assert f.streak == "W4"
    assert f.last5 == "4-0 (1 SO)"
    assert f.last5_home == "3-0 (1 SO)" and f.last5_away == "2-1"
    assert f.gf5 == 3.4 and f.ga5 == 1.6


def test_team_form_empty_and_losing_streak():
    mp = MagicMock()
    mp.team_games.return_value = _games([])
    f = report.team_form(mp, "X", SLATE, season=2026)
    assert f.record == "0 GP" and f.streak == "--" and f.last5 == "--"
    mp.team_games.return_value = _games(
        [("2026-10-01", "HOME", 1, 2), ("2026-10-03", "AWAY", 0, 1)]
    )
    f = report.team_form(mp, "X", SLATE, season=2026)
    assert f.streak == "L2" and f.last5_home == "0-1" and f.last5_away == "0-1"


def test_league_ranks_direction():
    ranks = report.league_ranks({"S": STRONG, "W": WEAK, "M": LEAGUE})
    assert ranks["S"] == {"xgf60_5v5": 1, "xga60_5v5": 1, "pp_xgf60": 1, "pk_xga60": 1}
    assert ranks["W"]["xgf60_5v5"] == 3 and ranks["W"]["xga60_5v5"] == 3
    assert ranks["M"]["pk_xga60"] == 2


def _row(market: str, side: str, edge: float, *, buy: bool, entity: str = "") -> LedgerRow:
    return LedgerRow(
        SLATE.isoformat(),
        "A @ H",
        "H",
        "A",
        market,
        side,
        entity,
        6.5,
        "incl_ot_so",
        "dk",
        -110,
        3,
        0.5,
        0.5 + edge,
        0.0,
        edge,
        edge * 1.9,
        "Strong" if buy else "Lean",
        [] if buy else ["probation"],
        buy,
    )


def _card(tmp_path: Path) -> tuple[SlateCard, report.ReportContext]:
    home = _inputs("H", STRONG, "confirmed")
    away = TeamInputs(
        "A",
        dict(WEAK),
        {k: 0.5 for k in WEAK},
        0,
        "team_rate",
        Starter("A", 2, "A G", "expected", "rotowire", None),
    )
    sim = _sim(STRONG, WEAK, seed=1)
    from nhl_engine.models import markets

    game = GameCard("A @ H", "H", "A", "ev1", home, away, MagicMock(), sim, markets.summary(sim))
    game.rows = [
        _row("game_ml", "H", 0.07, buy=True),
        _row("game_total", "over", 0.03, buy=False),
        _row("sk_sog", "over", 0.12, buy=False, entity="Star Winger"),
    ]
    props = PropContext()
    props.skaters[("H", "star winger")] = SkaterProjection(
        9, "Star Winger", "H", "F", 19 * 60, 10.0, 1.2, 1.5, 2.7, 0.4, 5, 82
    )
    props.skaters[("H", "fourth liner")] = SkaterProjection(
        10, "Fourth Liner", "H", "F", 9 * 60, 5.0, 0.3, 0.3, 0.6, 0.0, 5, 82
    )
    props.goalies[("H", "h g")] = GoalieProjection(1, "H G", "H", 0.912, 300, 5)
    card = SlateCard(SLATE, 2026, "t", "pdf", "v1", [game], ["X @ Y: no quotes"], props=props)

    append(
        tmp_path,
        [
            Availability(
                SLATE.isoformat(),
                "A",
                77,
                "Hurt Guy",
                "out",
                "rotowire",
                "",
                "2026-10-10T10:00",
                role="D",
            )
        ],
    )
    append(
        tmp_path,
        [
            Availability(
                SLATE.isoformat(), "A", 78, "Back Guy", "out", "rotowire", "", "2026-10-10T09:00"
            )
        ],
    )
    append(
        tmp_path,
        [
            Availability(
                SLATE.isoformat(), "A", 78, "Back Guy", "in", "rotowire", "", "2026-10-10T11:00"
            )
        ],
    )

    mp = MagicMock()
    mp.team_games.return_value = _games(
        [("2026-10-08", "HOME", 3, 2), ("2026-10-09", "AWAY", 1, 4)]
    )
    ctx = report.build_context(
        card, mp=mp, data_dir=tmp_path, all_rates={"H": STRONG, "A": WEAK, "M": LEAGUE}
    )
    return card, ctx


def test_build_context_and_render(tmp_path: Path):
    card, ctx = _card(tmp_path)
    assert ctx.n_ranked == 3 and ctx.ranks["H"]["xgf60_5v5"] == 1
    assert ctx.out["A"] == ["Hurt Guy (out, D)"] and ctx.out["H"] == []  # Back Guy cleared
    assert [p.name for p in ctx.skaters["H"]] == ["Star Winger", "Fourth Liner"]
    assert ctx.goalies["H"] is not None and ctx.goalies["H"].name == "H G"
    assert ctx.form["H"].record == "1-1" and ctx.form["H"].streak == "L1"

    html = report.render_html(card, ctx)
    for needle in (
        "Best bets",
        "Tonight's buys",
        "game_ml",
        "H G",
        "Hurt Guy (out, D)",
        "Star Winger (F, 19 min, 0.85 pts/g, 3.2 SOG/g)",
        "H G (G, .912 SV% on 300 shots)",
        "#1/3",
        "#3/3",
        "L5 1-1",
        "home 1-0",
        "away 0-1",
        "L1",
        "research only",
        "X @ Y: no quotes",
        "A G",
        "expected",
    ):
        assert needle in html, needle
    assert "Back Guy" not in html and "weather" not in html.lower()


def test_write_pdf_and_email_attaches_it(tmp_path: Path):
    card, ctx = _card(tmp_path)
    path = report.write_pdf(card, ctx, report.pdf_path(tmp_path / "out", SLATE, "pdf"))
    assert path.name == "card_2026-10-10_pdf.pdf" and path.read_bytes()[:5] == b"%PDF-"

    txt = tmp_path / "out" / "card.txt"
    txt.write_text("card")
    cfg = Config(
        creds=Credentials(gmail_user="u@x", gmail_app_password="p"),
        delivery=Delivery(email_to="to@x"),
    )
    with patch("nhl_engine.email.smtplib.SMTP_SSL") as smtp:
        email.send_card(cfg, card, {"txt": txt, "pdf": path})
    msg = smtp.return_value.__enter__.return_value.send_message.call_args.args[0]
    atts = {a.get_filename(): a.get_content_type() for a in msg.iter_attachments()}
    assert atts == {"card.txt": "text/plain", "card_2026-10-10_pdf.pdf": "application/pdf"}


def test_the_leans_block_prints_tonight_and_the_record(tmp_path: Path):
    from engine_common.bands import BandRead

    card, ctx = _card(tmp_path)
    assert "Graded-only leans" not in report.render_html(card, ctx)
    ctx.leans = [BandRead("ML lean: home favourite >= 65%", [0.5, -1.0], [0.5, -1.0])]
    ctx.lean_tonight = {"ML lean: home team vs a road back-to-back": ["H ML (A @ H)"]}
    html = report.render_html(card, ctx)
    assert "Graded-only leans (not bets)" in html
    assert "1-1, -0.50u" in html and "probation" in html
    assert "H ML (A @ H)" in html and "no graded rows yet" in html
    assert "&amp;mdash;" not in html


def test_the_leans_block_says_when_tonight_is_unread(tmp_path: Path):
    from engine_common.bands import BandRead

    card, ctx = _card(tmp_path)
    ctx.leans = [BandRead("ML lean: home favourite >= 65%", [0.5], [0.5])]
    ctx.lean_note = "Tonight's back-to-backs are unread (NHL schedule unavailable)."
    assert "back-to-backs are unread" in report.render_html(card, ctx)


def test_lean_b2b_reads_past_nights_from_a_kept_cache_and_flags_tonight(monkeypatch):
    from nhl_engine import cli

    calls: list[tuple[int, Date]] = []

    class Fake:
        def __init__(self, *a, cache_ttl: int = 300, **k):
            self.ttl = cache_ttl

        def schedule_or_none(self, day: Date):
            calls.append((self.ttl, day))
            return None if day == Date(2026, 10, 20) else []

    monkeypatch.setattr(cli, "NHLAPIClient", Fake)
    monkeypatch.setattr(cli, "_nhlapi", lambda: Fake())
    _, unread = cli._lean_b2b(["2026-10-10"], Date(2026, 10, 21))
    assert unread
    assert {d for t, d in calls if t == cli.FOREVER} == {Date(2026, 10, 9), Date(2026, 10, 10)}


def test_lean_b2b_counts_an_empty_slate_schedule_as_unread(monkeypatch):
    from nhl_engine import cli

    class Fake:
        def __init__(self, *a, **k):
            pass

        def schedule_or_none(self, day: Date):
            return []

    monkeypatch.setattr(cli, "NHLAPIClient", Fake)
    monkeypatch.setattr(cli, "_nhlapi", lambda: Fake())
    assert cli._lean_b2b([], Date(2026, 10, 21))[1]


def test_lean_long_road_flags_an_unread_slate(monkeypatch):
    from nhl_engine import cli
    from nhl_engine.schemas import Game

    def fake_schedule(day: Date):
        if day == Date(2026, 10, 21):
            return None
        return [Game(game_date=day, home="X", away="A")] if day.day % 2 else []

    class Fake:
        def __init__(self, *a, **k):
            pass

        def schedule_or_none(self, day: Date):
            return fake_schedule(day)

    monkeypatch.setattr(cli, "NHLAPIClient", Fake)
    monkeypatch.setattr(cli, "_nhlapi", lambda: Fake())
    road, unread = cli._lean_long_road(["2026-10-15", "2026-10-19"], Date(2026, 10, 21))
    assert unread and road >= {"2026-10-15|A", "2026-10-19|A"}


def test_best_bets_rank_tier_then_edge_one_per_game_market():
    a = _row("game_ml", "H", 0.03, buy=True)
    b = _row("game_ml", "A", 0.05, buy=True)
    c = _row("game_total", "over", 0.04, buy=True)
    d = _row("game_pl", "H", 0.09, buy=False)
    a.tier, b.tier, c.tier = "Strong buy", "Moderate buy", "Moderate buy"
    best = report.best_bets([d, c, b, a])
    assert [(r.market, r.side) for r in best] == [("game_ml", "H"), ("game_total", "over")]


def test_best_bet_line_shows_the_anchored_prob_and_skips_the_arithmetic():
    r = _row("game_total", "under", 0.03, buy=True)
    r.model_prob, r.bet_prob, r.consensus = 0.57, 0.536, 0.506
    r.reasons = [
        "model 0.536 vs consensus 0.506 edge +0.030 EV +0.021",
        "anchored 0.60 to market: sim 0.570 -> bet 0.536",
        "goalies confirmed",
    ]
    html = report._best_bets_block([r])
    assert "bet 54% (sim 57%) vs market 51%" in html and "— goalies confirmed" in html
    r.reasons = r.reasons[:2]
    assert "— " not in report._best_bets_block([r]).split("</i>")[1].split("</li>")[0]
