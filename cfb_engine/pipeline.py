"""Daily orchestration: slate + market -> score projections -> priced,
tiered recommendations for moneyline, ATS, and totals.

The flow mirrors the sibling MLB engine: pull the board (which doubles as the
schedule), build each game's expected margin/total from team ratings blended
toward the market, Monte Carlo the score, price every side against the book,
calibrate, and classify into Strong / Moderate / Pass.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date as Date

from cfb_engine.audit import novig, shop, snapshot
from cfb_engine.calibration import Calibrator, ConfidenceShrink
from cfb_engine.config import Config
from cfb_engine.data.advanced import AdvancedBook, parse_advanced
from cfb_engine.data.cfbd import CFBDClient, RatingBook
from cfb_engine.data.efficiency import EfficiencyProvider, blend_efficiency
from cfb_engine.data.ensemble import EnsembleProvider, ModelRatings, blend_ensemble
from cfb_engine.data.espn import ESPNColor
from cfb_engine.data.injuries import (
    InjuryBook,
    NewsItem,
    fetch_injury_report,
    fetch_news,
    injury_note,
    log_availability,
    unavailable_for,
)
from cfb_engine.data.kalshi import KalshiClient
from cfb_engine.data.oddsapi import Board, OddsAPIClient
from cfb_engine.data.portal import (
    PortalBook,
    WinterPortalBook,
    portal_note,
    winter_portal_for,
    winter_portal_note,
)
from cfb_engine.data.preseason import stability_factor
from cfb_engine.data.ratings import build_rating_book
from cfb_engine.data.returning import ReturningBook, build_returning_book
from cfb_engine.data.roster import RosterBook
from cfb_engine.data.starters import StarterBook, starter_absent
from cfb_engine.data.teamnames import school_key
from cfb_engine.data.vsin import hfa_for, hfa_note
from cfb_engine.data.vsin_splits import Split, SplitBook, SplitsProvider, lookup
from cfb_engine.data.watch import fetch_watch_book
from cfb_engine.features.adjustments import Adjustment, compute_adjustment
from cfb_engine.features.context import ContextBook, build_context_book, context_for
from cfb_engine.market import keys, unitranks
from cfb_engine.market.board import GameOdds
from cfb_engine.market.confidence import (
    MatchupSignal,
    build_signal,
    confidence_adjustment,
    market_veto,
)
from cfb_engine.market.drift import DriftGate
from cfb_engine.market.ev import EVResult, MarketQuote, anchor_to_market, evaluate
from cfb_engine.market.gradedonly import GradedOnly
from cfb_engine.market.linevalue import drift_probability
from cfb_engine.market.mlsharp import SharpGate
from cfb_engine.market.ordering import order_recs
from cfb_engine.market.priceband import PriceBand
from cfb_engine.market.strongest import without_situational
from cfb_engine.market.tiers import Tier, bump_tier, classify
from cfb_engine.models.markov import DriveShape, MarkovSim
from cfb_engine.models.montecarlo import (
    ExpectedGame,
    GameSimResult,
    MonteCarlo,
    market_win_prob,
)
from cfb_engine.output.brief import GameBrief, build_briefs
from cfb_engine.recommendations import Recommendation
from cfb_engine.schemas import Game, Slate

logger = logging.getLogger(__name__)


@dataclass
class _Means:
    exp_margin: float
    exp_total: float
    source: str  # "ratings+market" | "market" | "ratings"


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        *,
        odds: OddsAPIClient | None = None,
        cfbd: CFBDClient | None = None,
        calibrator: Calibrator | None = None,
        kalshi: KalshiClient | None = None,
    ) -> None:
        self.cfg = cfg
        self.kalshi = kalshi or KalshiClient()
        self.odds = odds or OddsAPIClient(
            cfg.creds.odds_api_key,
            regions=cfg.odds_regions,
            cache_dir=cfg.odds_cache_dir,
            cache_ttl=cfg.odds_cache_ttl,
        )
        self.cfbd = cfbd or CFBDClient(cfg.creds.cfbd_api_key)
        self.ensemble = EnsembleProvider(cfg.cache_dir, cfg.models_dir)
        self.efficiency = EfficiencyProvider(self.cfbd)
        self.calibrator = calibrator or self._load_calibrator()
        self.shrink = (
            ConfidenceShrink(cfg.shrink_pivot, cfg.shrink_slope) if cfg.shrink_tails else None
        )
        self.advanced: AdvancedBook = parse_advanced([], {})
        self.news: dict[str, NewsItem] = {}
        self._roster: dict[int, RosterBook | None] = {}
        self.drift_gate = DriftGate.from_env()
        self.price_band = PriceBand.from_env()
        self.sharp_gate = SharpGate.from_env()
        self.graded_only = GradedOnly.from_env()
        self.splits_provider = SplitsProvider(cfg.cache_dir)
        self.splits: SplitBook = {}
        self.espn = ESPNColor(cfg.cache_dir / "espn")
        self.briefs: dict[str, GameBrief] = {}
        self._first_board: dict[str, snapshot.SideQuote] = {}
        self._opener: dict[str, snapshot.SideQuote] = {}
        self._novig: dict[str, snapshot.SideQuote] = {}
        self._top_defenses: frozenset[str] = frozenset()
        self._unit_ranks: unitranks.UnitRanks = {}
        self._early = False
        # The shadow price has its own draws so it never moves the engine's.
        self._shadow_mc = MonteCarlo(cfg.model)

    def _load_calibrator(self) -> Calibrator:
        if self.cfg.calibrate and self.cfg.calibration_file.exists():
            try:
                return Calibrator.from_json(self.cfg.calibration_file)
            except (ValueError, OSError) as exc:
                logger.warning("could not load calibration (%s); using identity", exc)
        return Calibrator.identity()

    def _slate_week(self, season: int, slate_date: Date) -> int:
        """The slate's week number, so efficiency is fit on earlier weeks only.

        Anything the schedule cannot place (bowls, a missing key) becomes week 99,
        which simply means "fit on the whole season so far" -- still leak-free,
        since a game cannot appear in the fit before it has been played.
        """
        target = slate_date.isoformat()
        weeks = [
            meta.week
            for meta in self.cfbd.fetch_schedule(season)
            if meta.week is not None
            and meta.season_type == "regular"
            and meta.start_date[:10] >= target
        ]
        return min(weeks) if weeks else 99

    def _early_top_defenses(
        self, sp: RatingBook | None, season: int, slate_date: Date
    ) -> frozenset[str]:
        """School keys of the top-ranked SP+ defenses, on the weeks their totals get the pull."""
        m = self.cfg.model
        if sp is None or m.top_def_rank <= 0 or season < m.top_def_from_season:
            return frozenset()
        if self._slate_week(season, slate_date) > m.top_def_max_week:
            return frozenset()
        ranked = sorted(sp.ratings.items(), key=lambda kv: kv[1].defense)
        return frozenset(key for key, _ in ranked[: m.top_def_rank])

    def _top_defense_side(self, game: Game) -> list[str]:
        """Abbreviations of the sides fielding a top-ranked defense this slate."""
        return [
            team.abbrev
            for team in (game.home, game.away)
            if school_key(team.name) in self._top_defenses
        ]

    def _load_unit_ranks(self, season: int, slate_date: Date) -> unitranks.UnitRanks:
        """Pre-slate CFBD unit ranks for promoted unit rules; empty if unavailable."""
        if not unitranks.rush_off_ats_enabled():
            return {}
        try:
            end = unitranks.prior_week(self.cfbd.fetch_schedule(season), slate_date)
            return unitranks.rank_teams(self.cfbd.fetch_unit_stats(season, end))
        except Exception as exc:  # noqa: BLE001
            logger.warning("unit ranks unavailable for %s: %s", slate_date, exc)
            return {}

    def _matches_rush_off_ats(
        self, ctx: _GameCtx, selection: str, team_side: str | None
    ) -> bool:
        """Check ``rush_off_top25_ats`` using full school names to avoid truncated-label collisions."""
        home = getattr(ctx.game, "home", None)
        away = getattr(ctx.game, "away", None)
        if team_side in ("home", "away") and home is not None and away is not None:
            team = home.name if team_side == "home" else away.name
            opp = away.name if team_side == "home" else home.name
            return unitranks.rush_off_ats_teams(team, opp, self._unit_ranks)
        return unitranks.rush_off_ats("game_ats", selection, ctx.matchup, self._unit_ranks)

    def _season(self, slate_date: Date) -> int:
        if self.cfg.season:
            return self.cfg.season
        # A January bowl/playoff slate belongs to the prior calendar year's season.
        return slate_date.year - 1 if slate_date.month <= 2 else slate_date.year

    def _is_bowl_slate(self, slate_date: Date) -> bool:
        """True only inside the bowl window (Dec 12 .. Jan 31) and on/before ``bowl_expires``."""
        expires_raw = self.cfg.model.bowl_expires.strip()
        if not expires_raw:
            return False
        try:
            expires = Date.fromisoformat(expires_raw)
        except ValueError:
            return False
        if slate_date > expires:
            return False
        return (slate_date.month == 12 and slate_date.day >= 12) or slate_date.month == 1

    def _regular_season_pairs(self, season: int, slate_date: Date) -> set[frozenset[str]]:
        """Team pairs scheduled as regular-season games on ``slate_date`` (e.g. Army-Navy)."""
        out: set[frozenset[str]] = set()
        for meta in self.cfbd.fetch_schedule(season):
            if meta.season_type != "regular":
                continue
            try:
                day = Date.fromisoformat(meta.start_date[:10])
            except ValueError:
                continue
            if abs((day - slate_date).days) <= 1:
                out.add(frozenset({school_key(meta.home), school_key(meta.away)}))
        return out

    def run(
        self,
        slate_date: Date,
        *,
        slate: Slate | None = None,
        board: Board | None = None,
        early: bool = False,
    ) -> list[Recommendation]:
        """Price ``slate_date``'s board.

        ``early`` prices it days ahead as a record only. It writes none of the
        slate's own files (first-seen board, per-book totals, availability log),
        so the day's card and the drift gate it reads are unchanged.
        """
        self._early = early
        fetched = slate is None or board is None
        if slate is None or board is None:
            slate, board = self.odds.fetch_board(slate_date)
        if not slate.games:
            logger.warning("no NCAAF games found for %s", slate_date)
            return []

        season = self._season(slate_date)
        sp = self.cfbd.fetch_ratings(season)
        self._top_defenses = self._early_top_defenses(sp, season, slate_date)
        self._unit_ranks = self._load_unit_ranks(season, slate_date)
        ratings = build_rating_book(sp, self.cfg.pff_dir, self.cfg.ratings_file)
        models: list[ModelRatings] = []
        if self.cfg.ensemble:
            models = self.ensemble.collect(season)
            if models:
                logger.info("ensemble: %s", ", ".join(f"{m.source}({len(m.net)})" for m in models))
                ratings = blend_ensemble(
                    ratings,
                    models,
                    blend=self.cfg.ensemble_blend,
                    weights=self.ensemble.weights(),
                    target_sd=self.cfg.ensemble_target_sd,
                )
        if self.cfg.efficiency:
            book = self.efficiency.book(season, self._slate_week(season, slate_date))
            if book is not None:
                logger.info(
                    "efficiency: %d teams (blend %.2f%s)",
                    len(book.ratings),
                    self.cfg.efficiency_blend,
                    ", fallback ratings" if ratings is None else "",
                )
                ratings = blend_efficiency(
                    ratings,
                    book,
                    blend=self.cfg.efficiency_blend,
                    league_avg=self.cfg.model.avg_team_points,
                )
        returning = build_returning_book(self.cfbd, season) if self.cfg.returning_pts > 0 else None
        ctx_book = build_context_book(self.cfbd, season, slate)
        portal = self.cfbd.fetch_portal(season)
        if portal:
            logger.info("portal book: %d teams", len(portal))
        bowl_active = self._is_bowl_slate(slate_date)
        regular_pairs = self._regular_season_pairs(season, slate_date) if bowl_active else set()
        winter_portal: WinterPortalBook = {}
        if bowl_active:
            winter_portal = self.cfbd.fetch_winter_portal(season, slate_date)
            if winter_portal:
                logger.info("bowl winter portal: %d teams", len(winter_portal))
        injuries: InjuryBook = {}
        starters: StarterBook = {}
        if self.cfg.injury_feed:
            injuries = fetch_injury_report()
            if injuries:
                self.news = fetch_news(cache=self.cfg.cache_dir / "injury_news.json")
        if injuries or (bowl_active and winter_portal):
            # Usage decides what an absence is worth, so injury and bowl-portal
            # absences are only read against who had been taking the snaps.
            starters = self.cfbd.fetch_starters(season, self._slate_week(season, slate_date))
            logger.info(
                "injury feed: %d teams, usage book %d teams", len(injuries), len(starters)
            )
        # Fetched every run (disk-cached): priced by marking/Markov when enabled,
        # and always read by the card's unit matchups, so a reused pipeline never
        # carries another season's book forward.
        self.advanced = self.cfbd.fetch_advanced(season)
        if self.advanced.teams:
            logger.info("advanced stats: %d teams", len(self.advanced.teams))
        if self.cfg.vsin_splits:
            self.splits = self.splits_provider.fetch(slate)
        if early:
            self._first_board = {}
            self._opener = snapshot.load(self.cfg.opener_file(slate_date))
        else:
            self._baseline_board(slate_date, slate, board)
        self._novig = {}
        if fetched and not early:
            self._capture_books(slate_date, slate, board)
            self._capture_novig(slate_date, slate)
        try:
            self.briefs = build_briefs(
                self.cfbd,
                season,
                slate,
                ctx_book=ctx_book,
                injuries=injuries,
                hfa_default=self.cfg.model.home_field_pts,
                hfa_enabled=self.cfg.vsin_hfa,
                color=(
                    self.espn.fetch(slate_date, [(g.home.name, g.away.name) for g in slate.games])
                    if self.cfg.espn_color
                    else None
                ),
                models=models,
                advanced=self.advanced,
                watch=fetch_watch_book(awards_file=self.cfg.cache_dir / "awards_watch.json"),
            )
        except Exception as exc:  # context only; the card renders without it
            logger.warning("game briefs unavailable: %s", exc)
            self.briefs = {}
        mc = MonteCarlo(self.cfg.model)
        markov = MarkovSim(self.cfg.model) if self.cfg.sim_engine == "markov" else None

        recs: list[Recommendation] = []
        for game in slate.games:
            odds = board.get(game.matchup())
            if odds is None:
                continue
            pair = frozenset({school_key(game.home.name), school_key(game.away.name)})
            game_bowl = bowl_active and pair not in regular_pairs
            recs.extend(
                self._price_game(
                    game,
                    odds,
                    ratings,
                    ctx_book,
                    mc,
                    markov,
                    returning,
                    portal,
                    injuries,
                    starters,
                    season=season,
                    bowl_active=game_bowl,
                    winter_portal=winter_portal if game_bowl else None,
                )
            )
        for r in recs:
            r.brief = self.briefs.get(r.game_id)
        return order_recs(recs)

    # -- per game ---------------------------------------------------------
    def _price_game(
        self,
        game: Game,
        odds: GameOdds,
        ratings: RatingBook | None,
        ctx_book: ContextBook,
        mc: MonteCarlo,
        markov: MarkovSim | None = None,
        returning: ReturningBook | None = None,
        portal: PortalBook | None = None,
        injuries: InjuryBook | None = None,
        starters: StarterBook | None = None,
        season: int = 0,
        bowl_active: bool = False,
        winter_portal: WinterPortalBook | None = None,
    ) -> list[Recommendation]:
        home_hfa = hfa_for(game.home.name, self.cfg.model.home_field_pts, enabled=self.cfg.vsin_hfa)
        top_def = self._top_defense_side(game)
        bowl_blend = self.cfg.model.bowl_market_blend if bowl_active else None
        total_blend = self.cfg.model.top_def_total_blend if top_def else None
        means = self._means(
            game, odds, ratings, home_hfa, total_blend=total_blend, blend=bowl_blend
        )
        if means is None:
            return []
        game_ctx = context_for(ctx_book, game.home.name, game.away.name)
        # Only the ratings portion of a blended mean includes ``home_hfa``; the
        # market spread already reflects neutral sites. Scale the HFA removal to
        # match what ``_means`` actually added so neutral bowls do not inherit a
        # phantom away-team bias.
        effective_hfa = home_hfa
        if means.source == "ratings+market":
            w = self.cfg.model.market_blend if bowl_blend is None else bowl_blend
            effective_hfa = home_hfa * (1.0 - w)
        elif means.source == "market":
            effective_hfa = 0.0
        adj = compute_adjustment(
            game_ctx, self.cfg.features, effective_hfa, game.home.abbrev, game.away.abbrev
        )
        situational = (
            adj.margin_delta
            - compute_adjustment(
                game_ctx,
                without_situational(self.cfg.features),
                effective_hfa,
                game.home.abbrev,
                game.away.abbrev,
            ).margin_delta
        )
        if returning is not None:
            delta = returning.margin_delta(
                game.home.name,
                game.away.name,
                self.cfg.returning_pts,
                self.cfg.returning_max_pts,
            )
            if abs(delta) >= 0.05:
                adj.margin_delta += delta
                side = game.home.abbrev if delta > 0 else game.away.abbrev
                adj.reasons.append(f"{side} returns more production ({delta:+.1f})")
        if means.source == "ratings":
            self._apply_roster(adj, game, season)
        if top_def and means.source == "ratings+market":
            adj.reasons.append(
                f"Top-{self.cfg.model.top_def_rank} defense ({'/'.join(top_def)}): "
                f"total {self.cfg.model.top_def_total_blend:.0%} to market"
            )
        if portal:
            note = portal_note(portal, game.home.name, game.away.name)
            if note is not None:
                adj.reasons.append(note)
        vsin = hfa_note(game.home.name, self.cfg.model.home_field_pts, enabled=self.cfg.vsin_hfa)
        if vsin is not None:
            adj.reasons.append(vsin)
        if injuries:
            note = injury_note(injuries, game.home.name, game.away.name)
            if note is not None:
                adj.reasons.append(note)
            self._record_absences(adj, game, odds, injuries, starters or {})
        if bowl_active:
            if means.source == "ratings+market":
                adj.reasons.append(
                    f"Bowl opt-out blend: {self.cfg.model.bowl_market_blend:.0%} market "
                    f"(exp {self.cfg.model.bowl_expires})"
                )
            if winter_portal:
                wp_note = winter_portal_note(winter_portal, game.home.name, game.away.name)
                if wp_note is not None:
                    adj.reasons.append(wp_note)
            self._apply_bowl_qb_absences(
                adj,
                game,
                means.source,
                injuries or {},
                winter_portal or {},
                starters or {},
            )
        exp = ExpectedGame(
            exp_margin=means.exp_margin + adj.margin_delta,
            exp_total=max(0.0, means.exp_total + adj.total_delta),
            margin_sd=self.cfg.model.margin_sd,
            total_sd=self.cfg.model.total_sd,
        )
        sim = self._simulate(game, exp, mc, markov)
        shadow = self._shadow_sim(
            game, odds, ratings, home_hfa, total_blend, means.source, adj, situational
        )
        signal = (
            build_signal(self.advanced, game.home.name, game.away.name)
            if self.cfg.marking.enabled
            else MatchupSignal()
        )
        ctx = _GameCtx(game, sim, adj, signal, shadow)
        out: list[Recommendation] = []
        out.extend(self._price_ml(ctx, odds))
        out.extend(self._price_ats(ctx, odds))
        out.extend(self._price_total(ctx, odds))
        return out

    def _shadow_sim(
        self,
        game: Game,
        odds: GameOdds,
        ratings: RatingBook | None,
        home_hfa: float,
        total_blend: float | None,
        source: str,
        adj: Adjustment,
        situational: float,
    ) -> GameSimResult | None:
        """The game priced at ``shadow_blend`` without rest/bye/travel (graded only).

        Every other adjustment (neutral site, injuries, weather) is kept. A game
        without a market line has nothing to blend toward and gets no shadow.
        """
        if source not in ("ratings+market", "market"):
            return None
        w = self.cfg.shadow_blend
        means = self._means(
            game,
            odds,
            ratings,
            home_hfa,
            total_blend=None if total_blend is None else max(total_blend, w),
            blend=w,
        )
        if means is None:
            return None
        exp = ExpectedGame(
            exp_margin=means.exp_margin + adj.margin_delta - situational,
            exp_total=max(0.0, means.exp_total + adj.total_delta),
            margin_sd=self.cfg.model.margin_sd,
            total_sd=self.cfg.model.total_sd,
        )
        return self._shadow_mc.simulate(exp)

    def _simulate(
        self, game: Game, exp: ExpectedGame, mc: MonteCarlo, markov: MarkovSim | None
    ) -> GameSimResult:
        """Markov engine when selected and both teams have pace stats; else normal."""
        if markov is not None:
            home = self.advanced.get(game.home.name)
            away = self.advanced.get(game.away.name)
            if home is not None and away is not None:
                shape = DriveShape(
                    home_drives=home.drives_per_game,
                    away_drives=away.drives_per_game,
                )
                return markov.simulate(exp, shape)
        return mc.simulate(exp)

    def _means(
        self,
        game: Game,
        odds: GameOdds,
        ratings: RatingBook | None,
        home_hfa: float,
        *,
        total_blend: float | None = None,
        blend: float | None = None,
    ) -> _Means | None:
        mkt_spread = odds.consensus_home_spread()
        mkt_total = odds.consensus_total()
        market_margin = -mkt_spread if mkt_spread is not None else None
        market_total = mkt_total

        rating_margin = rating_total = None
        if ratings is not None:
            home = ratings.get(game.home.name)
            away = ratings.get(game.away.name)
            if home is not None and away is not None:
                la = ratings.league_avg or self.cfg.model.avg_team_points
                # Log5-style scoring: a team's points scale with its own offense
                # and the opponent's defense relative to the league average.
                home_pts = home.offense * away.defense / la
                away_pts = away.offense * home.defense / la
                # Mean-reversion regression: shrink the rating gap toward zero
                # (guide-style) before adding HFA, since SP+ separation overstates
                # true edge; the total is left on its own scale. Volatile rosters
                # (low VSiN stability) shrink the gap harder toward a pick'em.
                regression = self.cfg.features.regression_factor * stability_factor(
                    game.home.name, game.away.name, enabled=self.cfg.vsin_stability
                )
                raw_gap = (home_pts - away_pts) * regression
                rating_margin = raw_gap + home_hfa
                rating_total = home_pts + away_pts

        if rating_margin is not None and market_margin is not None:
            w = self.cfg.model.market_blend if blend is None else blend
            wt = w if total_blend is None else total_blend
            return _Means(
                exp_margin=(1 - w) * rating_margin + w * market_margin,
                exp_total=(1 - wt) * (rating_total or market_total or 0.0)
                + wt * (market_total or rating_total or 0.0),
                source="ratings+market",
            )
        if rating_margin is not None:
            return _Means(rating_margin, rating_total or 0.0, "ratings")
        if market_margin is not None:
            return _Means(market_margin, market_total or 0.0, "market")
        return None

    def _roster_book(self, season: int) -> RosterBook | None:
        """Production kept plus bought, built on first use.

        Two extra CFBD calls that all but the rare line-less game never need, so
        the book is only fetched when one turns up.
        """
        if season not in self._roster:
            self._roster[season] = self.cfbd.fetch_roster_book(season)
        return self._roster[season]

    def _apply_roster(self, adj: Adjustment, game: Game, season: int) -> None:
        """Charge roster continuity, but only where no market number exists.

        Against a closing spread the same term goes 51.11% ATS, so it is confined
        to the ratings-only margin, where it is worth 0.33 points of held-out RMSE
        and has no market price to be redundant with (see data/roster.py).
        """
        if self.cfg.roster_pts <= 0 or season <= 0:
            return
        book = self._roster_book(season)
        if book is None:
            return
        delta = book.margin_delta(
            game.home.name, game.away.name, self.cfg.roster_pts, self.cfg.roster_max_pts
        )
        if abs(delta) < 0.05:
            return
        adj.margin_delta += delta
        side = game.home.abbrev if delta > 0 else game.away.abbrev
        adj.reasons.append(f"{side} returns and buys more production ({delta:+.1f}, no line)")

    def _record_absences(
        self,
        adj: Adjustment,
        game: Game,
        odds: GameOdds,
        injuries: InjuryBook,
        starters: StarterBook,
    ) -> None:
        """Log every absence with the line at this moment; charge points only if asked.

        The log is the measurement: an absence is worth -2.2 points against the
        close in the *first* game (holdout 59.9% fading) and nothing once it is
        common knowledge (holdout 47.1%), so what matters is whether we hear it
        before the number moves. ``CFBE_INJURY_QB_PTS`` is 0.0 until the log says
        we do.
        """
        spread = odds.consensus_home_spread()
        for name, abbrev, sign in (
            (game.home.name, game.home.abbrev, -1.0),
            (game.away.name, game.away.abbrev, 1.0),
        ):
            rows = unavailable_for(injuries, name)
            if not rows:
                continue
            if not self._early:
                log_availability(
                    self.cfg.availability_file,
                    home=game.home.name,
                    away=game.away.name,
                    rows=rows,
                    spread=spread,
                    news=self.news,
                )
            starter = starters.get(school_key(name))
            if starter is None or not starter_absent(starter, [row.player for row in rows]):
                continue
            stale = starter.missed_last_week
            detail = f"{abbrev} without QB {starter.name} ({starter.share:.0%} of attempts)"
            if self.cfg.injury_qb_pts <= 0 or stale:
                why = "already priced in" if stale else "reported, not scored"
                adj.reasons.append(f"{detail} [{why}]")
                continue
            adj.margin_delta += sign * self.cfg.injury_qb_pts
            adj.reasons.append(f"{detail} -{self.cfg.injury_qb_pts:.1f}")

    def _apply_bowl_qb_absences(
        self,
        adj: Adjustment,
        game: Game,
        source: str,
        injuries: InjuryBook,
        winter_portal: WinterPortalBook,
        starters: StarterBook,
    ) -> None:
        """Discount an established starting QB's bowl absence on the ratings half only.

        Combines RotoWire ``UNAVAILABLE`` players with CFBD winter-portal exits so
        opt-outs/transfers are caught even when the injury feed is empty. Multiplying
        by ``(1 - bowl_market_blend)`` on blended games removes the stale-QB bias from
        season ratings without double-counting what the market line already priced.
        """
        qb_pts = self.cfg.model.bowl_qb_out_pts
        if qb_pts <= 0 or source == "market":
            return
        ratings_weight = (
            1.0 - self.cfg.model.bowl_market_blend if source == "ratings+market" else 1.0
        )
        effective = qb_pts * ratings_weight
        if effective <= 0:
            return
        for name, abbrev, sign in (
            (game.home.name, game.home.abbrev, -1.0),
            (game.away.name, game.away.abbrev, 1.0),
        ):
            starter = starters.get(school_key(name))
            if starter is None or not starter.established:
                continue
            inj_names = [row.player for row in unavailable_for(injuries, name)]
            portal_names = [row.player for row in winter_portal_for(winter_portal, name)]
            # Skip if regular-season ``injury_qb_pts`` already charged this QB.
            if self.cfg.injury_qb_pts > 0 and not starter.missed_last_week and starter_absent(
                starter, inj_names
            ):
                continue
            in_portal = starter_absent(starter, portal_names)
            in_inj = starter_absent(starter, inj_names)
            if not (in_portal or in_inj):
                continue
            via = "portal" if in_portal else "injury"
            adj.margin_delta += sign * effective
            adj.reasons.append(
                f"{abbrev} bowl QB out ({starter.name}, {via}): "
                f"-{effective:.1f} ratings-side"
            )

    # -- markets ----------------------------------------------------------
    def _home_win(self, sim: GameSimResult) -> float:
        if self.cfg.model.ml_market_sd:
            return market_win_prob(sim.exp_margin, self.cfg.model)
        return sim.home_win_prob()

    def _price_ml(self, ctx: _GameCtx, odds: GameOdds) -> list[Recommendation]:
        home_p = self._home_win(ctx.sim)
        shadow_p = None if ctx.shadow is None else self._home_win(ctx.shadow)
        out = []
        for side, ab, prob, shadow in (
            ("home", ctx.home_ab, home_p, shadow_p),
            ("away", ctx.away_ab, 1.0 - home_p, None if shadow_p is None else 1.0 - shadow_p),
        ):
            quotes = odds.ml.get(ab)
            if not quotes:
                continue
            out.append(
                self._make_rec(
                    ctx,
                    "game_ml",
                    keys.game_ml(ab),
                    prob,
                    quotes,
                    team_side=side,
                    side="win",
                    shadow_prob=shadow,
                )
            )
        return out

    def _price_ats(self, ctx: _GameCtx, odds: GameOdds) -> list[Recommendation]:
        point = odds.main_spread()
        if point is None or point not in odds.spreads:
            return []
        home_cover = ctx.sim.cover_prob(point)
        shadow_cover = None if ctx.shadow is None else ctx.shadow.cover_prob(point)
        sides = odds.spreads[point]
        out = []
        for team_side, ab, prob, pt, shadow in (
            ("home", ctx.home_ab, home_cover, point, shadow_cover),
            (
                "away",
                ctx.away_ab,
                1.0 - home_cover,
                -point,
                None if shadow_cover is None else 1.0 - shadow_cover,
            ),
        ):
            quotes = sides.get(ab)
            if not quotes:
                continue
            out.append(
                self._make_rec(
                    ctx,
                    "game_ats",
                    keys.game_ats(ab, pt),
                    prob,
                    quotes,
                    line=pt,
                    team_side=team_side,
                    side="cover",
                    shadow_prob=shadow,
                )
            )
        if len(out) == 2 and all(r.tier != Tier.PASS for r in out):
            promoted_prefix = f"promoted rule: {unitranks.RUSH_OFF_ATS_RULE}"
            for rec in out:
                if any(r.startswith(promoted_prefix) for r in rec.reasons):
                    rec.tier = Tier.PASS
                    rec.strongest = False
                    rec.reasons.append(
                        f"{promoted_prefix} skipped: opposing side is a model buy"
                    )
                    break
        return out

    def _price_total(self, ctx: _GameCtx, odds: GameOdds) -> list[Recommendation]:
        line = odds.main_total()
        if line is None or line not in odds.totals:
            return []
        over_p = ctx.sim.over_prob(line)
        shadow_over = None if ctx.shadow is None else ctx.shadow.over_prob(line)
        sides = odds.totals[line]
        out = []
        for is_over, prob, key, shadow in (
            (True, over_p, "over", shadow_over),
            (False, 1.0 - over_p, "under", None if shadow_over is None else 1.0 - shadow_over),
        ):
            quotes = sides.get(key)
            if not quotes:
                continue
            out.append(
                self._make_rec(
                    ctx,
                    "game_total",
                    keys.game_total(is_over, line),
                    prob,
                    quotes,
                    line=line,
                    side=key,
                    shadow_prob=shadow,
                )
            )
        return out

    # -- recommendation assembly -----------------------------------------
    def _make_rec(
        self,
        ctx: _GameCtx,
        market: str,
        selection: str,
        raw_prob: float,
        quotes: list[MarketQuote],
        *,
        line: float | None = None,
        team_side: str | None = None,
        side: str | None = None,
        shadow_prob: float | None = None,
    ) -> Recommendation:
        model_prob, bet_prob, result = self._screen_price(market, raw_prob, quotes)
        thr = self.cfg.ev.for_market(market)
        tier, reasons = classify(result, thr)
        # Surface the situational nudges alongside the EV reasoning.
        reasons = [*reasons, *ctx.adj.reasons]
        if (
            market == "game_ats"
            and unitranks.rush_off_ats_enabled()
            and self._matches_rush_off_ats(ctx, selection, team_side)
        ):
            if tier == Tier.PASS:
                tier = Tier.MODERATE
                reasons = [
                    *reasons,
                    f"promoted rule: {unitranks.RUSH_OFF_ATS_RULE} "
                    "(top-25 rushing offense vs non-top-25)",
                ]
            else:
                reasons = [
                    *reasons,
                    f"confirmed by {unitranks.RUSH_OFF_ATS_RULE} "
                    "(top-25 rushing offense vs non-top-25)",
                ]
        tier, mark_reasons, mark_gate = self._mark(
            ctx.signal, market, team_side, side, line, tier
        )
        reasons = [*reasons, *mark_reasons]

        opened = self._first_board.get(snapshot.key(ctx.matchup, market, selection))
        novig_q = self._novig.get(snapshot.key(ctx.matchup, market, selection))
        drift = self._drift(ctx.matchup, market, selection, side, line, result.fair_prob)
        split = lookup(self.splits, ctx.matchup, market, selection)
        pass_gate: str | None = mark_gate
        tier, reasons, gate = self._buy_gates(tier, reasons, result, market, drift, split)
        pass_gate = gate or pass_gate
        shadow_model: float | None = None
        shadow_buy = False
        if shadow_prob is not None:
            shadow_model, _, shadow_result = self._screen_price(market, shadow_prob, quotes)
            shadow_tier, _ = classify(shadow_result, thr)
            shadow_tier, _, _ = self._mark(ctx.signal, market, team_side, side, line, shadow_tier)
            shadow_tier, _, _ = self._buy_gates(shadow_tier, [], shadow_result, market, drift, split)
            shadow_buy = shadow_tier != Tier.PASS
        return Recommendation(
            game_date=ctx.game.game_date,
            game_id=ctx.game.game_id,
            matchup=ctx.matchup,
            market=market,
            selection=selection,
            model_prob=model_prob,
            raw_prob=raw_prob,
            line=line,
            book=result.best_quote.book,
            market_american=result.best_quote.american,
            opposite_american=result.best_quote.opposite_american,
            ev=result.ev,
            edge=result.edge,
            fair_prob=result.fair_prob,
            bet_prob=bet_prob,
            tier=tier,
            reasons=reasons,
            drift=drift,
            open_line=None if opened is None else opened.line,
            open_american=None if opened is None else opened.american,
            open_drift=self._drift(
                ctx.matchup, market, selection, side, line, result.fair_prob, self._opener
            ),
            pass_gate=pass_gate,
            sharp_div=None if split is None else split.divergence,
            team_side=team_side,
            side=side,
            home_abbrev=ctx.home_ab,
            away_abbrev=ctx.away_ab,
            kickoff_utc=ctx.game.commence_time_utc,
            exp_margin=ctx.sim.exp_margin,
            exp_margin_sd=ctx.sim.exp_margin_sd,
            exp_total=ctx.sim.exp_total,
            exp_total_sd=ctx.sim.exp_total_sd,
            shadow_prob=shadow_model,
            strongest=shadow_buy and tier != Tier.PASS,
            shadow_buy=shadow_buy,
            novig_line=None if novig_q is None else novig_q.line,
            novig_american=None if novig_q is None else novig_q.american,
        )

    def _buy_gates(
        self,
        tier: Tier,
        reasons: list[str],
        result: EVResult,
        market: str,
        drift: float | None,
        split: Split | None,
    ) -> tuple[Tier, list[str], str | None]:
        """The screens a classified buy must still pass: ``(tier, reasons, gate)``."""
        pass_gate: str | None = None
        if tier != Tier.PASS and not result.executable:
            reasons = [*reasons, "no DraftKings/BetMGM quote: not a bet"]
            tier, pass_gate = Tier.PASS, "no_exec_book"
        if tier != Tier.PASS:
            keep, drift_reason, gate = self.drift_gate.verdict(drift)
            if drift_reason:
                reasons = [*reasons, drift_reason]
            if not keep:
                tier, pass_gate = Tier.PASS, gate
        if tier != Tier.PASS:
            band = self.price_band.for_market(market)
            keep, band_reason, band_gate = band.verdict(result.best_quote.american)
            if band_reason:
                reasons = [*reasons, band_reason]
            if not keep:
                tier, pass_gate = Tier.PASS, band_gate
        # The moneyline is the market whose own EV signal graded inverted in the
        # sibling engine, so it is the one asked to have the money on its side.
        if tier != Tier.PASS and market == "game_ml":
            keep, sharp_reason, sharp_gate = self.sharp_gate.verdict(split)
            if sharp_reason:
                reasons = [*reasons, sharp_reason]
            if not keep:
                tier, pass_gate = Tier.PASS, sharp_gate
        if tier != Tier.PASS:
            keep, graded_reason, graded_gate = self.graded_only.verdict(market, tier.value)
            if not keep:
                reasons = [*reasons, graded_reason]
                tier, pass_gate = Tier.PASS, graded_gate
        return tier, reasons, pass_gate

    def _screen_price(
        self, market: str, raw_prob: float, quotes: list[MarketQuote]
    ) -> tuple[float, float, EVResult]:
        """``(model_prob, bet_prob, result)``: calibrate, shrink, anchor and evaluate."""
        model_prob = self.calibrator.apply(market, raw_prob)
        # The tail shrink is one-sided, so on a two-sided moneyline it takes
        # probability off the favourite and hands the dog the difference: the
        # sides summed to .90 and the dog read as value in every game.
        if self.shrink is not None and market != "game_ml":
            model_prob = self.shrink.apply(model_prob)

        result: EVResult = evaluate(model_prob, quotes)
        bet_prob = anchor_to_market(model_prob, result.fair_prob, self.cfg.market_anchor)
        if bet_prob != model_prob:
            result = evaluate(bet_prob, quotes)
        return model_prob, bet_prob, result

    # -- market movement since the first board ----------------------------
    def _baseline_board(
        self, slate_date: Date, slate: Slate, board: Board
    ) -> dict[str, snapshot.SideQuote]:
        """Load the slate's first-seen board, writing it on the first run.

        Write-once, because the point of the file is to be the *earliest* board:
        a second run must not quietly redefine its own board as the baseline and
        report every side as unmoved. Sides that only appear later are added --
        the market posts a mid-major weeknight game days after the marquee ones --
        so a late arrival gets a baseline rather than nothing. A failed write is
        logged and swallowed: a snapshot is bookkeeping, and losing it should not
        cost the slate its card.
        """
        path = self.cfg.board_file(slate_date)
        existing = snapshot.load(path)
        fresh = snapshot.board_quotes(slate, board)
        merged = snapshot.merge_first_wins(existing, fresh)
        if merged != existing:
            try:
                snapshot.save(merged, path)
            except OSError as exc:
                logger.warning("could not write first-seen board (%s)", exc)
        self._first_board = merged
        self._opener = snapshot.load(self.cfg.opener_file(slate_date))
        return merged

    def _capture_books(self, slate_date: Date, slate: Slate, board: Board) -> None:
        """Append every book's pregame total (and Kalshi's ladder) for the audit."""
        ladders = self.kalshi.totals() if self.cfg.kalshi else None
        try:
            shop.append(
                shop.capture_rows(slate, board, shop.CARD, ladders=ladders),
                self.cfg.books_file(slate_date),
            )
        except OSError as exc:
            logger.warning("could not write per-book totals (%s)", exc)

    def _capture_novig(self, slate_date: Date, slate: Slate) -> None:
        """Keep Novig's price on every side for the audit; never read by pricing."""
        if not self.cfg.novig:
            return
        try:
            _, board = self.odds.fetch_board(slate_date, bookmakers=novig.BOOK)
            fresh = novig.capture(slate, board)
            if fresh:
                path = self.cfg.novig_file(slate_date)
                snapshot.save(snapshot.merge_last_wins(snapshot.load(path), fresh), path)
            self._novig = fresh
        except Exception as exc:  # noqa: BLE001 - bookkeeping must not cost the card
            logger.warning("Novig capture skipped (%s)", exc)

    def _drift(
        self,
        matchup: str,
        market: str,
        selection: str,
        side: str | None,
        line: float | None,
        fair_prob: float,
        baseline: dict[str, snapshot.SideQuote] | None = None,
    ) -> float | None:
        """No-vig probability points the market has moved toward this side since
        ``baseline`` (default: the slate's first-seen board).

        On a spread or total most of the movement is in the number rather than
        the price, so the handicap difference is converted to probability at the
        distribution's local slope and the price difference added on top.
        """
        board = self._first_board if baseline is None else baseline
        base = board.get(snapshot.key(matchup, market, selection))
        if base is None:
            return None
        pts = drift_probability(
            market,
            side,
            from_prob=base.no_vig_prob,
            to_prob=fair_prob,
            from_line=base.line,
            to_line=line,
            margin_sd=self.cfg.model.margin_sd,
            total_sd=self.cfg.model.total_sd,
        )
        return None if pts is None else round(pts, 4)

    def _mark(
        self,
        signal: MatchupSignal,
        market: str,
        team_side: str | None,
        side: str | None,
        line: float | None,
        tier: Tier,
    ) -> tuple[Tier, list[str], str | None]:
        """Apply the metric marking layer: NPV veto first, then confidence bump.

        A veto also returns the gate it is filed under (None for vetoes without one).

        With bumps off (the default) the support score comes back with zero steps
        and is kept as a reason, so the ledger records what the layer would have
        done and a graded season can settle whether it should.
        """
        if not self.cfg.marking.enabled or not signal.has_efficiency or tier == Tier.PASS:
            return tier, [], None
        params = self.cfg.marking
        veto = market_veto(market, team_side, side, line, signal, params)
        if veto.dropped:
            return Tier.PASS, [f"veto: {veto.gate}"], veto.name
        steps, reasons = confidence_adjustment(market, team_side, side, signal, params)
        if steps == 0:
            return tier, reasons, None
        return bump_tier(tier, steps), reasons, None


class _GameCtx:
    __slots__ = ("game", "sim", "adj", "signal", "shadow", "home_ab", "away_ab", "matchup")

    def __init__(
        self,
        game: Game,
        sim: GameSimResult,
        adj: Adjustment,
        signal: MatchupSignal,
        shadow: GameSimResult | None = None,
    ) -> None:
        self.game = game
        self.sim = sim
        self.shadow = shadow
        self.adj = adj
        self.signal = signal
        self.home_ab = game.home.abbrev
        self.away_ab = game.away.abbrev
        self.matchup = game.matchup()
