//! Settings of the search's newer rules, all in one place so that they can be tuned together.
//!
//! Changed with the option `Knobs` or the variable `KNOBS`: "name=value;name=value". Names left out
//! keep their value.
use std::sync::OnceLock;

macro_rules! knobs {
    ($($(#[$doc:meta])* $name:ident = $value:expr;)*) => {
        #[derive(Clone, Debug)]
        pub struct Knobs { $($(#[$doc])* pub $name: f32,)* }

        impl Knobs {
            pub const NAMES: &[&str] = &[$(stringify!($name)),*];

            fn new() -> Self {
                Knobs { $($name: $value,)* }
            }
            fn set(&mut self, name: &str, value: f32) -> bool {
                match name {
                    $(stringify!($name) => self.$name = value,)*
                    _ => return false,
                }
                true
            }
        }
    };
}

knobs! {
    /// Quiet moves are judged by the depth they would really get. 0 keeps the older rules.
    real = 1.0;
    /// Futility: this far below alpha at no depth, more for each ply, and for the network's doubt.
    fut_base = 0.0;
    fut_ply = 35.0;
    fut_doubt = 1.0;
    fut_reach = 8.0;
    /// Quiet moves with a history below this times the depth are skipped.
    hist_ply = 3500.0;
    hist_reach = 5.0;
    /// Quiet moves may lose this much times the square of their depth, captures this times theirs.
    see_quiet = 18.0;
    see_cap = 139.0;
    /// How many quiet moves are tried: the share of the older count.
    count = 0.4;
    /// Captures: below alpha at no depth, per ply, and the share of capture history.
    cap = 1.0;
    cap_base = 40.0;
    cap_ply = 60.0;
    cap_hist = 0.01;
    cap_reach = 6.0;
    /// Reductions, in plies: from the second move on, and captures too.
    early = 1.0;
    cap_red = 0.7;
    red_add = 0.0;
    red_mul = 1.15;
    red_cut = 1.0;
    red_hist = 0.0;
    red_doubt = 0.0;
    /// Less where the table holds an exact score, more where the replies keep refuting.
    red_exact = 0.0;
    red_kids = 0.0;
    /// Less where search and network have disagreed about such positions, per 100 points.
    red_wrong = 0.0;
    /// A reduced move that beats alpha by much is searched a ply deeper, barely a ply less.
    more = 40.0;
    less = 6.0;
    /// Weight of older moves (4 plies back) and of the pawn structure in the history.
    old = 0.0;
    pawns = 0.5;
    /// A reward is this much larger where the network had not seen the result coming.
    surprise = 0.3;
    /// The move before is rewarded when nothing here beats alpha.
    prior = 0.0;
    /// Far above beta: the margin's share of the older one, its share of doubt, how deep.
    far = 0.6;
    far_reach = 10.0;
    /// How much of a score above beta is kept when the position is not searched.
    keep = 1.0;
    /// Null move: more plies less, and points above beta for one more.
    null_add = 1.0;
    null_step = 120.0;
    /// Singular moves: margin and what makes two plies.
    single = 1.0;
    twice = 12.0;
    /// Late history learns this much faster.
    learn = 2.0;
    /// Corrections of the network's score: the weight of all, and of the opponent's last two moves.
    trust = 1.4;
    plan = 0.0;
    /// A stored result that ends a node rewards its move this much.
    stored = 0.0;
    /// Quiescence: stands on stored scores (1), stops at the first quiet answer to a check that
    /// holds (1), and the share of the margin for captures that win too little.
    q_stored = 1.0;
    q_evade = 0.0;
    q_delta = 1.0;
    /// Positions once on the main line are reduced this much less, and not skipped as far above beta.
    line = 1.0;
    /// Passing the turn is tried only where a cutoff is expected (1).
    null_cut = 1.0;
    /// Plies more for a side in check.
    check = 0.0;
    /// A stored result against what is expected here must be this many plies deeper.
    odd = 0.0;
    /// The first window's share of the older one.
    window = 1.0;
    /// Weight of the quiet moves' history kept for each of the first four plies.
    root = 0.0;
    /// The least depth at which a move is tested for being the only good one.
    single_from = 7.0;
    /// Rules of the main search that can be switched off (0). In order: a ply more, or less, once the
    /// scores show that the move before turned out otherwise than expected; a ply less on a flat line,
    /// where the stored search is much shallower, where passing the turn almost holds, and without a
    /// stored move; replies in the table that prove a cutoff; attacked pieces move first; a side that
    /// can repeat has a draw; skipped moves never lower the result under the evaluation; ProbCut.
    hind_up = 1.0;
    hind_down = 1.0;
    flat = 1.0;
    shallow = 1.0;
    near = 1.0;
    unknown = 1.0;
    proven = 1.0;
    flee = 1.0;
    repeat = 1.0;
    floor = 1.0;
    probcut = 1.0;
    /// At most this many of the rules that take a ply off a whole node may do so together.
    shorter = 9.0;
    /// Quiet moves tried before a capture that refutes are marked down by this share.
    blame = 0.0;
    /// Far above beta: this share of the margin goes where the opponent's last move made things worse.
    worse = 0.0;
    /// Weight of a history of quiet moves that knows whether the piece leaves, or enters, an attack.
    attack = 0.0;
    /// Quiescence: after this many captures without success only those on the same square go on (0: all).
    q_few = 0.0;
    /// Its first ply also tries quiet checks that lose nothing (1).
    q_checks = 0.0;
    /// History: points for each ply of depth on top of the reward, so that shallow cutoffs teach too.
    quick = 60.0;
    /// Passing the turn needs this share of the network's doubt above beta.
    null_doubt = 0.0;
    /// One ply more where at most this many moves are legal.
    lonely = 0.0;
    /// On the main line, taking back on the square just captured on goes one ply deeper (1).
    again = 0.0;
    /// Less reduction where the score has just moved much, per 100 points over two plies.
    swing = 0.0;
    /// Less reduction for the other good moves: where the stored search came close to alpha (1).
    close = 1.0;
    /// Weight of the score corrections in how sure the margins are: adds their size to the doubt.
    unsure = 0.0;
    /// Order: captures that only trade evenly come after the killers (1).
    even = 0.0;
    /// Order: killers are quiet moves with this much on top of their history (0: always before them).
    killer = 6000.0;
    /// A stored move that others match is searched this many plies shorter.
    other = 2.0;
    /// A late move the rules like may be searched up to this many plies deeper than the first.
    past = 0.0;
    /// A side in check takes over its score from its last turn, to tell whether things improve (1).
    inherit = 1.0;
    /// In check, only this many quiet answers are tried at up to 4 plies once one holds (0: all).
    answers = 0.0;
    /// Futility: points for each 1,000 of the move's history.
    fut_hist = 0.0;
    /// Plies less for the moves after one that raised alpha.
    rise = 0.5;
    /// Things count as improving where the score is already above beta (1).
    better = 1.0;
    /// A reduced move that holds up at full depth is rewarded this share at once.
    seen = 0.0;
    /// Far above beta: not where a quiet move is stored (1), which deserves a look.
    far_quiet = 0.0;
}

impl Knobs {
    /// The settings in use unless others are asked for, changed by the variable `KNOBS`.
    pub fn builtin() -> &'static Knobs {
        static NOW: OnceLock<Knobs> = OnceLock::new();
        NOW.get_or_init(|| {
            Knobs::new()
                .with(&std::env::var("KNOBS").unwrap_or_default())
                .expect("the variable KNOBS")
        })
    }

    /// These settings with changes: "name=value;name=value".
    pub fn with(&self, changes: &str) -> Result<Knobs, String> {
        let mut k = self.clone();
        for pair in changes.split([',', ';']).map(str::trim).filter(|p| !p.is_empty()) {
            let (name, value) = pair.split_once(['=', ':']).unwrap_or((pair, ""));
            if !value.parse().is_ok_and(|v: f32| v.is_finite() && k.set(name, v)) {
                return Err(format!("{pair}? The names are {}", Knobs::NAMES.join(" ")));
            }
        }
        Ok(k)
    }

    /// Kept for as long as the program runs: settings change seldom, and every thread reads them.
    pub fn keep(self) -> &'static Knobs {
        Box::leak(Box::new(self))
    }
}
