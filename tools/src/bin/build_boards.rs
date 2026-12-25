//! The build finder's warbands, turn by turn: roll each core of a list forward as the finder does
//! and write the Tavern as every turn ends, before its combat.
//!
//! The finder reports a build's last board only. To ask from which turn a build beats a given
//! player's boards, one needs the boards on the way (`rl/scripts/review/prize.py`).
//!
//! Usage:
//!   build_boards CORES.json OUT.jsonl [--turns 8] [--samples 4] [--max-apm 35] [--seed 1] [--threads 0]
//!
//! CORES.json is a list of `{"name", "tribes": [five minion types], "core": [card ids],
//! "hold": card id or null, "lock_turn": turn the held minion is played on}`. OUT.jsonl gets one line
//! per core and sample: `{"core": index, "sample", "board": [card ids], "hand": [card ids],
//! "turns": [states]}`. `board` and `hand` are where the core's cards start. The first state is
//! that of the turn the player is given them on. A state is a `TavernState` as YAML text, which
//! `seaglass.TavernGame.from_state` reads.

use std::env;
use std::fs;
use std::process::ExitCode;

use seaglass::{CardId, DeityKind, Unit};
use seaglass_tools::build_finder::cycle::{is_hand_resident_card, ProbeMode};
use seaglass_tools::build_finder::pool::PoolModel;
use seaglass_tools::build_finder::rollout::{instantiate_core, simulate_growth_turns_observed};
use seaglass_tools::build_finder::{parallel_map, CardSetSpec, FinderConfig};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct Core {
    name: String,
    tribes: Vec<String>,
    core: Vec<CardId>,
    #[serde(default)]
    hold: Option<CardId>,
    #[serde(default)]
    lock_turn: u32,
}

#[derive(Serialize)]
struct Rollout {
    core: usize,
    sample: u64,
    board: Vec<CardId>,
    hand: Vec<CardId>,
    turns: Vec<String>,
}

struct Args {
    cores: String,
    out: String,
    turns: u32,
    samples: u64,
    max_apm: usize,
    seed: u64,
    threads: usize,
}

fn parse_args() -> Result<Args, String> {
    let defaults = FinderConfig::default();
    let mut args = Args {
        cores: String::new(),
        out: String::new(),
        turns: defaults.rollout_turns,
        samples: 4,
        max_apm: defaults.max_apm_actions,
        seed: 1,
        threads: 0,
    };
    let mut files = Vec::new();
    let mut it = env::args().skip(1);
    while let Some(a) = it.next() {
        if !a.starts_with("--") {
            files.push(a);
            continue;
        }
        let raw = it.next().ok_or_else(|| format!("missing value for {a}"))?;
        let n: u64 = raw
            .parse()
            .map_err(|_| format!("{a} takes a number, got '{raw}'"))?;
        match a.as_str() {
            "--turns" => args.turns = n as u32,
            "--samples" => args.samples = n,
            "--max-apm" => args.max_apm = n as usize,
            "--seed" => args.seed = n,
            "--threads" => args.threads = n as usize,
            _ => return Err(format!("unknown argument: '{a}'")),
        }
    }
    let [cores, out] = <[String; 2]>::try_from(files)
        .map_err(|_| "usage: build_boards CORES.json OUT.jsonl [options]".to_string())?;
    args.cores = cores;
    args.out = out;
    Ok(args)
}

fn roll(index: usize, core: &Core, sample: u64, args: &Args) -> Result<Rollout, String> {
    let named = |e: String| format!("{}: {e}", core.name);
    let tribes = PoolModel::parse_tribes(&core.tribes.join(",")).map_err(named)?;
    let pool = PoolModel::from_spec(&CardSetSpec::Tribes(tribes), false, false).map_err(named)?;
    let mut ids = core.core.clone();
    let held: Option<Unit> = match core.hold {
        Some(id) => {
            let at = ids
                .iter()
                .position(|&c| c == id)
                .ok_or_else(|| named(format!("the held card {id} is not in the core")))?;
            ids.remove(at);
            instantiate_core(&[(id, false)], &pool).pop()
        }
        None => None,
    };
    let spec: Vec<(CardId, bool)> = ids.iter().map(|&c| (c, false)).collect();
    let units = instantiate_core(&spec, &pool);
    if units.len() != spec.len() || held.is_some() != core.hold.is_some() {
        return Err(named("a core card is not in this lobby's pool".to_string()));
    }
    let (mut hand, board): (Vec<CardId>, Vec<CardId>) =
        ids.iter().partition(|&&id| is_hand_resident_card(id));
    hand.extend(core.hold);
    let seed = args.seed.wrapping_mul(1_000_003) + (index as u64) * 1_009 + sample;
    let mut turns: Vec<Result<String, _>> = Vec::with_capacity(args.turns as usize);
    simulate_growth_turns_observed(
        &units,
        held.as_ref().map(|u| (u, core.lock_turn)),
        &pool,
        DeityKind::None,
        args.turns,
        args.max_apm,
        ProbeMode::Full,
        1,
        seed,
        &mut |_, state| {
            // The shop is not part of a warband, and it is most of a saved Tavern.
            let mut state = state.clone();
            state.shop.clear();
            turns.push(serde_yaml::to_string(&state));
        },
    );
    let turns = turns.into_iter().collect::<Result<_, _>>();
    Ok(Rollout {
        core: index,
        sample,
        board,
        hand,
        turns: turns.map_err(|e| named(e.to_string()))?,
    })
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let text = fs::read_to_string(&args.cores).map_err(|e| format!("{}: {e}", args.cores))?;
    let cores: Vec<Core> =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", args.cores))?;
    let threads = FinderConfig {
        threads: args.threads,
        ..FinderConfig::default()
    }
    .effective_threads();
    let jobs: Vec<(usize, u64)> = (0..cores.len())
        .flat_map(|i| (0..args.samples).map(move |s| (i, s)))
        .collect();
    let mut out = String::new();
    for rollout in parallel_map(&jobs, threads, |_, &(i, s)| roll(i, &cores[i], s, &args)) {
        out.push_str(&serde_json::to_string(&rollout?).map_err(|e| e.to_string())?);
        out.push('\n');
    }
    fs::write(&args.out, out).map_err(|e| format!("{}: {e}", args.out))
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
