//! `match_replay texts`: the engine's rules text and target kinds as JSON, for front ends that
//! show cards (`rl/seaglass_rl/humanplay`).
//!
//! Only data the engine already has is written: the cards' rules text (`card_text`), what an
//! `Activate` or a Hero Power targets (`activate_target_kind`), which spells need a board target,
//! and the heroes', powers', trinkets' and Dark Gifts' names and texts.

use std::collections::BTreeMap;
use std::path::Path;
use std::process::ExitCode;

use serde::Serialize;

use seaglass::cards::{self, spells, tokens};
use seaglass::scenario::card_index;
use seaglass::{dark_gifts, heroes, replay, timewarp, trinkets, CardId};
use seaglass_tools::render::text::{card_text, golden_text, stat_buffs};

#[derive(Serialize)]
struct Texts {
    engine: &'static str,
    cards: BTreeMap<CardId, CardInfo>,
    heroes: BTreeMap<u32, HeroInfo>,
    powers: BTreeMap<CardId, PowerInfo>,
    trinkets: BTreeMap<CardId, TrinketInfo>,
    gifts: BTreeMap<CardId, GiftInfo>,
    /// The Dark Discovery button's rules.
    dark_discovery: DarkDiscovery,
}

#[derive(Serialize)]
struct DarkDiscovery {
    price: u32,
    uses: u32,
    unlock_turn: u32,
}

#[derive(Serialize)]
struct CardInfo {
    text: Option<&'static str>,
    /// A Golden card's own text, where the game words it separately (`render::text::golden_text`).
    #[serde(skip_serializing_if = "Option::is_none")]
    golden_text: Option<&'static str>,
    /// `ActivateTargetKind` as its variant name.
    activate: String,
    /// A spell that needs a minion of the board as its target.
    board_target: bool,
    /// The printed `(atk, hp)` of its Tavern spell stat buffs, which the player's Tavern spell
    /// bonus adds to (`render::text::stat_buffs`).
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    stat_buffs: &'static [(i32, i32)],
}

#[derive(Serialize)]
struct HeroInfo {
    name: &'static str,
    health: i32,
    armor: i32,
    power: CardId,
}

#[derive(Serialize)]
struct PowerInfo {
    name: &'static str,
    cost: u32,
    text: &'static str,
    target: String,
}

#[derive(Serialize)]
struct TrinketInfo {
    name: &'static str,
    text: &'static str,
    cost: u32,
    greater: bool,
}

#[derive(Serialize)]
struct GiftInfo {
    name: String,
    text: &'static str,
}

fn texts() -> Texts {
    let mut cards_out = BTreeMap::new();
    for card in card_index().cards() {
        cards_out.entry(card.card_id).or_insert_with(|| CardInfo {
            text: card_text(card.card_id),
            golden_text: golden_text(card.card_id),
            activate: format!("{:?}", cards::activate_target_kind(card.card_id)),
            board_target: spells::spell_requires_board_target(card.card_id),
            stat_buffs: stat_buffs(card.card_id),
        });
    }
    // The Timewarped cards are outside the card index too.
    for card in timewarp::TIMEWARP_CARDS {
        cards_out.entry(card.id).or_insert_with(|| CardInfo {
            text: card_text(card.id),
            golden_text: golden_text(card.id),
            activate: format!("{:?}", cards::activate_target_kind(card.id)),
            board_target: card.is_spell && spells::spell_requires_board_target(card.id),
            stat_buffs: stat_buffs(card.id),
        });
    }
    // The Choose One options are not cards of the index; a Discover shows them.
    for id in (0..4096).filter(|&id| tokens::is_choice_option(id)) {
        cards_out.entry(id).or_insert_with(|| CardInfo {
            text: card_text(id),
            golden_text: None,
            activate: format!("{:?}", cards::activate_target_kind(id)),
            board_target: false,
            stat_buffs: stat_buffs(id),
        });
    }
    let mut heroes_out = BTreeMap::new();
    let mut powers = BTreeMap::new();
    for hero in heroes::table() {
        heroes_out.insert(
            hero.id,
            HeroInfo {
                name: hero.name,
                health: hero.health,
                armor: hero.armor,
                power: hero.power.id,
            },
        );
        // A power's other forms read like the first one.
        let forms = std::iter::once(hero.power.id).chain(hero.power_variants.iter().map(|v| v.1));
        for id in forms {
            powers.entry(id).or_insert_with(|| PowerInfo {
                name: hero.power.name,
                cost: hero.power.cost,
                text: hero.power.text,
                target: format!("{:?}", cards::activate_target_kind(id)),
            });
        }
    }
    let trinkets = trinkets::table()
        .iter()
        .map(|t| {
            let info = TrinketInfo {
                name: t.name,
                text: t.text,
                cost: t.cost,
                greater: t.greater,
            };
            (t.id, info)
        })
        .collect();
    let gifts = dark_gifts::table()
        .iter()
        .map(|g| {
            let info = GiftInfo {
                name: dark_gifts::display_name(g),
                text: g.text,
            };
            (g.id, info)
        })
        .collect();
    Texts {
        engine: replay::engine_version(),
        cards: cards_out,
        heroes: heroes_out,
        powers,
        trinkets,
        gifts,
        dark_discovery: DarkDiscovery {
            price: dark_gifts::PRICE,
            uses: dark_gifts::USES_PER_GAME,
            unlock_turn: dark_gifts::UNLOCK_TURN,
        },
    }
}

/// `match_replay texts [-o FILE]`.
pub fn run(args: &[String]) -> Result<ExitCode, String> {
    let json = serde_json::to_string(&texts()).map_err(|e| e.to_string())?;
    match crate::option(args, &["-o", "--output"]) {
        Some(path) => std::fs::write(Path::new(path), json).map_err(|e| format!("{path}: {e}"))?,
        None if args.iter().any(|a| a == "-o" || a == "--output") => {
            return Err("-o needs an output file".to_string());
        }
        None => println!("{json}"),
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn data() -> Value {
        serde_json::from_str(&serde_json::to_string(&texts()).unwrap()).unwrap()
    }

    #[test]
    fn a_known_minion_has_its_text() {
        let data = data();
        let id = seaglass::cards::minions::persistent_poet::ID;
        let card = &data["cards"][id.to_string()];
        assert!(card["text"].as_str().unwrap().starts_with("Divine Shield."));
        assert_eq!(card["activate"], "None");
        assert!(!data["engine"].as_str().unwrap().is_empty());
    }

    #[test]
    fn timewarped_cards_are_in_the_table() {
        let data = data();
        for card in timewarp::TIMEWARP_CARDS {
            assert!(data["cards"][card.id.to_string()]["text"].is_string(), "{}", card.name);
        }
    }

    #[test]
    fn targeted_powers_name_their_target() {
        let data = data();
        let powers = data["powers"].as_object().unwrap();
        assert!(!data["heroes"].as_object().unwrap().is_empty());
        assert!(!data["trinkets"].as_object().unwrap().is_empty());
        assert!(!data["gifts"].as_object().unwrap().is_empty());
        assert_eq!(data["dark_discovery"]["price"], 3);
        let targeted = powers.values().filter(|p| p["target"] != "None").count();
        assert!(targeted > 0, "no Hero Power has a target");
        // Every hero's power is in the table.
        for hero in data["heroes"].as_object().unwrap().values() {
            assert!(powers.contains_key(&hero["power"].to_string()));
        }
        // A spell that needs a board target is marked.
        assert!(data["cards"]
            .as_object()
            .unwrap()
            .values()
            .any(|c| c["board_target"] == true));
    }
}
