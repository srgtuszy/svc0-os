//! `.svc0` scripts live on writable `/data` and are re-parsed by the BLE trigger scheduler on
//! every kernel event, by `ListScripts` (LLM-callable) and by `!script check`. The parser must
//! return `Err` — never panic — on arbitrary UTF-8 in BLE trigger / predicate clauses.

use std::panic::catch_unwind;

use script_engine::parse_script;

const HOSTILE_CLAUSES: [&str; 10] = [
    "@trigger on ble-adv aaaé",
    "@trigger on ble-adv rssé",
    "@trigger on ble-adv é",
    "@trigger on ble-adv C0:FF:EE:77:88:99 aaaé",
    "@trigger on ble-adv * rssi >= é",
    "@trigger on ble-sensor * temp >= 28é",
    "@trigger on ble-sensor ééé temp >= 28C",
    "@trigger on ble-notify é",
    "@trigger on ble-write é",
    "@trigger on ble-sensor * ä",
];

const HOSTILE_PREDICATES: [&str; 4] = [
    "@when ble-present foo aaaé",
    "@when ble-present foo rssé",
    "@when ble-present é",
    "@when ble-bonded é",
];

#[test]
fn ble_trigger_and_predicate_parsing_never_panics_on_multibyte_utf8() {
    let mut panics = Vec::new();
    for clause in HOSTILE_CLAUSES {
        let src = format!("{clause}\n!ble status\n");
        if catch_unwind(|| parse_script(&src)).is_err() {
            panics.push(clause.to_string());
        }
    }
    for pred in HOSTILE_PREDICATES {
        let src = format!("{pred}\n  !ble status\n@end\n");
        if catch_unwind(|| parse_script(&src)).is_err() {
            panics.push(pred.to_string());
        }
    }
    assert!(panics.is_empty(), "script-engine parser panicked on: {panics:#?}");
}
