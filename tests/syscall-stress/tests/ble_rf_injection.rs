//! Unauthenticated RF peers fully control advertisement payloads. Anything decoded from them and
//! later printed to UART/SSH (`[reflex] ble-adv ...`, `!ble scan` tables) or fed to the LLM must
//! not carry terminal control sequences (ESC/CSI/OSC, BEL, CR/LF line forging).

use abi_contract::KernelEvent;
use syscall_tools::ble::adv_iot::decode_ble_ad;

fn has_control(s: &str) -> bool {
    s.chars().any(|c| c.is_control())
}

#[test]
fn hostile_local_name_cannot_inject_terminal_control_sequences() {
    let payloads: [&[u8]; 4] = [
        b"\x1b[2J\x1b]0;pwn\x07",
        b"ok\r\n[reflex] fake-alert",
        b"\x1b[31mRED\x1b[0m",
        b"name\x00\x08\x08\x08",
    ];
    for name in payloads {
        let mut adv = vec![0x02, 0x01, 0x06, (name.len() + 1) as u8, 0x09];
        adv.extend_from_slice(name);
        let parsed = decode_ble_ad(&adv);
        let decoded = parsed.name.clone().unwrap_or_default();
        assert!(
            !has_control(&decoded),
            "decode_ble_ad passed control chars through Complete Local Name: {decoded:?}"
        );
        let rendered = KernelEvent::BleAdvertisement {
            bdaddr: "C0:FF:EE:77:88:99".into(),
            rssi_dbm: -40,
            name: parsed.name,
            adv_hex: String::new(),
            sensor: None,
        }
        .to_string();
        assert!(
            !has_control(rendered.trim_end_matches('\n')),
            "[reflex] ble-adv line carries control chars to UART/SSH: {rendered:?}"
        );
    }
}
