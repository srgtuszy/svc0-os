#!/usr/bin/env bash
# Build or preserve a rootless writable ext4 data disk (`svc0-data`) for persistent
# OverlayFS packages, /etc configs, SSH host keys, and supervised service specs.
set -euo pipefail

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")/.." rev-parse --show-toplevel)"
OUT_IMG="${1:-$REPO_ROOT/artifacts/data.ext4}"
SIZE_MIB="${SVC0_DATA_SIZE_MIB:-1024}"

if [[ -s "$OUT_IMG" && "${SVC0_RESET_DATA_DISK:-0}" != "1" ]]; then
    echo "[data-disk] Keeping existing persistent data image: $OUT_IMG ($(du -h "$OUT_IMG" | cut -f1))"
    exit 0
fi

mkdir -p "$(dirname "$OUT_IMG")"
STAGE="$(mktemp -d "/tmp/svc0-data-seed.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p \
    "$STAGE/overlay/lower/lib" \
    "$STAGE/overlay/lower/usr/bin" \
    "$STAGE/overlay/lower/usr/sbin" \
    "$STAGE/overlay/lower/usr/lib" \
    "$STAGE/overlay/lower/bin" \
    "$STAGE/overlay/lower/sbin" \
    "$STAGE/overlay/lower/etc/apk/keys" \
    "$STAGE/overlay/lower/etc/ssh" \
    "$STAGE/overlay/lower/etc/svc0/services" \
    "$STAGE/overlay/lower/etc/svc0/scripts" \
    "$STAGE/overlay/lower/var/cache/apk" \
    "$STAGE/overlay/lower/var/lib/svc0" \
    "$STAGE/overlay/lower/var/lib/svc0/ble" \
    "$STAGE/overlay/lower/var/www" \
    "$STAGE/overlay/upper" \
    "$STAGE/overlay/work" \
    "$STAGE/apps"

if [[ -n "${SVC0_SEED_APKS:-}" ]]; then
    SEED_ARCH="${SVC0_SEED_ARCH:-aarch64}"
    echo "[data-disk] Pre-seeding RSA-verified Alpine ($SEED_ARCH) packages into overlay/upper: $SVC0_SEED_APKS"
    # shellcheck disable=SC2086
    cargo run --release -p pkg-manager --bin svc0-seed-apks -- "$STAGE/overlay/upper" "$SEED_ARCH" $SVC0_SEED_APKS
fi

cat > "$STAGE/overlay/lower/etc/apk/repositories" <<'EOF'
http://dl-cdn.alpinelinux.org/alpine/v3.21/main
http://dl-cdn.alpinelinux.org/alpine/v3.21/community
EOF

cp -f "$REPO_ROOT"/crates/pkg-manager/keys/*.rsa.pub "$STAGE/overlay/lower/etc/apk/keys/" 2>/dev/null || true

cat > "$STAGE/overlay/lower/var/www/index.html" <<'EOF'
<!doctype html>
<html><head><title>svc0-os</title></head>
<body><h1>Hello from svc0-os v0.2.0 (Pure-Rust Conversational Agent OS)</h1></body></html>
EOF

cat > "$STAGE/overlay/lower/etc/svc0/scripts/ble-thermostat-guard.svc0" <<'EOF'
# Passive BTHome/MiThermometer/RuuviTag BLE thermal guard driving RP1 GPIO relay
@param relay_pin = "17" "RP1 GPIO output pin for cooling relay"
@trigger on ble-sensor * temp >= 28C
@cooldown 30s
@on-error rollback

!gpio set ${relay_pin} high
!write /var/www/ble-last-alert.txt sensor=${ble_addr} rssi=${ble_rssi} temp_c=${ble_temp_c}
EOF

cat > "$STAGE/overlay/lower/etc/svc0/scripts/ble-health-beacon.svc0" <<'EOF'
# Periodic BTHome v2 node health advertisement broadcaster (disabled until enabled via !script enable)
@trigger every 30s
@on-error continue

@when ble-powered
  !ble adv bthome --interval-ms 1000
@end
EOF

cat > "$STAGE/overlay/lower/etc/svc0/scripts/ble-secure-gatt.svc0" <<'EOF'
# Harden BLE controller with LE Secure Connections + RPA privacy + Environmental GATT server
@param passkey = "246810" "6-digit MITM passkey for BLE Secure Connections"
@on-error rollback

!ble config --power on --connectable on --bondable on --sc only --io display --privacy on --passkey ${passkey}
!ble serve env-telemetry --sec high
EOF
printf '["ble-thermostat-guard","ble-health-beacon"]\n' > "$STAGE/overlay/lower/etc/svc0/scripts/triggers.json"

chmod 0700 "$STAGE/overlay/lower/etc/ssh"
if [[ -n "${SVC0_SSH_PUBKEY:-}" ]]; then
    if [[ ! -f "${SVC0_SSH_PUBKEY}" ]]; then
        echo "[data-disk] ERROR: SVC0_SSH_PUBKEY file not found: ${SVC0_SSH_PUBKEY}" >&2
        exit 1
    fi
    cp -f "$SVC0_SSH_PUBKEY" "$STAGE/overlay/lower/etc/ssh/authorized_keys"
    chmod 0600 "$STAGE/overlay/lower/etc/ssh/authorized_keys"
fi
if [[ -n "${SVC0_AUTHORIZED_KEYS:-}" ]]; then
    printf '%s\n' "$SVC0_AUTHORIZED_KEYS" >> "$STAGE/overlay/lower/etc/ssh/authorized_keys"
    chmod 0600 "$STAGE/overlay/lower/etc/ssh/authorized_keys"
fi

rm -f "${OUT_IMG}.part"
echo "[data-disk] Building rootless writable ext4 image ($SIZE_MIB MiB, label=svc0-data) -> $OUT_IMG"
mke2fs -q -t ext4 -L svc0-data -b 4096 -m 1 -d "$STAGE" "${OUT_IMG}.part" "${SIZE_MIB}M"
mv "${OUT_IMG}.part" "$OUT_IMG"
ls -lh "$OUT_IMG"
