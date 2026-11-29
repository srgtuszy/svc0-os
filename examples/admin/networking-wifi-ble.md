# Networking, Kernel Tuning, Wi-Fi, and BLE 5.0

Use these workflows to configure network interfaces, `sysctl` keys, Wi-Fi, and Bluetooth Low Energy 5.0 peripherals.

## 1. Inspect and Tune Networking (`rtnetlink` and `sysctl`)

```svc0-tier0
!net
!link eth0 up 1500
!gov schedutil
!sysctl vm.swappiness=10
```

Test automatic rollback with synthetic fault injection:

```svc0-tier0
!chaos netdrop
!chaos stop
```

## 2. Manage Wi-Fi on Raspberry Pi 5

```svc0-tier0
!wifi status
!wifi scan
!wifi connect MyHomeWiFi MyPassphrase123
```

Equivalent plain English:

```text
svc0# scan for nearby wifi networks
svc0# show wifi connection status
```

## 3. Configure BLE 5.0 Adapter and Scan IoT Sensors

Configure LE Secure Connections (`--sc only`), DisplayOnly I/O capability, privacy, and a 6-digit passkey:

```svc0-tier0
!ble status
!ble config --power on --sc only --io display --privacy on --passkey 246810
!ble scan 1500 --iot
```

## 4. Advertise BTHome Telemetry or Raw AD Packets

```svc0-tier0
!ble adv bthome --interval-ms 1000
!ble adv raw 020106050973766330 --interval-ms 250 --tx-power 4
```

## 5. Pair, Inspect GATT, Read, Write, and Serve

```svc0-tier0
!ble pair AA:BB:CC:11:22:33 --sec high
!ble gatt AA:BB:CC:11:22:33 --sec high
!ble read AA:BB:CC:11:22:33 battery_level
!ble write AA:BB:CC:11:22:33 nus_rx utf8:ping
!ble serve env-telemetry --sec high
!ble unpair AA:BB:CC:11:22:33
```

Note: `!ble unpair` is `Destructive` and prompts `[y/N]` unless `!auto on` is active.
