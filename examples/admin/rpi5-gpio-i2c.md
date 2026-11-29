# Raspberry Pi 5 GPIO and I2C Administration

Use these commands on a Raspberry Pi 5 to drive RP1 `gpio_v2` pins and read or write DesignWare I2C sensors.

## 1. Inspect and Control RP1 GPIO Lines

`!gpio set` is `Reversible` and captures prior line state for rollback:

```svc0-tier0
!gpio info
!gpio set 17 high
!gpio read 17
!gpio set 17 low
```

Equivalent plain English:

```text
svc0# list available gpio chips and lines
svc0# set gpio pin 17 high
svc0# read gpio pin 17
```

## 2. Scan an I2C Bus and Read a BME280 Chip ID

Read register `0xD0` (1 byte) on address `0x76` over `/dev/i2c-1`:

```svc0-tier0
!i2c scan 1
!i2c read 1 0x76 0xD0 1
```

## 3. Write an I2C Control Register (`Reversible`)

Write `0x27` to register `0xF4` on address `0x76` over `/dev/i2c-1`:

```svc0-tier0
!i2c write 1 0x76 0xF4 0x27
```

Equivalent plain English:

```text
svc0# scan i2c bus 1 for connected sensors
svc0# read 1 byte from register 0xD0 of i2c device 0x76 on bus 1
```
