# Packages, Managed Files, and Supervised Services

Use these steps to install verified Alpine packages, write configuration files, and supervise daemons in `cgroup v2` slices.

## 1. Search and Install an Alpine Package

Tier-0 commands:

```svc0-tier0
!pkg search darkhttpd
!pkg install darkhttpd
!pkg list
```

Equivalent plain English:

```text
svc0# search Alpine packages for darkhttpd
svc0# install darkhttpd
```

## 2. Write and Read a Managed File

`!write` writes atomically under `/etc/`, `/var/www/`, or `/data/` and snapshots prior content for rollback:

```svc0-tier0
!write /var/www/index.html <h1>svc0-os ready</h1>
!cat /var/www/index.html
```

## 3. Supervise a Daemon in `cgroup v2`

Register `darkhttpd` with a TCP port health probe. If the binary crashes or fails to bind port `8080`, `PID 1` rolls back the change automatically:

```svc0-tier0
!svc add web darkhttpd --port 8080 -- /var/www --port 8080
!svc list
!logs web 20
!svc restart web
```

Equivalent plain English:

```text
svc0# install darkhttpd and serve /var/www on port 8080
svc0# show recent logs for service web
```

## 4. Run a Verified Package Binary One Time

`!run` executes verified ELF package binaries via direct `argv` without `/bin/sh`:

```svc0-tier0
!run darkhttpd --help
```

## 5. Stop a Service and Remove a Package (`Destructive`)

These commands prompt `[y/N]` unless `!auto on` is active:

```svc0-tier0
!svc stop web
!pkg remove darkhttpd
```
