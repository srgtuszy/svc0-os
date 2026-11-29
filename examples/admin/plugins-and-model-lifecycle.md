# Plugins and `gemma-worker` Lifecycle

Use these workflows to inspect or toggle plugins, pack an external `.plugin` package, and unload `gemma-worker` RAM on edge nodes.

## 1. Inspect, Toggle, Reload, and Call Plugins

```svc0-tier0
!plugin list
!plugin list --core
!plugin list --pkg
!plugin info write_managed_file
!plugin disable system_reboot
!plugin enable system_reboot
!plugin reload
!plugin call get_memory_stats
```

## 2. Build a Signed External Plugin `.apk` on Your Host

1. Stage your `.plugin` manifest under `pkgroot/usr/lib/svc0/plugins/` (for example `contrib/plugins/chrony_tracking.plugin`).
2. Pack and sign the Alpine repository with `svc0-apk-pack`:

```bash
mkdir -p /tmp/pkgroot/usr/lib/svc0/plugins
cp contrib/plugins/chrony_tracking.plugin /tmp/pkgroot/usr/lib/svc0/plugins/

./scripts/podman-run.sh cargo run -p pkg-manager --bin svc0-apk-pack -- \
  --staging /tmp/pkgroot \
  --out-repo /tmp/svc0-plugin-repo \
  --name svc0-plugin-chrony \
  --version 0.2.0-r0
```

3. After you install the signed package inside `svc0-os`, run `!plugin reload` and call the plugin via its `@tier0` alias (`!ntp`) or plain English.

## 3. Unload and Reload `gemma-worker`

Unload `gemma-worker` to reclaim inference memory on constrained nodes. Tier-0 `!` commands and compiled `.svc0.lock.json` triggers keep running without the worker:

```svc0-tier0
!model status
!model unload
!mem
!model load
```
