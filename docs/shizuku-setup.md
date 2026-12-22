# Running Sledge through Shizuku (`rish`)

> **Status:** supported by design, not yet tested on live Shizuku hardware. The `adb shell` path is the one that has been exercised on an AYN Thor Max so far. If you try this setup, please open an issue with the output of `sledge probe`.

Android keeps most of what a profiler needs (`dumpsys`, `perfetto`, CPU and GPU clock nodes, many thermal zones) away from ordinary apps, and Termux is an ordinary app. [Shizuku](https://shizuku.rikka.app/) starts a small service as the shell user (uid 2000), the same user `adb shell` runs as, and its `rish` command lets a terminal app run commands through that service. With `rish` in place, Sledge runs inside Termux on the device and still gets `adb shell`-level access, without root and without a computer.

## What you need

- Android 11 or newer for wireless debugging (the AYN Thor and Retroid Pocket Flip 2 ship Android 13). On older versions you need a computer once per boot to start Shizuku.
- [Termux](https://termux.dev/) from F-Droid or its GitHub releases. The Play Store build is outdated.
- [Shizuku](https://shizuku.rikka.app/) from Google Play or its GitHub releases.
- Sledge installed in Termux (`bash scripts/install-termux.sh`, see the README).

## 1. Start Shizuku

1. Turn on Developer options (Settings > About > tap the build number seven times).
2. In Developer options, turn on **Wireless debugging**. You need to be on Wi-Fi for Android to allow it.
3. Open Shizuku and choose **Start via Wireless debugging**, then **Pairing**. Shizuku posts a notification with a field for the pairing code.
4. In Settings > Developer options > Wireless debugging, tap **Pair device with pairing code** and type the six-digit code into Shizuku's notification.
5. Back in Shizuku, tap **Start**. The status at the top should say Shizuku is running.

With a computer instead: connect over USB and run the command Shizuku shows under **Start by connecting to a computer**. On a rooted device, use **Start (for rooted devices)**.

Shizuku stops on reboot (wireless debugging starts are not persistent), so repeat step 5 after restarting the device.

## 2. Export `rish` for Termux

1. In Shizuku, open **Use Shizuku in terminal apps** and tap **Export files**. Pick a folder you can reach from Termux, for example `Download/Shizuku`. This writes two files: `rish` and `rish_shizuku.dex`.
2. In Termux, allow storage access once:

   ```sh
   termux-setup-storage
   ```

3. Install both files into Termux. The install script does this when you point it at the export folder:

   ```sh
   bash scripts/install-termux.sh --binary "$(command -v sledge)" --no-deps --rish /sdcard/Download/Shizuku
   ```

   If Sledge is not installed yet, drop `--binary ... --no-deps` and the script builds and installs it in the same run.

   The script copies `rish` and `rish_shizuku.dex` into `$PREFIX/bin`, sets `RISH_APPLICATION_ID` in `rish` to Termux's package name, and makes the `.dex` read-only. Android 14 and newer refuse to load a writable `.dex`, which is also why the files cannot run straight from shared storage.

   To do it by hand instead:

   ```sh
   cp /sdcard/Download/Shizuku/rish /sdcard/Download/Shizuku/rish_shizuku.dex "$PREFIX/bin/"
   sed -i 's/RISH_APPLICATION_ID="PKG"/RISH_APPLICATION_ID="com.termux"/' "$PREFIX/bin/rish"
   chmod 700 "$PREFIX/bin/rish"
   chmod 400 "$PREFIX/bin/rish_shizuku.dex"
   ```

## 3. Check it

```sh
rish -c id
```

The first run makes Shizuku ask whether Termux may use it; allow it. The output should start with `uid=2000(shell)`.

Then:

```sh
sledge probe
```

The **Privilege** line should show `mode rish` with commands running as the shell user (uid 2000). The default `--privilege auto` picks `rish` whenever it is on `PATH` and Sledge itself is not already running as root or shell. To force it, pass `--privilege rish` or set `"privilege": "rish"` in `~/.config/sledge/config.json`. If `rish` lives somewhere else, set `"rish_path"`.

## How Sledge uses it

Sledge first reads `/proc` and `/sys` files directly, then sends whatever Termux could not open to one batched `rish -c` call, so a telemetry sample costs at most one extra process. Commands that need the shell user (`dumpsys`, `perfetto`, `logcat` for other apps, `am`, `pm`, `cmd`) always go through `rish -c`. The agent's `shell_exec` tool runs builds with Termux's own tools by default and only uses `rish` for calls marked `privileged`. Perfetto traces are copied from `/data/misc/perfetto-traces` to `~/sledge-traces/` so Termux can open them.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `rish` reports that Shizuku is not running, or hangs | Start Shizuku again (step 1). It stops after every reboot. |
| `Permission denied` from rish | Allow Termux in Shizuku's authorized apps list. |
| `app_process cannot load writable dex` | `chmod 400 $PREFIX/bin/rish_shizuku.dex`, and keep the file in Termux's own directories, not shared storage. |
| `Cannot find .../rish_shizuku.dex` | `rish` and `rish_shizuku.dex` must sit in the same directory. |
| `sledge probe` still says `mode direct` | `rish` is not on `PATH`: check `command -v rish`, or set `rish_path` in the config. |
| Frame stats or traces fail with permission errors | Check `rish -c id`; those tools need uid 2000. |
