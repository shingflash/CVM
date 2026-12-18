# M1 v7 firmware (LED serial command + watchdog)

Built 2026-12-18 for M1a. Board source project:
`D:\RT-ThreadStudio\repo\Local\Board_Support_Packages\STMicroelectronics\STM32F407-RT-SPARK\1.2.0\projects\08_sensor_stream`

## Runtime behavior

- Startup: all 49 WS2812 pixels off; sensors I/L/T/R continue at 100/10/1 Hz.
- Shell (`finsh`) disabled so uart1 is exclusively the sensor stream + command input.
- Open uart1 via `rt_console_get_device()` with `RT_DEVICE_FLAG_INT_RX`; command reader thread.
- Commands (ASCII lines, CR/LF):
  - `PING` -> `PONG`
  - `P,<0..255>` -> set onboard 19 WS2812 to white level; external 30 stay off.
    Echo: `P,<board_ms>,<level>` after the LED update.
    If the requested level equals the currently applied level, the watchdog and
    echo are still serviced but the LED refresh is skipped. This avoids a
    camera-visible transient at high command rates when the controller is
    holding a steady level.
  - Watchdog: if no `P` command for >1 s, set LEDs to 0 and print `#WDOG,<board_ms>,0` once.
- Boot header: `#SPARK_SENSOR_STREAM v7`, I/L/T/R format headers, command/watchdog header, `#READY`.

## Build/flash

- `rtconfig.h`: removed `RT_USING_FINSH` (kept the other config; LED matrix/neopixel flags unchanged).
- Package sample shell commands commented out in
  `packages/ap3216c-v2.0.0/ap3216c.c`, `packages/icm20608-v1.0.0/icm20608.c`
  (`#include <finsh.h>` and `MSH_CMD_EXPORT`), otherwise the build needs finsh headers.
- `scons` with RT-Thread Studio's arm-none-eabi-gcc 10.3.1.
- ELF: `spark_phys/firmware/spark_m1_v7.elf`; BIN: `spark_m1_v7.bin`; source snapshot: `main_v7_ledcmd.c`.
- Flash: `STM32_Programmer_CLI -c port=SWD mode=NORMAL -d ...\spark_m1_v7.elf -v -hardRst -s`.

## Self-test (2026-12-18)

- `PING` -> `PONG`; `P,128` -> `P,<ms>,128`; `P,0` -> `P,<ms>,0`.
- 30 Hz command test: 150/150 P echoes matched in 5s, 0 watchdog during continuous commands.
  Host-send to host-echo latency median 25.3 ms, p90 36.7 ms, max 40.9 ms (includes serial + LED show + host read).
- Watchdog: after `P,255`/`P,128` and 1.8s silence, `#WDOG,<ms>,0` observed; LEDs off.
- After removing finsh, no `msh >` prompt or shell echo.
- 2026-12-18 later rebuild: added the "same level -> skip LED refresh" guard.
  A 30 Hz same-level command stream then gave stable camera ROI brightness
  (sd ~0.1 gray at a fixed level), whereas refreshing on every 30 Hz echo had
  produced large frame-to-frame brightness fluctuation. The ELF/BIN in this
  folder were refreshed from that build.

## M1a status (2026-12-18)

- PC webcam + board fixed; M1a main loop, static calibration, target-step runs,
  latency, and watchdog camera verification are complete.
- Hand/ambient disturbance is the only M1a item left (deferred per spec §3.3).
- The board is currently on v7; do not flash v6 for M1.

See `paper/M1A_LED_CLOSED_LOOP_20261218.md` for the M1a results and open issues.
