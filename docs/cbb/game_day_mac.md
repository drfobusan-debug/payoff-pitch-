# Game-day Mac: keeping CBB capture awake

The CBB card and closing lines come from 5-minute launchd ticks on the Mac. A sleeping Mac runs none
of them. On 2026-11-24 the lid closed at 11:11 on battery ("Clamshell Sleep" in `pmset -g log`); from
then on the Mac only surfaced for seconds-long maintenance wakes, so there was no card and almost no
closes that day.

## Rules

| Setup | Capture keeps running? |
|---|---|
| Plugged in, lid open | Yes (with `com.payoffpitch.cbb.awake` holding idle sleep off) |
| Plugged in, lid closed, external display + keyboard/mouse | Yes |
| Plugged in, lid closed, no display | No: clamshell sleep |
| On battery, lid closed | No: always sleeps |
| On battery, lid open | Only until the battery-idle timer or the lid closes |

- `install_schedule.command` installs `com.payoffpitch.cbb.awake`: at 09:00 it runs `caffeinate -i -s`
  until 23:59. It stops idle sleep only; it cannot stop a closed lid from sleeping the Mac.
- Each capture tick on battery writes a warning to `~/.cbb_engine/schedule_error.log`.
- `sudo pmset -b disablesleep 1` keeps a closed Mac awake even on battery (undo with
  `sudo pmset -b disablesleep 0`). Use it only at home on a hard surface: a closed MacBook running
  inside a bag heats up and drains the battery.

## Check a day after the fact

```
pmset -g log | awk '$4=="Sleep"||$4=="Wake"||$4=="DarkWake"' | grep "^2026-11-24 " | cut -c1-150
```

`Clamshell Sleep ... Using Batt` followed by `DarkWake`/`Maintenance Sleep` pairs means the Mac was
asleep. The next morning's audit flags the same day in its "Capture by tip day" table.
