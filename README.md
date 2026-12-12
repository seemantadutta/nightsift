# NightSift

Project page: https://seemantadutta.github.io/nightsift/  
Latest release: [NightSift 1.1.2](https://github.com/seemantadutta/nightsift/releases/tag/v1.1.2)

Fast culling of astrophotography subframes (FITS lights).

![NightSift main window: groups and tabs with frame counts, the frame table, the selected sub, and a weight timeline with rejects circled in red and suspects in yellow](docs/screenshot.jpg)

NightSift works in two stages:

1. **Auto-flag.** It measures every light frame in the background and flags the bad ones. Bad means low weight (clouds, haze, twilight), defocus or "donut" stars, bloated stars, or trailed stars (guiding failure, wind, cable snag).
2. **Blink review.** A fast viewer lets you confirm or overrule the flags. Then it moves the rejects out of the project so that a single-folder WBPP run only sees good frames.

NightSift **never deletes anything**. It only moves files, and every move can be undone with Restore.

Built for a mono camera (LRGB + narrowband) with NINA capture and PixInsight WBPP. It also handles OSC (colour) data.

## Install

Requires Python 3.10+.

```
pip install -e .
```

Dependencies: numpy, sep, opencv-python, PySide6.

**Upgrading from 1.1.0:** the measurements changed in 1.1.1 (the new trail check), so every frame needs measuring again, including frames already in the reject folder. When you open a project, the app asks whether to do that now or later. Your own reject and keep choices are kept. Frames you looked at but left alone are not recorded as kept, so after the rescan check the Rejected tab (sort by Trail) for any newly rejected frames you want to keep.

## Run

**Desktop app:**

```
python -m nightsift.app [project folder]
```

On Windows, use `pythonw.exe -m nightsift.app` for a shortcut without a console window.

Tick **Watch for new frames** to have NightSift check the project regularly (every 30 s by default; adjustable next to the checkbox) and measure new subs as they arrive (from NINA, or synced from a remote observatory with Syncthing or similar). The setting is remembered per project.

**Pause** holds a running scan when you need the disk or CPU for something else, and **Resume** carries on from there. **Stop** ends the scan; frames already measured are kept and the next **Scan** does the rest. When a new NightSift version measures frames differently, opening a project asks before re-measuring it: choose **Later** and the old measurements stay in use, new frames are still measured, and the status bar shows how many frames are waiting until you press **Scan**.

The status bar shows the total integration time kept (ok + suspect frames); hover over it for a per-filter table of ok / suspect / reject / kept time, or right-click it for a window with each filter's kept frames, kept time and share of the total (with a Copy button). The command line prints the same table after `scan` and after a blink session.

The frame tabs (All, Flagged, Suspect, OK, Kept, Rejected, My choices) show how many frames each holds; **OK** is the frames with no problem found, **Kept** is OK plus the suspects you did not reject. The **Severity** column puts every check on one scale (0 % = just past the suspect limit, 100 % = at the reject limit), so sorting the Suspect tab by it brings the worst suspects to the top. OK + Suspect + Rejected always adds up to All; a suspect you reject moves to Rejected.

**Cull summary…** (next to Move rejects…, also in the status bar's right-click menu) draws a diagram of where every frame ends up: from its filter, through the verdict (ok, suspect, rejected and why, or your own choice), into the project folder (ready for stacking) or the reject folder. Each destination shows how much of every filter ends up there, and hovering over a band or node shows its frames, time and share. Bands can be sized by integration time or frame count.

Right-click the picture to reject or keep the frame selected in the list (same as X), or undo your choice. The **#** column numbers the rows as they are shown (1, 2, 3… in any sort order).

The **timeline** shows one metric for every frame of the selected group (or all groups). Its x axis is the frames in capture order, evenly spaced, with all nights one after another: a vertical line and the night's date start each night, and the hour labels are local clock time from the FITS header. Gaps in time (clouds, meridian flip) are not drawn as gaps. Mouse wheel zooms around the cursor, right-drag or Shift+wheel pans (a scroll bar appears while zoomed in), double-click shows everything again. Click a dot to jump to that frame in the list; drag across the chart to select a range, which is highlighted in the list and can be rejected or kept in one go.

**Command line:**

```
nightsift scan    PROJECT   # stage 1: measure and flag (moves nothing)
nightsift blink   PROJECT   # stage 2: blink review, then move rejects after asking
nightsift         PROJECT   # scan + blink
nightsift watch   PROJECT   # keep scanning new frames during capture
nightsift restore PROJECT   # move every rejected frame back
```

Useful flags:

| Flag | Effect |
|---|---|
| `-s/--strictness 1.2` | Flag more (lower values flag less) |
| `-j 6` | Number of scan workers |
| `-r/--reject-dir DIR` | Where rejected frames go |
| `--osc` / `--no-osc` | Force colour or mono handling |
| `--rescan` | Measure every frame again |
| `-n/--dry-run` | Show what would be moved, touch nothing |
| `--flagged` / `--suspect` | Blink only those frames |

## How frames are judged

Frames are compared only with frames of the **same night + filter + exposure**. A frame is flagged if **any** of these checks fails:

| Check | Reject | Suspect | Catches |
|---|---|---|---|
| Weight = (SNR / group median)² | < 10 % | < 40 % | Clouds, haze, bright sky, blur |
| FWHM / group median | > 2.0× | > 1.5× | Defocus, donut stars |
| HFR / group median | > 1.8× | > 1.3× | Bloated halos, soft seeing |
| Eccentricity (must also exceed the group's typical value by 0.15 / 0.08) | > 0.70 | > 0.55 | Elongated stars (wind, slight trailing) |
| Trail: light of the typical star outside its round shape (frame alone, not vs the group) | > 2.0 % | > 0.5 % | Guiding / tracking failures: hooks, zigzags, streaks |

The trail check stacks the brightest stars of a frame into one composite star: every star of a trailed frame carries the same smear, so it shows up clearly even when each star's own measurement misses it. It is absolute rather than relative to the night, because a night can be mostly trailed.

The strictness slider scales these limits. The defaults were tuned so that every frame rejected by hand in two real datasets is flagged at strictness 1.0.

### Your own rules

**Expressions…** (Ctrl+E) flags frames with rules you write yourself, in the style of PixInsight's SubframeSelector:

```
Reject if:    FWHM > 5.5 || Trail > 2
Suspect if:   EccentricitySigma > 3 && Filter == "H"
              Altitude < 25
```

- One condition per line; any line that is true flags the frame. Use `&&`, `||`, `!`, brackets, `+ - * / ^`, `abs`, `min`, `max`, `sqrt`, and `#` for a comment.
- Variables: `FWHM` (arcsec), `FWHMPx`, `HFR`, `Eccentricity`, `Trail` (%), `Stars`, `SNR`, `Weight` (%), `Median` (sky, ADU), `Altitude`, `Exposure`, `Filter`, `Night`. The window lists them with the values in your project and shows how many frames each line matches as you type.
- Add `Sigma`, `Median`, `Min` or `Max` to a number to compare with the same night + filter + exposure. `FWHMSigma > 3` means more than 3 sigmas above the group median. The sigma is robust (from the median absolute deviation), so a few bad frames do not widen it.
- The rules add to the checks above and can only flag more frames. Untick **Also use NightSift's own checks** to let only your rules decide; frames without stars are always rejected.
- Frames you rejected or kept by hand stay that way. A frame with no value for a variable (for example `Altitude` when the header has none) is not flagged by it.
- A PixInsight *approval* expression says which frames are good, so put it in `!( … )`. NightSift measures stars its own way, so limits may need adjusting.

The rules are saved with the project and also used by the command line. Presets let you reuse them in other projects.

## Files it creates

Each project gets a `.nightsift/` cache folder with these contents:

- metrics
- your decisions
- move history
- previews
- `rejects.csv`
- `moves.log`

Rejected frames go outside the project, to `<project>_rejected/<night folder>/`, so that WBPP does not pick them up. You can change the location in the app or with `-r`.

## If the app crashes

The desktop app keeps a log of errors and crashes in `%LOCALAPPDATA%\NightSift\nightsift.log` (**Help → Show log folder**). It stays on your PC. Attach it when you report a problem, but look through it first: it can contain folder and file names.

## Desktop app shortcuts

| Key | Action |
|---|---|
| ← / → | Previous / next frame |
| Space | Play / pause |
| X / Delete | Reject or keep |
| U | Undo my choice |
| R | Compare to the best frame of the group, aligned across meridian flips |
| A | Autostretch |
| F / 1 | Fit / 1:1 zoom |
| + / − | Zoom |
| Ctrl+O | Open project |
| F5 / Ctrl+F5 | Scan / Rescan all |
| Ctrl+M | Move rejects |
| Ctrl+E | Expressions (your own rules) |
| F1 | List of shortcuts |
| Ctrl+Q | Exit |

The **File** menu has the common project actions: open (and recent projects), show the project or reject folder in Explorer, change the reject folder, scan, move and restore, Expressions, the Cull summary and the per-filter integration time. **Help** has the shortcut list, a link to this page, the log folder and About.

## License

GNU General Public License v2.0. See [LICENSE](LICENSE).
