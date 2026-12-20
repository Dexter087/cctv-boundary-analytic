# Crossing review tool

A small local web page for the human check of candidate crossings. Reviewing
straight from the workbook meant opening an image and a separate video, finding
the right second, and typing into Excel for each candidate. The tool puts the
evidence, the decision and the workbook update in one place.

It shows evidence and records what a person decides. It never suggests or
fills in a decision.

| File | Purpose |
| --- | --- |
| `server.py` | Local server (127.0.0.1 only): serves panels and videos, saves progress, writes the workbook |
| `review.html` | The review page: Events, Windows & video scans, and Finish tabs |
| `start_review_tool.bat` | Windows launcher: prepares browser-playable videos once, then starts the server |
| `make_handoff_zip.py` | Packages a part-finished review for the next reviewer |

## What it does

- **Events:** three-frame panel next to a half-speed video loop from 2 s before to 2 s after the crossing, with a ring on the crossing point and the deadband drawn. Accept, reject or exclude with one key; time, coordinate and direction corrections are taken from the video.
- **Windows and full scans:** rings mark crossings already listed. A crossing with no ring is logged as a missed event by clicking it. A scan can be marked complete only after 98% of the video has been watched.
- **Checks:** the Finish tab lists what is left and flags problems such as a reject with no note.
- **Safe saving:** every change is autosaved. Saving to Excel first backs up the workbook, and never writes to the 17 pre-excluded rows or the second-reviewer columns.
- **More than one reviewer:** each decision keeps the name of the person who made it.

## Inputs

All paths are relative to the repository root. None of these files are in Git.

| Path | Where it comes from |
| --- | --- |
| `review_work/Crossing_Event_Review.xlsx` | Review workbook, from the team |
| `data/processed/audit_queue.csv` | `build_audit_queue.py` |
| `data/processed/ignored_regions.json`, `sequences.json` | Already in the repository |
| `review_packet/` | `render_review_packet.py` |
| `review_videos/` | `render_holdout_review_videos.py` |

Needs Python with `openpyxl` (in `requirements.txt`) and `ffmpeg` on PATH for
the one-time video conversion.

## Run

Close the workbook in Excel, then from the repository root:

```cmd
review_tool\start_review_tool.bat
```

The page opens at http://127.0.0.1:8765. Type your name in **Reviewer** first.
Progress is kept in `review_work/review_tool/`, which Git ignores.

Once you start, edit decisions in the tool, not in Excel: **Save to Excel**
overwrites the yellow cells with the tool's saved state.

When finished, press **Save to Excel** and import the workbook with
`import_review_workbook.py`, as described in the main [README](../README.md).

## Shortcuts

| Key | Action |
| --- | --- |
| A / R / X | Accept / reject / exclude |
| 1–8 | Add a quick note after reject or exclude |
| J or Enter / K | Next / previous event |
| Space, `,` `.` | Play or pause, one frame back or forward |
| S / Z / L / G | Speed, zoom, loop, jump to the crossing |
| C, then T | Correct an accepted event, take the current video time |
| H | Show the checking rules |

## Hand over to another reviewer

Close the page, then:

```cmd
python review_tool\make_handoff_zip.py
```

The zip goes to `review_work/handoff/`. It contains human review records, so
share it with the team only and do not commit it.

## Self-check and limits

```cmd
python review_tool\server.py --selftest
```

The self-check works on a temporary copy of the workbook. The row ranges match
this project's workbook: 228 holdout candidates, 10 windows, 9 scans, and the
first 50 missed-event rows. Missed events beyond row 50 are left untouched but
are not shown in the tool.
