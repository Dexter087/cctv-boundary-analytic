"""Package an unfinished review for the next reviewer.

Run with the review page CLOSED (an open tab autosaves and would undo the stamping):
    python review_tool/make_handoff_zip.py
1. Stamps the current reviewer name on decided rows that have no per-row name yet,
   so a second reviewer typing their own name does not relabel them.
2. Zips the tool, the review inputs and the progress so far into
   review_work/handoff/, with a HANDOFF_STATUS.txt saying what is left.
The zip holds human review records: share it with the team only, never commit it.
"""
import collections, json, os, shutil, sys, time, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "review_work", "review_tool")
STATE = os.path.join(WORK, "review_state.json")
INCLUDE = ["review_tool", "review_packet", "review_work/review_tool",
           "review_work/Crossing_Event_Review.xlsx", "data/processed/sequences.json",
           "data/processed/ignored_regions.json", "data/processed/audit_queue.csv"]
STORED = (".mp4", ".png", ".jpg", ".jpeg", ".xlsx")


def files():
    for item in INCLUDE:
        p = os.path.join(ROOT, item)
        if os.path.isfile(p):
            yield p
        elif not os.path.isdir(p):
            sys.exit(f"Missing: {item}")
        for d, dirs, names in os.walk(p):
            dirs[:] = [x for x in dirs if x not in ("__pycache__", "backups")]
            yield from (os.path.join(d, n) for n in names if not n.endswith((".tmp", ".bak")))


def main():
    with open(STATE, encoding="utf-8") as f:
        st = json.load(f)
    name = st.get("reviewer") or ""
    if not name:
        sys.exit("Reviewer name is empty in the tool - set it first.")
    todo = list(files())  # fails on missing inputs before anything is changed
    shutil.copy2(STATE, STATE + f".{time.strftime('%Y%m%d-%H%M%S')}.bak")
    n = 0
    for x in [*st["events"].values(), *st["windows"].values(), *st["scans"].values(), *st["missed"]]:
        if (x.get("decision") or x.get("complete") or x.get("id")) and not x.get("by"):
            x["by"] = name
            n += 1
    with open(STATE + ".tmp", "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    os.replace(STATE + ".tmp", STATE)

    dec = collections.Counter(v["decision"] for v in st["events"].values() if v.get("decision"))
    scans = sorted(k for k, v in st["scans"].items() if v.get("complete") == "yes")
    status = (f"Zipped {time.strftime('%Y-%m-%d %H:%M')} by {name}.\n"
              f"- Events decided: {sum(dec.values())}/211 ({dict(dec)}).\n"
              f"- Windows done: {sum(1 for w in st['windows'].values() if w.get('decision'))}/10.\n"
              f"- Full scans complete: {len(scans)}/9 ({', '.join(scans) or 'none'}).\n"
              f"- Missed events logged: {len(st['missed'])}.\n"
              "Start: unzip, then run review_tool/start_review_tool.bat and type your own name in Reviewer.\n")
    os.makedirs(os.path.join(ROOT, "review_work", "handoff"), exist_ok=True)
    out = os.path.join(ROOT, "review_work", "handoff", f"review_handoff_{time.strftime('%Y%m%d-%H%M%S')}.zip")
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("HANDOFF_STATUS.txt", status)
        for p in todo:
            comp = zipfile.ZIP_STORED if p.lower().endswith(STORED) else zipfile.ZIP_DEFLATED
            z.write(p, os.path.relpath(p, ROOT), compress_type=comp)
    print(f"stamped {n} rows with '{name}'\n{status}zip: {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
