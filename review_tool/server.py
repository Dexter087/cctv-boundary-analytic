"""Local review server: serves the review page, panels and videos, keeps
review state in review_work/review_tool/review_state.json and writes it into
review_work/Crossing_Event_Review.xlsx.

Run from anywhere:  python review_tool/server.py      (then open http://127.0.0.1:8765)
Self-check:         python review_tool/server.py --selftest   (uses a temp copy of the workbook)
"""
import csv, json, os, re, shutil, sys, tempfile, time, webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import unquote, urlparse

import openpyxl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WB = os.path.join(ROOT, "review_work", "Crossing_Event_Review.xlsx")
WORK = os.path.join(ROOT, "review_work", "review_tool")  # git-ignored
STATE = os.path.join(WORK, "review_state.json")
BACKUPS = os.path.join(WORK, "backups")
PORT = 8765
# Workbook data rows: Event review 6-233, Window check 6-15, Video scan 6-14, Missed events 6-55
# shortcut: only the first 50 missed-event rows are read and written; widen 6-55 if the sheet has more


def cols(ws):
    """Header text in row 5 -> column number, so nothing depends on letters."""
    return {c.value: c.column for c in ws[5] if c.value}


def protected_ids():
    """Holdout rows pre-excluded in the source queue: never written."""
    seqs = {s["id"]: s for s in json.load(open(os.path.join(ROOT, "data/processed/sequences.json")))}
    with open(os.path.join(ROOT, "data/processed/audit_queue.csv"), newline="") as f:
        return {r["event_id"] for r in csv.DictReader(f)
                if r["audit_decision"] and seqs[r["sequence"]]["split"] == "holdout"}


def num(v):
    return None if v in (None, "") else float(v)


def read_workbook():
    wb = openpyxl.load_workbook(WB)
    prot = protected_ids()
    ws = wb["Event review"]; c = cols(ws)
    events = []
    for r in range(6, 234):
        eid = ws.cell(r, c["Event ID"]).value
        if not eid:
            continue
        g = lambda h: ws.cell(r, c[h]).value
        events.append({
            "id": eid, "team": g("Team"), "seq": g("Sequence"), "t": g("Source time (s)"),
            "coord": g("Coordinate (px)"), "cls": g("Class"), "dir": g("Direction"),
            "axis": g("Line axis"), "line": g("Line (px)"), "priority": g("Priority"),
            "flags": g("Flags") or "", "vis": g("Visibility"), "gap": g("Gap (frames)"),
            "panel": g("Panel path"), "protected": eid in prot,
            "wb": {"decision": g("Decision"), "ctime": g("Corrected time (s)"),
                   "ccoord": g("Corrected coordinate (px)"), "cdir": g("Corrected direction"),
                   "reviewer": g("Reviewer"), "notes": g("Notes")},
        })
    ws = wb["Window check"]; c = cols(ws)
    windows = [{"key": f'{ws.cell(r, c["Sequence"]).value}@{ws.cell(r, c["Start (s)"]).value}',
                "team": ws.cell(r, c["Team"]).value, "seq": ws.cell(r, c["Sequence"]).value,
                "start": ws.cell(r, c["Start (s)"]).value, "end": ws.cell(r, c["End (s)"]).value,
                "wb": {"decision": ws.cell(r, c["Decision"]).value, "notes": ws.cell(r, c["Missing event notes"]).value}}
               for r in range(6, 16) if ws.cell(r, c["Sequence"]).value]
    ws = wb["Video scan"]; c = cols(ws)
    scans = [{"seq": ws.cell(r, c["Sequence"]).value, "team": ws.cell(r, c["Team"]).value,
              "axis": ws.cell(r, c["Line axis"]).value, "line": ws.cell(r, c["Line (px)"]).value,
              "deadband": ws.cell(r, c["Deadband (px)"]).value,
              "wb": {"complete": ws.cell(r, c["Scan complete"]).value, "notes": ws.cell(r, c["Scan notes"]).value}}
             for r in range(6, 15) if ws.cell(r, c["Sequence"]).value]
    ws = wb["Missed events"]; c = cols(ws)
    missed = [{"id": ws.cell(r, c["New event ID"]).value, "seq": ws.cell(r, c["Sequence"]).value,
               "t": ws.cell(r, c["Time (s)"]).value, "coord": ws.cell(r, c["Coordinate (px)"]).value,
               "cls": ws.cell(r, c["Class"]).value, "dir": ws.cell(r, c["Direction"]).value,
               "notes": ws.cell(r, c["Evidence and notes"]).value or ""}
              for r in range(6, 56) if ws.cell(r, c["New event ID"]).value]
    return {"events": events, "windows": windows, "scans": scans, "missed_wb": missed}


def seed_state(data):
    """First run: start from whatever is already typed in the workbook."""
    st = {"reviewer": "", "events": {}, "windows": {}, "scans": {}, "missed": data["missed_wb"]}
    for e in data["events"]:
        w = e["wb"]
        if not e["protected"] and w["decision"]:
            st["events"][e["id"]] = {k: w[k] for k in ("decision", "ctime", "ccoord", "cdir", "notes")}
            st["reviewer"] = st["reviewer"] or (w["reviewer"] or "")
    for w in data["windows"]:
        if w["wb"]["decision"]:
            st["windows"][w["key"]] = dict(w["wb"])
    for s in data["scans"]:
        if s["wb"]["complete"]:
            st["scans"][s["seq"]] = {"complete": s["wb"]["complete"], "notes": s["wb"]["notes"] or "", "bins": []}
    return st


def load_state(data):
    if os.path.exists(STATE):
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    return seed_state(data)


def save_state(st):
    os.makedirs(WORK, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=WORK, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=1)
    os.replace(tmp, STATE)  # atomic: a crash never leaves half a file


def write_workbook(st, path=None):
    """Write tool state into yellow cells only. Protected rows and both
    second-review columns are never touched."""
    path = path or WB  # read WB at call time: selftest swaps it for a temp copy
    os.makedirs(BACKUPS, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    shutil.copy2(path, os.path.join(BACKUPS, f"Crossing_Event_Review.{stamp}.xlsx"))
    for old in sorted(os.listdir(BACKUPS))[:-30]:  # keep last 30 backups
        os.remove(os.path.join(BACKUPS, old))
    wb = openpyxl.load_workbook(path)
    prot = protected_ids()
    rv = st.get("reviewer") or None

    ws = wb["Event review"]; c = cols(ws)
    for r in range(6, 234):
        eid = ws.cell(r, c["Event ID"]).value
        if not eid or eid in prot:
            continue
        e = st["events"].get(eid) or {}
        d = e.get("decision") or None
        acc = d == "accept"
        vals = {"Decision": d,
                "Corrected time (s)": num(e.get("ctime")) if acc else None,
                "Corrected coordinate (px)": num(e.get("ccoord")) if acc else None,
                "Corrected direction": (e.get("cdir") or None) if acc else None,
                "Reviewer": (e.get("by") or rv) if d else None,
                "Notes": (e.get("notes") or None)}
        for h, v in vals.items():
            ws.cell(r, c[h]).value = v

    ws = wb["Window check"]; c = cols(ws)
    for r in range(6, 16):
        key = f'{ws.cell(r, c["Sequence"]).value}@{ws.cell(r, c["Start (s)"]).value}'
        w = st["windows"].get(key) or {}
        ws.cell(r, c["Decision"]).value = w.get("decision") or None
        ws.cell(r, c["Reviewer"]).value = (w.get("by") or rv) if w.get("decision") else None
        ws.cell(r, c["Missing event notes"]).value = w.get("notes") or None

    ws = wb["Video scan"]; c = cols(ws)
    for r in range(6, 15):
        s = st["scans"].get(ws.cell(r, c["Sequence"]).value) or {}
        ws.cell(r, c["Scan complete"]).value = s.get("complete") or None
        ws.cell(r, c["Reviewer"]).value = (s.get("by") or rv) if s.get("complete") else None
        ws.cell(r, c["Scan notes"]).value = s.get("notes") or None

    ws = wb["Missed events"]; c = cols(ws)
    miss = st.get("missed", [])
    if len(miss) > 50:
        raise ValueError("Workbook has room for 50 missed events only")
    for i, r in enumerate(range(6, 56)):
        m = miss[i] if i < len(miss) else {}
        for h, k in (("New event ID", "id"), ("Sequence", "seq"), ("Time (s)", "t"), ("Coordinate (px)", "coord"),
                     ("Class", "cls"), ("Direction", "dir"), ("Evidence and notes", "notes")):
            v = m.get(k)
            ws.cell(r, c[h]).value = num(v) if k in ("t", "coord") else (v or None)
        ws.cell(r, c["Reviewer"]).value = (m.get("by") or rv) if m else None
    wb.save(path)
    return stamp


def problems(data, st):
    """Same rules the import script enforces, so errors show up early."""
    out = []
    for e in data["events"]:
        if e["protected"]:
            continue
        s = st["events"].get(e["id"]) or {}
        d = s.get("decision")
        if d in ("reject", "exclude") and not (s.get("notes") or "").strip():
            out.append(f'{e["id"]}: {d} needs a note')
    for w in data["windows"]:
        s = st["windows"].get(w["key"]) or {}
        if s.get("decision") == "missing_found" and not any(
                m["seq"] == w["seq"] and w["start"] - 0.5 <= float(m["t"] or -9) <= w["end"] + 0.5 for m in st["missed"]):
            out.append(f'{w["key"]}: missing_found but no missed event inside the window')
    for m in st["missed"]:
        if not all(m.get(k) not in (None, "") for k in ("id", "seq", "t", "coord", "cls", "dir")):
            out.append(f'{m.get("id")}: missed event has empty fields')
    if not st.get("reviewer"):
        out.append("Reviewer name not set")
    return out


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=ROOT, **k)

    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/":
            self.path = "/review_tool/review.html"
        if p == "/api/data":
            data = read_workbook()
            data["sequences"] = json.load(open(os.path.join(ROOT, "data/processed/sequences.json")))
            data["ignored"] = json.load(open(os.path.join(ROOT, "data/processed/ignored_regions.json")))
            data["videos_ready"] = {s["seq"]: os.path.exists(os.path.join(WORK, "videos", f'{s["seq"]}-boundary-review.mp4'))
                                    for s in data["scans"]}
            data["state"] = load_state(data)
            return self.send_json(data)
        if p.endswith(".mp4"):
            return self.send_range(p)
        return super().do_GET()

    def send_range(self, p):
        """http.server has no Range support; browsers need it to seek video."""
        fp = os.path.realpath(os.path.join(ROOT, unquote(p).lstrip("/")))
        if not fp.startswith(ROOT + os.sep) or not os.path.isfile(fp):
            return self.send_error(404)
        size = os.path.getsize(fp)
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        start, end = 0, size - 1
        if m:
            if m.group(1):
                start = int(m.group(1)); end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = size - int(m.group(2))
            end = min(end, size - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(fp, "rb") as f:
            f.seek(start); left = end - start + 1
            try:
                while left > 0:
                    chunk = f.read(min(1 << 16, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk); left -= len(chunk)
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass  # browser cancels range requests while seeking

    def do_POST(self):
        if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            return self.send_error(403)  # another website must not overwrite the review
        p = urlparse(self.path).path
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if p == "/api/save":
            save_state(body)
            return self.send_json({"ok": True})
        if p == "/api/excel":
            save_state(body)
            data = read_workbook()
            try:
                stamp = write_workbook(body)
            except PermissionError:
                return self.send_json({"ok": False, "error": "Excel has the workbook open. Close it in Excel and press Save to Excel again."})
            except ValueError as ex:
                return self.send_json({"ok": False, "error": str(ex)})
            return self.send_json({"ok": True, "backup": stamp, "problems": problems(data, body)})
        self.send_error(404)


def selftest():
    tmp = tempfile.mkdtemp()
    global WB, BACKUPS
    WB0, B0 = WB, BACKUPS
    WB, BACKUPS = os.path.join(tmp, "wb.xlsx"), os.path.join(tmp, "b")
    try:
        shutil.copy2(WB0, WB)
        data = read_workbook()
        prot = [e for e in data["events"] if e["protected"]]
        assert len(prot) == 17 and len(data["events"]) == 228, (len(prot), len(data["events"]))
        free = [e for e in data["events"] if not e["protected"]]
        st = seed_state(data)
        st["reviewer"] = "Tester"
        st["events"][free[0]["id"]] = {"decision": "accept", "ctime": "7.5", "ccoord": "", "cdir": "", "notes": ""}
        st["events"][free[1]["id"]] = {"decision": "reject", "notes": "", "by": "Friend"}
        st["events"][prot[0]["id"]] = {"decision": "accept"}  # must be ignored
        st["missed"] = [{"id": "manual-MOT20-02-001", "seq": "MOT20-02", "t": 35.2, "coord": 400, "cls": "person", "dir": "-1 to 1", "notes": "x"}]
        st["windows"]["MOT20-02@30"] = {"decision": "missing_found", "notes": "one"}
        write_workbook(st)
        d2 = read_workbook()
        by = {e["id"]: e for e in d2["events"]}
        assert by[free[0]["id"]]["wb"]["decision"] == "accept" and by[free[0]["id"]]["wb"]["ctime"] == 7.5
        assert by[free[0]["id"]]["wb"]["reviewer"] == "Tester"
        assert by[free[1]["id"]]["wb"]["reviewer"] == "Friend"  # per-row reviewer wins
        assert by[prot[0]["id"]]["wb"]["decision"] == "exclude"
        assert d2["missed_wb"][0]["id"] == "manual-MOT20-02-001"
        ws = openpyxl.load_workbook(WB)["Event review"]
        assert ws.data_validations.dataValidation, "validations lost"
        assert all(ws.cell(r, 22).value is None and ws.cell(r, 23).value is None for r in range(6, 234))
        pr = problems(d2, st)
        assert any("reject needs a note" in x for x in pr), pr
        assert not any("MOT20-02@30" in x for x in pr), pr
        print("selftest ok")
    finally:
        WB, BACKUPS = WB0, B0
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest(); sys.exit()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"Review tool running: http://127.0.0.1:{PORT}   (close this window to stop)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    srv.serve_forever()
