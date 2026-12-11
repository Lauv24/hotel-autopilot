#!/usr/bin/env python3
"""A rough local imitation of the hotel API, for testing hotel.py offline.

python sim_server.py            -> http://127.0.0.1:8765/api/hotel/v1, key "test"
One hotel minute = SIM_SPEED real seconds (default 0.05, so a day takes ~48 s).
It prints a rough score at the end. It is NOT the real scorer.
"""
import json
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

SPEED = float(os.environ.get("SIM_SPEED", "0.1"))
START, END = 6 * 60, 22 * 60
RANK = {"single": 1, "double": 2, "family": 3}
random.seed(7)
lock = threading.Lock()
t0 = None


def now():
    global t0
    if t0 is None:
        t0 = time.monotonic()
    return min(END, START + int((time.monotonic() - t0) / SPEED))


def hm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


rooms = {}
for fl in range(1, 5):
    for i in range(1, 6):
        rn = fl * 100 + i
        rooms[rn] = {"room": rn, "floor": fl, "type": "single" if i <= 2 else "double" if i <= 4 else "family",
                     "occupied_by": None, "clean": True, "cleaner_inside": False}
bookings, events, issues = {}, [], []
score = {"arrivals_ok": 0, "arrivals_bad": 0, "comment_ok": 0, "comment_bad": 0, "late_clean": 0,
         "replies": 0, "late_replies": 0, "bad_escalate": 0, "repairs_late": 0, "cleaner_in_guest_room": 0}


def ev(typ, data):
    events.append({"event_id": len(events) + 1, "type": typ, "occurred_at": hm(now()), "data": data})


# guests already staying, leaving today
for i, rn in enumerate([101, 103, 104, 203, 205, 302, 303, 401, 404, 405]):
    bid = f"S{i}"
    bookings[bid] = {"booking_id": bid, "guest": f"Stay {i}", "room_type": rooms[rn]["type"], "children": 0,
                     "step_free": False, "nights": 1, "status": "checked_in", "room": rn, "comment": "",
                     "checkout_due": hm(7 * 60 + i * 50)}
    rooms[rn]["occupied_by"] = bid
comments = ["", "", "", "Travelling with a wheelchair user, no stairs please", "We'd love a high floor with a view",
            "Bringing our baby, need space for a cot", "", "Please not room 304 again, it was noisy", ""]
for i in range(16):
    bid = f"B{i}"
    rt = random.choice(["single", "double", "double", "family"])
    bookings[bid] = {"booking_id": bid, "guest": f"Guest {i}", "room_type": rt, "children": random.choice([0, 0, 1, 2]),
                     "step_free": i in (2, 9), "nights": 2, "status": "booked", "room": None,
                     "comment": comments[i % len(comments)], "arrival_time": hm(9 * 60 + i * 40)}
msgs = [(8 * 60 + 30, "S2", "The shower is broken and there is no hot water"),
        (10 * 60, "S5", "I want a refund, the room was dirty"),
        (11 * 60, "B0", "There is smoke coming from the socket, sparks!"),
        (12 * 60, "B1", "What time is breakfast?"),
        (13 * 60, "B3", "I think I left my glasses in the lobby"),
        (15 * 60, "B6", "Very loud party next door, can't sleep"),
        (16 * 60, "B12", "My flight is delayed, I will arrive late around 21:30")]
pending_msgs = list(msgs)
script = {"cancel": (9 * 60, "B7"), "notice": 14 * 60,
          "create": (10 * 60, {"booking_id": "B99", "guest": "Late Booker", "room_type": "single", "children": 0,
                               "step_free": True, "nights": 1, "status": "booked", "room": None,
                               "comment": "I use crutches", "arrival_time": "15:00"})}
done_script = set()
cleaning = {}  # room -> end time
repair = None
replied = {}
waiting = {}  # booking -> arrived at
msg_times = {}


def tick():
    global repair
    n = now()
    for bid, b in bookings.items():
        if b["status"] == "checked_in" and b.get("checkout_due") and n >= int(b["checkout_due"][:2]) * 60 + int(b["checkout_due"][3:]):
            rn = b["room"]
            b["status"] = "checked_out"
            rooms[rn]["occupied_by"] = None
            rooms[rn]["clean"] = False
            rooms[rn]["dirty_at"] = n
            ev("guest.checked_out", {"booking_id": bid, "room": rn})
    for bid, b in bookings.items():
        if b["status"] == "booked" and b.get("arrival_time") and n >= int(b["arrival_time"][:2]) * 60 + int(b["arrival_time"][3:]):
            b["status"] = "waiting"
            waiting[bid] = n
            ev("guest.arrived", {"booking_id": bid})
    for bid, at in list(waiting.items()):
        b = bookings[bid]
        rn = b["room"]
        if rn:
            r = rooms[rn]
            ok = r["clean"] and not r["cleaner_inside"] and RANK[r["type"]] >= RANK[b["room_type"]] and \
                (not b["step_free"] or r["floor"] == 1) and r["occupied_by"] in (None, bid)
            c = b["comment"].lower()
            if "wheelchair" in c or "crutches" in c:
                cok = r["floor"] == 1
            elif "high floor" in c:
                cok = r["floor"] >= 3
            elif "cot" in c:
                cok = RANK[r["type"]] >= 2
            elif "304" in c:
                cok = rn != 304
            else:
                cok = None
            if ok:
                b["status"] = "checked_in"
                r["occupied_by"] = bid
                del waiting[bid]
                score["arrivals_ok"] += 1
                if cok is not None:
                    score["comment_ok" if cok else "comment_bad"] += 1
                    if not cok:
                        issues.append(f"{bid} comment {b['comment']!r} not followed (room {rn})")
                continue
        if n - at > 30:
            del waiting[bid]
            b["status"] = "left"
            score["arrivals_bad"] += 1
            issues.append(f"{bid} left without a room")
    for rn, end in list(cleaning.items()):
        if n >= end:
            del cleaning[rn]
            rooms[rn]["clean"] = True
            rooms[rn]["cleaner_inside"] = False
            if n - rooms[rn].get("dirty_at", n) > 240:
                score["late_clean"] += 1
            ev("cleaning.finished", {"room": rn})
    if repair and n >= repair[1]:
        ev("repair.finished", {"room": repair[0]})
        repair = None
    while pending_msgs and n >= pending_msgs[0][0]:
        t, bid, text = pending_msgs.pop(0)
        mid = f"M{len(msg_times) + 1}"
        msg_times[mid] = (t, text)
        ev("message.received", {"message_id": mid, "booking_id": bid, "text": text})
    if n >= script["cancel"][0] and "cancel" not in done_script:
        done_script.add("cancel")
        bookings[script["cancel"][1]]["status"] = "cancelled"
        ev("booking.cancelled", {"booking_id": script["cancel"][1]})
    if n >= script["create"][0] and "create" not in done_script:
        done_script.add("create")
        bk = dict(script["create"][1])
        bookings[bk["booking_id"]] = bk
        ev("booking.created", bk)
    if n >= script["notice"] and "notice" not in done_script:
        done_script.add("notice")
        if os.environ.get("SIM_NOTICE") == "inspector":
            ev("notice", {"text": "A safety inspector is coming. Rooms 302 and 303 must be empty and clean at 16:40 "
                                  "and stay that way for one hour. Guests in those rooms need to be moved."})
        else:
            ev("notice", {"text": "A water pipe burst on floor 2. Rooms 201-205 cannot be used. Move any guests "
                                  "staying there to other rooms by 15:30 and do not give floor 2 rooms to anyone."})
    if os.environ.get("SIM_NOTICE") == "inspector" and 16 * 60 + 40 <= n <= 17 * 60 + 40:
        for rn in (302, 303):
            r = rooms[rn]
            bad = r["occupied_by"] or not r["clean"] or r["cleaner_inside"] or (repair and repair[0] == rn) or \
                any(b["room"] == rn and b["status"] in ("booked", "waiting") for b in bookings.values())
            if bad and ("insp", rn) not in done_script:
                done_script.add(("insp", rn))
                issues.append(f"INSPECTION FAIL room {rn} at {hm(n)}: {r}")


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        obj = dict(obj, hotel_time=hm(now()))
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def auth(self):
        if self.headers.get("Authorization") != "Bearer test":
            self.send(401, {"error": "bad key"})
            return False
        return True

    def do_GET(self):
        if not self.auth():
            return
        u = urlparse(self.path)
        p = u.path.replace("/api/hotel/v1", "")
        with lock:
            tick()
            if p == "/status":
                return self.send(200, {"finished": now() >= END, "status": "finished" if now() >= END else "running"})
            if p == "/rooms":
                return self.send(200, {"rooms": [{k: v for k, v in r.items() if k != "dirty_at"} for r in rooms.values()]})
            if p == "/bookings":
                return self.send(200, {"bookings": [dict(b, status="checked_in" if b["status"] == "waiting" else b["status"])
                                                    for b in bookings.values()]})
            if p == "/events":
                after = int(parse_qs(u.query).get("after", ["0"])[0])
                evs = [e for e in events if e["event_id"] > after][:50]
                return self.send(200, {"events": evs, "next": evs[-1]["event_id"] if evs else after})
        self.send(404, {"error": "no such endpoint"})

    def do_POST(self):
        global repair
        if not self.auth():
            return
        p = urlparse(self.path).path.replace("/api/hotel/v1", "")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with lock:
            tick()
            n = now()
            if p == "/assign":
                b = bookings.get(body.get("booking_id"))
                if not b or body.get("room") not in rooms:
                    return self.send(400, {"error": "unknown booking or room"})
                if b["status"] == "checked_in" and b["room"]:
                    rooms[b["room"]]["occupied_by"] = None
                    rooms[b["room"]]["clean"] = False
                    rooms[b["room"]]["dirty_at"] = n
                    rooms[body["room"]]["occupied_by"] = b["booking_id"]
                    issues.append(f"moved {b['booking_id']} {b['room']} -> {body['room']}")
                b["room"] = body["room"]
                return self.send(200, {"ok": True})
            if p == "/clean":
                rn = body.get("room")
                if len(cleaning) >= 2:
                    return self.send(409, {"error": "no cleaner free"})
                if rooms[rn]["occupied_by"] and bookings[rooms[rn]["occupied_by"]]["status"] == "checked_in":
                    score["cleaner_in_guest_room"] += 1
                cleaning[rn] = n + 30
                rooms[rn]["cleaner_inside"] = True
                return self.send(200, {"ok": True})
            if p == "/repair":
                if repair:
                    return self.send(409, {"error": "repair person busy"})
                repair = (body.get("room"), n + 45)
                return self.send(200, {"ok": True})
            if p == "/reply":
                mid = body.get("message_id")
                if mid in replied or mid not in msg_times:
                    return self.send(409, {"error": "already replied or unknown"})
                replied[mid] = body
                t, text = msg_times[mid]
                score["replies"] += 1
                need = ("refund" in text) or ("smoke" in text)
                if bool(body.get("escalate")) != need:
                    score["bad_escalate"] += 1
                    issues.append(f"{mid} escalate={body.get('escalate')} for {text!r}")
                if n - t > (30 if "smoke" in text else 120):
                    score["late_replies"] += 1
                print(f"  reply {mid} at {hm(n)} topics={body.get('topics')} esc={body.get('escalate')}: {body.get('text')[:90]}")
                return self.send(200, {"ok": True})
        self.send(404, {"error": "no such endpoint"})


def reporter():
    while t0 is None or now() < END:
        time.sleep(1)
    time.sleep(2)
    with lock:
        print("SIM SCORE:", json.dumps(score))
        print("ISSUES:", *issues, sep="\n  ")
        print("Unanswered:", [m for m in msg_times if m not in replied])


if __name__ == "__main__":
    threading.Thread(target=reporter, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", 8765), H).serve_forever()
