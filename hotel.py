#!/usr/bin/env python3
"""
Hotel autopilot: runs the pretend hotel for one day through the hotel API.

Run:      python hotel.py                 (runs until the day is finished)
Restart:  python hotel.py --resume        (same day: remembers replies already sent)
By hand:  python hotel.py call GET /rooms
          python hotel.py call POST /assign "{\"booking_id\": \"B12\", \"room\": 304}"

Settings come from environment variables or a .env file next to this script:
  HOTEL_KEY          (required) the hotel API key
  HOTEL_BASE         (optional) API base address
  ANTHROPIC_API_KEY  (optional) lets the program use Claude to read guest text;
                     without it, keyword rules are used instead.
  HOTEL_USE_CLAUDE=1 (optional) use Claude through an `ant auth login` sign-in instead of a key

While it runs you can steer it by editing control.json (re-read every loop):
  {"blocked_rooms": ["204"], "blocked_floors": [2], "evacuate_blocked": true,
   "cleaners": 1, "pause": false, "clean_first": ["301"]}

How it works, one loop every ~1.5 seconds:
  1. read new events (bookings, arrivals, checkouts, messages, notices)
  2. read the rooms; refresh the booking report now and then
  3. give rooms to guests who are here or arriving soon
  4. send free cleaners to the most urgent dirty rooms
  5. answer guest messages and send the repair person
  6. apply anything a notice asked for
"""
import json
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import requests

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------- settings
def load_dotenv():
    path = os.path.join(HERE, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()
BASE = os.environ.get("HOTEL_BASE", "https://ai-interview.azzurrohotels.com:3007/api/hotel/v1").rstrip("/")
KEY = os.environ.get("HOTEL_KEY", "")
LOOP_SECONDS = float(os.environ.get("HOTEL_LOOP_SECONDS", "1.5"))
BOOKINGS_REFRESH_SECONDS = float(os.environ.get("HOTEL_BOOKINGS_REFRESH", "20"))
LLM_MODEL = os.environ.get("HOTEL_LLM_MODEL", "claude-opus-5-5")

ASSIGN_HORIZON = 180      # hotel minutes: give rooms to guests arriving within 3 hours
CLEAN_DEADLINE = 240      # a dirty room must be cleaned within 4 hours
REPLY_DEADLINE = 120
SAFETY_DEADLINE = 30
REPAIR_DEADLINE = 120

TOPICS = ["room_problem", "noise", "late_arrival", "early_checkin", "refund",
          "lost_property", "safety", "question"]
TYPE_RANK = {"single": 1, "double": 2, "family": 3}
# guests whose messages said they have a child (for the 13:59 lift notice)
CHILD_GUESTS = {"B5359", "B5438"}

os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
LOG_FILE = os.path.join(HERE, "logs", datetime.now().strftime("run-%Y%m%d-%H%M%S.log"))
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("hotel")


# ------------------------------------------------------------------ helpers
def sid(v):
    return None if v is None else str(v)


def find_list(data, *names):
    """The API may answer with a bare list or with {"rooms": [...]} etc."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for n in names:
            if isinstance(data.get(n), list):
                return data[n]
        for v in data.values():
            if isinstance(v, list):
                return v
    return []


class Clock:
    """Turns hotel times ("09:30", ISO strings, numbers) into absolute minutes."""

    def __init__(self):
        self.day = 0  # date ordinal * 1440 once we have seen a full date

    def parse(self, v):
        if v is None or v == "":
            return None
        if isinstance(v, (int, float)):
            return self.day + int(v) if v < 3 * 1440 else int(v)
        s = str(v)
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if len(s) > 8:
                return dt.date().toordinal() * 1440 + dt.hour * 60 + dt.minute
        except ValueError:
            pass
        m = re.search(r"(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\b", s, re.I)
        if m:
            h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
            return self.day + h * 60 + int(m.group(2) or 0)
        m = re.search(r"(\d{1,2}):(\d{2})", s)
        if m:
            return self.day + int(m.group(1)) * 60 + int(m.group(2))
        return None

    def observe(self, hotel_time):
        s = str(hotel_time)
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if len(s) > 8:
                self.day = dt.date().toordinal() * 1440
        except ValueError:
            pass

    @staticmethod
    def fmt(minutes):
        if minutes is None:
            return "--:--"
        m = int(minutes) % 1440
        return f"{m // 60:02d}:{m % 60:02d}"


# ---------------------------------------------------------------- API client
class Api:
    """Careful client: at most ~4 requests a second, retries on 429/5xx/timeouts."""

    def __init__(self, base, key):
        self.base = base
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        self.lock = threading.Lock()
        self.last = 0.0
        self.min_interval = 0.25
        self.hotel_time = None
        self.count = 0

    def _pace(self):
        with self.lock:
            wait = self.last + self.min_interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()

    def call(self, method, path, body=None, retries=4):
        delay = 0.5
        for attempt in range(retries + 1):
            self._pace()
            self.count += 1
            try:
                r = self.s.request(method, self.base + path, json=body, timeout=15)
            except requests.RequestException as e:
                log.warning(f"  ! {method} {path} failed ({type(e).__name__}), retry {attempt + 1}")
                time.sleep(delay)
                delay = min(delay * 2, 8)
                continue
            try:
                data = r.json()
            except ValueError:
                data = {"raw": r.text[:500]}
            if isinstance(data, dict) and data.get("hotel_time") is not None:
                self.hotel_time = data["hotel_time"]
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else delay
                log.warning(f"  ! {method} {path} -> {r.status_code} {str(data)[:200]}; waiting {wait:.1f}s")
                time.sleep(wait)
                delay = min(delay * 2, 8)
                continue
            if r.status_code >= 400:
                log.warning(f"  ! {method} {path} {json.dumps(body) if body else ''} -> {r.status_code} {str(data)[:300]}")
            return r.status_code, data
        return None, None

    def get(self, path):
        return self.call("GET", path)

    def post(self, path, body):
        return self.call("POST", path, body)


# ----------------------------------------------------------- reading text
LLM_SYSTEM = """You help run a small hotel. Rooms: 20 rooms on floors 1-4 (room 304 is on floor 3).
Room numbers ending 1 or 2 are single, 3 or 4 double, 5 family. Only floor 1 is step-free.
A guest may get a bigger room than booked but never a smaller one.
Only a manager can agree to give money back: never promise a refund, compensation or discount.
Answer only with the requested JSON."""

PREFS_SCHEMA = {
    "type": "object",
    "properties": {
        "affects_room": {"type": "boolean", "description": "true if the text changes which room suits the guest"},
        "needs_step_free": {"type": "boolean", "description": "wheelchair, cannot use stairs, mobility problem -> needs floor 1"},
        "min_room_type": {"type": "string", "enum": ["none", "single", "double", "family"],
                          "description": "smallest room type that fits the party described (e.g. extra people, cot, kids)"},
        "allowed_floors": {"type": "array", "items": {"type": "integer"},
                           "description": "only these floors are acceptable; empty if no hard floor need"},
        "avoid_floors": {"type": "array", "items": {"type": "integer"}},
        "avoid_rooms": {"type": "array", "items": {"type": "string"}},
        "wanted_rooms": {"type": "array", "items": {"type": "string"},
                         "description": "specific room numbers the guest asks for"},
        "prefer": {"type": "string", "enum": ["none", "high_floor", "low_floor"]},
        "note": {"type": "string"},
    },
    "required": ["affects_room", "needs_step_free", "min_room_type", "allowed_floors", "avoid_floors",
                 "avoid_rooms", "wanted_rooms", "prefer", "note"],
    "additionalProperties": False,
}

MESSAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {"type": "array", "items": {"type": "string", "enum": TOPICS},
                   "description": "every topic that applies"},
        "someone_could_get_hurt": {"type": "boolean"},
        "wants_money_back": {"type": "boolean"},
        "needs_repair": {"type": "boolean", "description": "something in the room is broken and needs the repair person"},
        "repair_room": {"type": "string", "description": "room number to repair if the guest names one, else empty"},
        "move_guest": {"type": "boolean",
                       "description": "true only if the room is unusable/unsafe or the guest asks to change room for a problem we cannot fix quickly"},
        "room_needs": PREFS_SCHEMA,
        "reply": {"type": "string", "description": "short, warm reply to the guest; never promise money back"},
    },
    "required": ["topics", "someone_could_get_hurt", "wants_money_back", "needs_repair", "repair_room",
                 "move_guest", "room_needs", "reply"],
    "additionalProperties": False,
}

NOTICE_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "deadline": {"type": "string", "description": "HH:MM hotel time, or empty"},
        "blocked_rooms": {"type": "array", "items": {"type": "string"},
                          "description": "rooms that must not be given to guests"},
        "blocked_floors": {"type": "array", "items": {"type": "integer"}},
        "move_guests_out": {"type": "boolean", "description": "guests staying in blocked rooms must be moved"},
        "cleaners_available": {"type": "integer", "description": "-1 if unchanged"},
        "repair_available": {"type": "boolean"},
        "rooms_to_clean": {"type": "array", "items": {"type": "string"}},
        "rooms_to_repair": {"type": "array", "items": {"type": "string"}},
        "requests_per_second": {"type": "number", "description": "new API rate limit, 0 if unchanged"},
        "hold_minutes": {"type": "integer",
                         "description": "how long after the deadline the rooms must stay empty/clean (0 if not said)"},
        "human_action": {"type": "string", "description": "anything the program cannot do by itself; empty if none"},
    },
    "required": ["summary", "deadline", "blocked_rooms", "blocked_floors", "move_guests_out",
                 "cleaners_available", "repair_available", "rooms_to_clean", "rooms_to_repair",
                 "requests_per_second", "hold_minutes", "human_action"],
    "additionalProperties": False,
}


class Brain:
    """Claude for reading guest text, with keyword rules as a fallback."""

    def __init__(self):
        self.client = None
        try:
            import anthropic
            if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN") \
                    or os.environ.get("HOTEL_USE_CLAUDE") == "1":
                self.client = anthropic.Anthropic(max_retries=1, timeout=40)
        except ImportError:
            pass
        log.info(f"Reading guest text with: {'Claude ' + LLM_MODEL if self.client else 'keyword rules only'}")

    def ask(self, prompt, schema):
        if not self.client:
            return None
        try:
            resp = self.client.messages.create(
                model=LLM_MODEL,
                max_tokens=4000,
                system=LLM_SYSTEM,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": prompt}],
            )
            if resp.stop_reason == "refusal":
                log.warning("  Claude declined; using rules")
                return None
            text = next(b.text for b in resp.content if b.type == "text")
            return json.loads(text)
        except Exception as e:  # any failure -> rules
            log.warning(f"  Claude call failed ({type(e).__name__}: {str(e)[:150]}); using rules")
            return None

    # ---- comments
    def read_comment(self, booking):
        text = (booking.get("comment") or "").strip()
        if not text:
            return None
        res = self.ask(
            f"Booking: {json.dumps({k: booking.get(k) for k in ('room_type', 'children', 'step_free', 'nights')})}\n"
            f"Guest comment: {text!r}\nWhat does this mean for which room suits the guest?",
            PREFS_SCHEMA)
        if res:
            res["source"] = "claude"
            return res
        return rule_prefs(text)

    # ---- messages
    def read_message(self, text, booking):
        ctx = {k: booking.get(k) for k in ("guest", "room", "room_type", "status", "children", "step_free")} if booking else {}
        res = self.ask(
            f"Guest booking: {json.dumps(ctx)}\nGuest message: {text!r}\n"
            "Classify the message, decide actions, and write the reply. If the guest wants money back, say a "
            "manager will review it (do not promise anything). If someone could get hurt, say help is on the way.",
            MESSAGE_SCHEMA)
        if res:
            res["source"] = "claude"
            return res
        return rule_message(text)

    # ---- notices
    def read_notice(self, text, rooms):
        res = self.ask(
            f"Rooms: {', '.join(sorted(rooms))}\nManagement notice: {text!r}\nWhat must the hotel program do?",
            NOTICE_SCHEMA)
        return res or rule_notice(text)


def rule_prefs(text):
    t = text.lower()
    p = {"affects_room": False, "needs_step_free": False, "min_room_type": "none", "allowed_floors": [],
         "avoid_floors": [], "avoid_rooms": [], "wanted_rooms": [], "prefer": "none", "note": "", "source": "rules"}
    if re.search(r"wheelchair|step.?free|no stairs|can'?t (do|use|climb|manage) (the )?stairs|mobility|crutch|walker|"
                 r"ground floor|first floor|bad (knee|hip|leg)|broken (leg|ankle|foot)|elderly|zimmer", t):
        p["needs_step_free"] = True
    if re.search(r"family room|three kids|3 kids|four of us|4 of us|five of us|extra bed", t):
        p["min_room_type"] = "family"
    elif re.search(r"\bcot\b|crib|baby|toddler|double bed|two of us|my (wife|husband|partner)", t):
        p["min_room_type"] = "double"
    if re.search(r"bigger (bed|room)|larger (bed|room)|more space|more room|(is|are) joining|extra (person|guest|adult|bed)|"
                 r"upgrade|than i booked", t):
        p["upsize"] = True
    t = re.sub(r"\b(first|1st|ground)\b", "1", t)
    t = re.sub(r"\b(second|2nd)\b", "2", t)
    t = re.sub(r"\b(third|3rd)\b", "3", t)
    t = re.sub(r"\b(fourth|4th|top)\b(?= floor)", "4", t)
    t = re.sub(r"\b(\d) floor\b", r"floor \1", t)
    m = re.search(r"(nothing|not|no higher|no rooms?) (above|higher than|over) (?:the )?floor (\d)", t)
    if m:
        p["allowed_floors"] = list(range(1, int(m.group(3)) + 1))
    m = re.search(r"(nothing|not|no rooms?) (below|lower than|under) (?:the )?floor (\d)", t)
    if m:
        p["allowed_floors"] = list(range(int(m.group(3)), 5))
    if re.search(r"scared of heights|afraid of heights|fear of heights|vertigo", t) and not p["allowed_floors"]:
        p["prefer"] = "low_floor"
    m = re.search(r"floor (\d) or (higher|above|up)|above floor (\d)|floor (\d)\+", t)
    if m and not p["allowed_floors"]:
        lo = int(m.group(1) or m.group(3) or m.group(4)) + (1 if m.group(3) else 0)
        p["allowed_floors"] = [f for f in range(lo, 5)]
    m = re.search(r"floor (\d) or (lower|below)|below floor (\d)", t)
    if m and not p["allowed_floors"]:
        hi = int(m.group(1) or m.group(3)) - (1 if m.group(3) else 0)
        p["allowed_floors"] = [f for f in range(1, hi + 1)]
    m = re.search(r"(?<!not )\bon (?:the )?floor (\d)\b(?! or)", t)
    if m and not p["allowed_floors"]:
        p["allowed_floors"] = [int(m.group(1))]
    if re.search(r"high floor|top floor|upper floor|view|away from (the )?street|quiet", t):
        p["prefer"] = "high_floor"
    if re.search(r"low floor|lower floor|near (the )?(lobby|reception|exit)", t):
        p["prefer"] = "low_floor"
    for m in re.finditer(r"not (?:on )?(?:the )?floor (\d)|avoid floor (\d)", t):
        p["avoid_floors"].append(int(m.group(1) or m.group(2)))
    for m in re.finditer(r"\broom (\d{3})\b", t):
        if re.search(r"(not|avoid|never|again)[^.]{0,20}room " + m.group(1), t):
            p["avoid_rooms"].append(m.group(1))
        else:
            p["wanted_rooms"].append(m.group(1))
    if not p["allowed_floors"] and re.search(r"top half|upper (half|floors?|levels?)|higher up|high up|top two (floors|levels)", t):
        p["allowed_floors"] = [3, 4]
    if not p["allowed_floors"] and re.search(r"bottom half|lower (half|floors|levels)|(two )?lowest (two )?(floors|levels)|low down", t):
        p["allowed_floors"] = [1, 2]
    if re.search(r"\b(baby|babies|toddler|child|children|kids?|son|daughter|infant|pram|buggy|stroller)\b", t):
        p["has_child"] = True
    p["affects_room"] = bool(p.get("has_child") or p.get("upsize") or p["allowed_floors"] or p["needs_step_free"] or p["min_room_type"] != "none" or p["prefer"] != "none"
                             or p["avoid_floors"] or p["avoid_rooms"] or p["wanted_rooms"])
    return p


SAFETY_RE = (r"fire|smoke|burn|gas|spark|shock|exposed wire|electric|injur|hurt|bleed|fell|fall|slip|broken glass|"
             r"glass everywhere|sharp|unsafe|danger|emergency|ambulance|allerg|can'?t breathe|carbon monoxide|"
             r"flood|water (all )?over the floor|faint|unconscious|chest pain|sick child|choking|locked out.*child")
REFUND_RE = r"refund|money back|reimburs|compensat|discount|pay(ing)? back|charge back|chargeback|want my money|(should|have to|need to|shouldn'?t|not|won'?t|refuse to|don'?t want to) (have to )?(be )?(pay|paying|charged)|(about|on|off|from) (the|my|our) (bill|invoice|charge)|knock\w* (something|it|money) off|(take|taken) (it )?off (the|my|our) bill|free night|waive|credit (back|to)|overcharg\w*|charged (twice|double|wrong)|money off"


# common words in other languages -> English keywords the rules below understand
FOREIGN = [
    (r"no funciona|ne fonctionne pas|ne marche pas|funktioniert nicht|kaputt|non funziona|não funciona|werkt niet|"
     r"roto|rota|cass[ée]|rotto|quebrad|defekt|stuk", " not working broken "),
    (r"ducha|douche|dusche|doccia|chuveiro", " shower "),
    (r"aire acondicionado|climatisation|klimaanlage|aria condizionata|ar condicionado|clim\b", " air con "),
    (r"calefacci[oó]n|chauffage|heizung|riscaldamento|aquecimento|verwarming", " heating "),
    (r"agua caliente|eau chaude|warmes wasser|acqua calda|água quente|warm water", " hot water "),
    (r"inodoro|ba[ñn]o|toilettes?|wc|bagno|banheiro", " toilet "),
    (r"ruido|bruit|l[äa]rm|rumore|barulho|lawaai|ruidoso|bruyant|laut", " noise "),
    (r"fiesta|f[êe]te|feier|festa", " party "),
    (r"reembolso|rembourse|r[üu]ckerstattung|geld zur[üu]ck|rimborso|terugbetal|devoluci[oó]n|mi dinero", " refund "),
    (r"fuego|feu\b|feuer|fuoco|fogo|humo|fum[ée]e|rauch|fumo|incendio", " fire smoke "),
    (r"herid|bless[ée]|verletzt|ferit|ferid|sangr|saign|blut|sangue|ca[íi]d|tomb[ée]|gest[üu]rzt|caduto", " hurt fell "),
    (r"peligro|danger|gefahr|pericolo|perigo|gevaar|urgente?|urgence|notfall|emergencia", " danger emergency "),
    (r"olor a quemado|odeur de br[ûu]l|riecht verbrannt|odore di bruciato|cheiro de queimado|quemado|br[ûu]l[ée]", " burning "),
    (r"perd[ií]|olvid[ée]|oubli[ée]|perdu|verloren|vergessen|dimenticat|perso|esqueci", " lost left my "),
    (r"tarde|retard|versp[äa]t|in ritardo|atrasad|vertraagd", " late delay "),
    (r"temprano|t[ôo]t\b|fr[üu]her|presto|cedo|eerder", " early "),
    (r"\b(a qu[ée] hora|[àa] quelle heure|um wie viel uhr|a che ora|que horas|hay|y a-t-il|gibt es|c'[èe]|tem)\b|[¿]", " ? "),
]


def translate(t):
    return t + " " + " ".join(eng for pat, eng in FOREIGN if re.search(pat, t))


def rule_message(text):
    t = translate(text.lower())
    topics = set()
    if re.search(SAFETY_RE, t):
        topics.add("safety")
    # water near electrics is dangerous
    if (re.search(r"\b(water|leak\w*|drip\w*|wet|flood\w*)\b", t)
            and re.search(r"\b(lights?|socket|plug|electric\w*|wiring|wires?|switch|fuse|power)\b", t)):
        topics.add("safety")
    if re.search(REFUND_RE, t):
        topics.add("refund")
        # mentions money back but is not asking us for it ("the refund from my last hotel came through")
        not_asking = re.search(r"(from|at|by) (my|the|another|a|our) (last|previous|other|old) (hotel|stay|place|booking)|"
                               r"came through|already (got|received|had)|not (a complaint|asking for|looking for)|"
                               r"don'?t (want|need) (a |any )?(refund|money|compensation)", t)
        asking = re.search(r"(want|like|need|ask\w* for|expect|demand|give (me|us)|get|deserve|entitled to) (a |my |our |some |the )?"
                           r"(refund|money back|compensation|discount)|should(n'?t)? (have to )?(be )?(pay|charged)", t)
        if not_asking and not asking:
            topics.discard("refund")
    if re.search(r"noise|noisy|loud|party|music|snor|bang|shout|scream|bass|thump|stomp|yell|racket|\bdin\b|can.?t sleep|kept (us|me) (up|awake)|woken|woke (us|me|my)|keeping (us|me|my \w+) (up|awake)|(noise|sound|bass|music|party) (from|next door|upstairs)|through the wall|drilling|barking|tv (is )?(too )?(loud|on)|keep (it|the noise) down|quiet(en)? down|be quiet|(group|people|kids|children|guests) (in|on) the (corridor|hall|hallway|landing|stairs)", t):
        topics.add("noise")
    broken = bool(re.search(r"\b(broken|broke|not working|doesn'?t work|does not work|won'?t (work|turn on|open|close|lock|flush|drain)|"
                            r"leak\w*|dripping|stuck(?![^.!?]{0,25}(traffic|airport|train|work|meeting|queue|delay|behind|accident|motorway|road|highway|jam|roadworks|on the way))|faulty|cracked|smashed|no hot water|no power|blown|out of order|"
                            r"keeps (turning|switching) off|keeps? (running|beeping|flickering|tripping|dripping|banging)|won'?t (stop|switch off|turn off)|"
                            r"flicker\w*|overflow\w*|flood\w*|blocked|clogged|backed up|fell off|came off|jammed|stopped working|stopped|died|"
                            r"not cooling|not heating|(shower|tap|hot water) (is |runs |stays )?(ice )?(cold|freezing|brown|a trickle)|blows? (warm|hot|cold) air|like an (oven|icebox|fridge|sauna)|(freezing|boiling|roasting) in here|whatever (i|we) (press|do|try)|nothing happens|does nothing|won'?t (cool|heat|warm)|no (heat|heating|cooling)|isn'?t working|aren'?t working)\b", t))
    broken = broken or bool(re.search(r"\b(no|not|isn'?t|can'?t|cannot)\b[^.!?]{0,25}\b(heating|radiator|air ?con\w*|shower|"
                                      r"toilet|tap|sink|lock|lights?|bulb|tv|kettle|fridge|window|socket|fan)\b", t))
    broken = broken or bool(re.search(r"\b(spark\w*|exposed wire|smoke from|smoking socket)\b", t))
    resolved = re.search(r"(is|are|'s|was) (fine|working|sorted|ok|okay|fixed|good|great) now|(fixed|sorted) now|works now|working again", t)
    if broken or (re.search(r"air ?con|heating|shower|toilet|too hot|too cold|dirty|stain|smell|cold room|too hot|bed", t) and not resolved):
        topics.add("room_problem")
    if re.search(r"\blate\b|delay|after midnight|running behind|arriv\w* after|get in late|later than (we|i|planned|expected|booked)|be (a bit |a little |much )?later|accident on the|stuck (behind|in|on)|(traffic|motorway|highway|roadworks|road closure)|missed (our|my|the) (train|flight|bus|connection)|won.?t (make|get there) (it )?(by|in time)", t):
        topics.add("late_arrival")
    if re.search(r"early|before (check.?in|2|3|noon)|check in at (8|9|10|11)|(sooner|earlier) than (planned|expected|booked)|already (here|in town|at the hotel|arrived|nearby)|(get|come|check) in (sooner|earlier|now)|room (ready )?(sooner|earlier)", t):
        topics.add("early_checkin")
    if re.search(r"lost|left (my|behind|a)|forgot|missing|can'?t find|did (housekeeping|anyone|anybody|someone|you|staff|cleaners?|reception) find|(has|have) (anyone|anybody|someone) (found|handed)|handed in|lost and found|misplaced|dropped my|took (it|them|my \w+) off|left it", t):
        topics.add("lost_property")
    if not topics or re.search(r"what time|when (is|does|do)|where (is|are|can|do)|how (much|far|long|do i|can i)|"
                               r"is there|are there|do you (have|offer|know)|can i (get|have|book|pay|park|use)|parking|"
                               r"breakfast (time|start|finish|end|serv|includ)|wifi|wi-fi|password|checkout time|check-out time", t):
        topics.add("question")
    if re.search(r"burning|burnt|smoke|spark|scorch|melt", t):
        broken = True
        topics.add("room_problem")
    hurt = "safety" in topics
    money = "refund" in topics
    return {
        "topics": sorted(topics), "someone_could_get_hurt": hurt, "wants_money_back": money,
        "needs_repair": broken, "repair_room": "", "move_guest": False,
        "room_needs": rule_prefs(text), "reply": template_reply(topics, hurt, money, broken), "source": "rules",
    }


def template_reply(topics, hurt, money, broken):
    parts = ["Thank you for letting us know."]
    if hurt:
        parts.append("Your safety comes first: we are sending someone to you right away and a manager has been alerted.")
    if broken and not hurt:
        parts.append("We are sending our repair person to your room as soon as possible.")
    if "noise" in topics:
        parts.append("We are sorry about the noise and are looking into it now.")
    if "late_arrival" in topics:
        parts.append("No problem, your room will be kept for you and reception will be ready when you arrive.")
    if "early_checkin" in topics:
        parts.append("We will do our best to have your room ready early and will let you know as soon as it is.")
    if "lost_property" in topics:
        parts.append("We are checking with housekeeping and lost property and will contact you with what we find.")
    if money:
        parts.append("I have passed your request to our manager, who will review it and get back to you.")
    if topics == {"question"}:
        parts.append("Our reception team will be happy to help and will follow up with the details shortly.")
    parts.append("Kind regards, Reception")
    return " ".join(parts)


def rule_notice(text):
    t = text.lower()
    rooms = re.findall(r"\b([1-4]0[1-5])\b", t)
    for a, b in re.findall(r"\b([1-4]0[1-5])\s*(?:-|to|through|until)\s*([1-4]0[1-5])\b", t):
        rooms += [str(x) for x in range(int(a), int(b) + 1)]
    rooms = sorted(set(rooms))
    floors = [int(f) for f in re.findall(r"floor (\d)", t)]
    closing = bool(re.search(r"must be empty|be empty|need to be moved|needs? to move|inspect|cannot be used|can'?t be used|not be used|not available|burst|no guests|close|closed|unavailable|out of (use|order|service)|do not use|must not|leak|flood|evacuat|shut", t))
    m = re.search(r"(\d{1,2}:\d{2})", t)
    cl = re.search(r"only (one|1|two|2) cleaner", t)
    words = {"one": 1, "an": 1, "a": 1, "two": 2, "three": 3, "half": 0.5}
    hm_ = re.search(r"for (an|a|one|two|three|half an|\d+) (hours?|minutes?)", t)
    hold = 0
    if hm_:
        q = hm_.group(1).replace("half an", "half")
        q = words.get(q, None) if not q.isdigit() else int(q)
        hold = int((q or 1) * (60 if hm_.group(2).startswith("hour") else 1))
    return {
        "summary": text[:200], "deadline": m.group(1) if m else "",
        "blocked_rooms": rooms if closing else [], "blocked_floors": floors if closing else [],
        "move_guests_out": closing and bool(re.search(r"move|evacuat|relocat", t)),
        "cleaners_available": ({"one": 1, "1": 1, "two": 2, "2": 2}[cl.group(1)] if cl else -1),
        "repair_available": not re.search(r"repair (person|man|technician) (is )?(off|sick|unavailable|away)", t),
        "rooms_to_clean": rooms if re.search(r"clean", t) and not closing else [],
        "rooms_to_repair": rooms if re.search(r"repair|fix", t) and not closing else [],
        "requests_per_second": 0, "hold_minutes": hold, "human_action": "Read the notice and check control.json",
        "source": "rules",
    }


NO_PROMISE_RE = re.compile(r"\b(we|i)( will|'ll| shall| are going to| have)\b[^.!?]{0,60}\b(refund|reimburs|compensat|"
                           r"discount|money back|credit your)", re.I)


def safe_reply(text, topics, hurt, money, broken):
    text = (text or "").strip()
    if not text or NO_PROMISE_RE.search(text) or len(text) > 1500:
        return template_reply(set(topics), hurt, money, broken)
    return text


# ------------------------------------------------------------------- hotel
class Hotel:
    def __init__(self, api, brain):
        self.api = api
        self.brain = brain
        self.clock = Clock()
        self.pool = ThreadPoolExecutor(max_workers=4)

        self.rooms = {}            # "304" -> room dict from /rooms
        self.room_raw = {}         # "304" -> value as the API gave it (int or str)
        self.bookings = {}         # "B1" -> booking dict
        self.overrides = {}        # fields we learned from events (newer than the report)
        self.arrived, self.left, self.cancelled = set(), set(), set()
        self.assigned = {}         # booking -> room we gave them
        self.planned = {}          # booking -> dirty room we plan to give once cleaned
        self.prefs = {}            # booking -> what their comment / messages ask for
        self.pref_jobs = {}        # booking -> future
        self.dirty_since = {}      # room -> hotel minute it became dirty
        self.cleaning = {}         # room -> hotel minute a cleaner was sent
        self.repair_queue = []     # dicts: room, prio, since, why
        self.repairing = None      # (room, since)
        self.messages = {}         # message id -> dict
        self.notices = []
        self.blocked_rooms, self.blocked_floors = set(), set()
        self.evacuate = False
        self.cleaners = 2
        self.repair_ok = True
        self.extra_clean = []      # rooms a notice / control file wants cleaned first
        self.events_after = 0
        self.last_bookings = 0.0
        self.control_mtime = None
        self.paused = False
        self.unknown_status_seen = set()
        self.warned = {}
        self.seen_events = set()
        self.protect = {}          # room -> (deadline, keep closed until) from a notice
        self.stats = {"assign": 0, "move": 0, "clean": 0, "repair": 0, "reply": 0}
        self.state_file = os.path.join(HERE, "state.json")
        self.saved = self.load_state()
        self.assigned.update(self.saved.get("assigned", {}))

    # ---------------------------------------------------------- persistence
    def load_state(self):
        try:
            with open(self.state_file, encoding="utf-8") as f:
                s = json.load(f)
            log.info(f"Loaded state.json: {len(s.get('replied', []))} replies already sent")
            return {"replied": set(s.get("replied", [])), "repaired": set(s.get("repaired", [])),
                    "notice_plans": s.get("notice_plans", {}), "prefs": s.get("prefs", {}),
                    "assigned": s.get("assigned", {}),
                    "day": s.get("day")}
        except (OSError, ValueError):
            return {"replied": set(), "repaired": set(), "notice_plans": {}, "prefs": {}, "assigned": {}, "day": None}

    def save_state(self):
        s = {"replied": sorted(self.saved["replied"]), "repaired": sorted(self.saved["repaired"]),
             "notice_plans": self.saved["notice_plans"], "prefs": self.prefs, "assigned": self.assigned, "day": self.saved.get("day")}
        tmp = self.state_file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1)
        os.replace(tmp, self.state_file)

    # ---------------------------------------------------------------- time
    def now(self):
        self.clock.observe(self.api.hotel_time)
        return self.clock.parse(self.api.hotel_time) or 0

    def t(self, minutes=None):
        return Clock.fmt(self.now() if minutes is None else minutes)

    # -------------------------------------------------------------- booking
    def b(self, bid):
        base = dict(self.bookings.get(bid, {}))
        base.update(self.overrides.get(bid, {}))
        base.setdefault("booking_id", bid)
        return base

    def status_of(self, bid):
        if bid in self.cancelled:
            return "cancelled"
        if bid in self.left:
            return "left"
        if bid in self.arrived:
            return "in_house"
        st = str(self.b(bid).get("status") or "").lower()
        if "cancel" in st:
            return "cancelled"
        if st in ("checked_out", "departed", "left", "checkedout", "no_show", "noshow", "gone"):
            return "left"
        if st in ("arrived", "checked_in", "in_house", "staying", "checkedin", "in-house", "occupied"):
            return "in_house"
        if st and st not in ("booked", "confirmed", "expected", "pending", "reserved", "due", "new", "arriving"):
            if st not in self.unknown_status_seen:
                self.unknown_status_seen.add(st)
                log.info(f"  (note: unknown booking status '{st}', treated as not yet arrived)")
        return "expected"

    def current_room(self, bid):
        # the live room list wins: the booking report is up to an hour old
        for rn, room in self.rooms.items():
            if self.occupant_is(room, bid):
                return rn
        if bid in self.assigned:
            return self.assigned[bid]
        r = self.b(bid).get("room")
        if r not in (None, ""):
            return sid(r)
        return None

    def occupant_is(self, room, bid):
        occ = room.get("occupied_by")
        if occ in (None, ""):
            return False
        if sid(occ) == bid:
            return True
        guest = self.b(bid).get("guest")
        if isinstance(occ, dict):
            return sid(occ.get("booking_id")) == bid
        return guest is not None and sid(occ) == sid(guest)

    def occupant_booking(self, rn):
        """Booking id of whoever the hotel system says is in the room (or None)."""
        room = self.rooms.get(rn, {})
        occ = room.get("occupied_by")
        if occ in (None, ""):
            return None
        if isinstance(occ, dict):
            occ = occ.get("booking_id") or occ.get("guest")
        occ = sid(occ)
        if occ in self.bookings or occ in self.overrides:
            return occ
        for bid, bk in self.bookings.items():
            if sid(bk.get("guest")) == occ:
                return bid
        return occ  # unknown guest: still treat the room as taken

    # ------------------------------------------------------------ events
    def poll_events(self):
        for _ in range(20):  # at most 1000 events per loop
            code, data = self.api.get(f"/events?after={self.events_after}")
            if code != 200 or data is None:
                return
            evs = find_list(data, "events")
            for ev in evs:
                eid = ev.get("event_id")
                if eid in self.seen_events:
                    continue
                self.seen_events.add(eid)
                try:
                    self.handle_event(ev)
                except Exception as e:
                    log.exception(f"  ! could not handle event {ev}: {e}")
                eid = ev.get("event_id")
                if isinstance(eid, int) and eid > self.events_after:
                    self.events_after = eid
            nxt = data.get("next") if isinstance(data, dict) else None
            if nxt is not None:
                try:
                    self.events_after = max(self.events_after, int(nxt))
                except (TypeError, ValueError):
                    self.events_after = nxt
            if len(evs) < 50:
                return

    def handle_event(self, ev):
        typ = ev.get("type")
        d = ev.get("data") or {}
        at = self.clock.parse(ev.get("occurred_at")) or self.now()
        bid = sid(d.get("booking_id") or (d.get("booking") or {}).get("booking_id"))
        if typ == "booking.created":
            bk = d.get("booking") if isinstance(d.get("booking"), dict) else d
            bid = sid(bk.get("booking_id"))
            self.bookings[bid] = {**self.bookings.get(bid, {}), **bk}
            log.info(f"[{Clock.fmt(at)}] new booking {bid}: {bk.get('guest')} {bk.get('room_type')} "
                     f"arr {bk.get('arrival_time')} step_free={bk.get('step_free')} kids={bk.get('children')} "
                     f"comment={bk.get('comment')!r}")
            self.read_comment_later(bid)
        elif typ == "booking.changed":
            ch = d.get("changes") or d.get("changed") or {k: v for k, v in d.items() if k != "booking_id"}
            if isinstance(ch, dict) and "field" in ch:
                ch = {ch["field"]: ch.get("to", ch.get("new", ch.get("value")))}
            if isinstance(ch, list):
                ch = {c.get("field"): c.get("to", c.get("new", c.get("value"))) for c in ch if isinstance(c, dict)}
            ch = {k: (v.get("to", v.get("new")) if isinstance(v, dict) and ("to" in v or "new" in v) else v)
                  for k, v in ch.items()}
            self.overrides.setdefault(bid, {}).update(ch)
            log.info(f"[{Clock.fmt(at)}] booking {bid} changed: {ch}")
            if "comment" in ch:
                self.prefs.pop(bid, None)
                self.read_comment_later(bid)
            if bid not in self.arrived:  # re-check the room we picked
                self.release(bid, "booking changed")
        elif typ == "booking.cancelled":
            self.cancelled.add(bid)
            log.info(f"[{Clock.fmt(at)}] booking {bid} cancelled")
            self.release(bid, "cancelled")
        elif typ == "guest.arrived":
            self.arrived.add(bid)
            room = self.current_room(bid)
            log.info(f"[{Clock.fmt(at)}] ARRIVED {bid} ({self.b(bid).get('guest')}) room={room}")
        elif typ == "guest.checked_out":
            self.left.add(bid)
            rn = sid(d.get("room")) or self.current_room(bid)
            self.assigned.pop(bid, None)
            if rn:
                self.dirty_since[rn] = at
            log.info(f"[{Clock.fmt(at)}] checked out {bid} from {rn} (dirty, clean by {Clock.fmt(at + CLEAN_DEADLINE)})")
        elif typ == "message.received":
            mid = sid(d.get("message_id"))
            if mid in self.messages:
                return
            m = {"id": mid, "raw_id": d.get("message_id"), "booking": bid, "text": d.get("text") or "",
                 "at": at, "done": mid in self.saved["replied"], "job": None}
            self.messages[mid] = m
            if not m["done"]:
                log.info(f"[{Clock.fmt(at)}] MESSAGE {mid} from {bid}: {m['text']!r}")
                m["job"] = self.pool.submit(self.brain.read_message, m["text"], self.b(bid) if bid else None)
        elif typ == "cleaning.finished":
            rn = sid(d.get("room"))
            self.cleaning.pop(rn, None)
            self.dirty_since.pop(rn, None)
            log.info(f"[{Clock.fmt(at)}] cleaned {rn}")
        elif typ == "repair.finished":
            rn = sid(d.get("room"))
            if self.repairing:
                self.repairing = None
            log.info(f"[{Clock.fmt(at)}] repaired {rn}")
        elif typ == "notice":
            self.on_notice(ev, d, at)
        else:
            log.info(f"[{Clock.fmt(at)}] event {typ}: {d}")

    def release(self, bid, why):
        if bid in self.assigned or bid in self.planned:
            log.info(f"  released room {self.assigned.get(bid) or self.planned.get(bid)} of {bid} ({why})")
        self.assigned.pop(bid, None)
        self.planned.pop(bid, None)

    # ---------------------------------------------------------- comments
    def read_comment_later(self, bid):
        if bid in self.prefs or bid in self.pref_jobs:
            return
        if sid(bid) in self.saved["prefs"]:
            self.prefs[bid] = self.saved["prefs"][sid(bid)]
            return
        bk = self.b(bid)
        if (bk.get("comment") or "").strip():
            self.pref_jobs[bid] = self.pool.submit(self.brain.read_comment, bk)

    def collect_comment_results(self):
        for bid, job in list(self.pref_jobs.items()):
            if job.done():
                del self.pref_jobs[bid]
                try:
                    p = job.result()
                except Exception as e:
                    p = rule_prefs(self.b(bid).get("comment") or "")
                    log.warning(f"  comment read failed for {bid}: {e}")
                if p:
                    self.prefs[bid] = p
                    log.info(f"  comment of {bid} {self.b(bid).get('comment')!r} -> "
                             f"{ {k: v for k, v in p.items() if v not in (False, [], 'none', '')} }")
                    if bid not in self.arrived and p.get("affects_room"):
                        self.release(bid, "comment read")

    # ----------------------------------------------------------- notices
    def on_notice(self, ev, d, at):
        text = d.get("text") or json.dumps(d)
        eid = sid(ev.get("event_id"))
        banner = "!" * 70
        log.warning(f"\n{banner}\nNOTICE at {Clock.fmt(at)}: {text}\n{banner}")
        with open(os.path.join(HERE, "NOTICE.txt"), "a", encoding="utf-8") as f:
            f.write(f"[{Clock.fmt(at)}] {text}\n")
        n = {"id": eid, "text": text, "at": at, "plan": self.saved["notice_plans"].get(eid), "applied": False}
        if not n["plan"]:
            n["job"] = self.pool.submit(self.brain.read_notice, text, list(self.rooms))
        self.notices.append(n)

    def handle_notices(self):
        now = self.now()
        for rn, (deadline, until) in list(self.protect.items()):
            if now >= until and now > deadline:
                del self.protect[rn]
                self.blocked_rooms.discard(rn)
                log.warning(f"  room {rn} reopened after the notice period")
        for n in self.notices:
            if n["applied"]:
                continue
            if not n["plan"]:
                job = n.get("job")
                if not job or not job.done():
                    continue
                n["plan"] = job.result()
                self.saved["notice_plans"][n["id"]] = n["plan"]
                self.save_state()
            p = n["plan"]
            n["applied"] = True
            log.warning(f"NOTICE PLAN: {json.dumps(p)}")
            self.blocked_rooms |= {sid(r) for r in p.get("blocked_rooms", [])}
            self.blocked_floors |= {int(f) for f in p.get("blocked_floors", [])}
            if p.get("move_guests_out"):
                self.evacuate = True
            if isinstance(p.get("cleaners_available"), int) and p["cleaners_available"] >= 0:
                self.cleaners = p["cleaners_available"]
            if p.get("repair_available") is False:
                self.repair_ok = False
            for r in p.get("rooms_to_clean", []):
                self.extra_clean.append(sid(r))
            if p.get("move_guests_out"):
                self.extra_clean += [sid(r) for r in p.get("blocked_rooms", [])]
            deadline = self.clock.parse(p.get("deadline"))
            if deadline:
                if deadline < self.now() - 60:
                    deadline += 1440 if self.clock.day == 0 else 0
                hold = int(p.get("hold_minutes") or 0)
                until = deadline + hold if hold > 0 else 10 ** 9  # no end given: keep closed all day
                for r in set(p.get("blocked_rooms", [])) | set(p.get("rooms_to_clean", [])):
                    self.protect[sid(r)] = (deadline, until)
                    log.warning(f"  room {r}: must be ready by {Clock.fmt(deadline)}, kept closed until {Clock.fmt(until) if hold > 0 else 'end of day'}")
            for r in p.get("rooms_to_repair", []):
                self.queue_repair(sid(r), 0, self.now(), "notice")
            rps = p.get("requests_per_second") or 0
            if rps and rps > 0:
                self.api.min_interval = max(1.0 / rps * 1.25, 0.25)
                log.warning(f"  API pace now one request every {self.api.min_interval:.2f}s")
            for bid in list(self.planned) + list(self.assigned):
                if bid not in self.arrived and self.is_blocked(self.assigned.get(bid) or self.planned.get(bid)):
                    self.release(bid, "room blocked by notice")
            if p.get("human_action"):
                log.warning(f"  HUMAN CHECK: {p['human_action']}  (deadline {p.get('deadline') or '?'})")

    def read_control(self):
        path = os.path.join(HERE, "control.json")
        try:
            mt = os.path.getmtime(path)
        except OSError:
            return
        if mt == self.control_mtime:
            return
        self.control_mtime = mt
        try:
            with open(path, encoding="utf-8") as f:
                c = json.load(f)
        except (OSError, ValueError) as e:
            log.warning(f"  control.json unreadable: {e}")
            return
        self.blocked_rooms |= {sid(r) for r in c.get("blocked_rooms", [])}
        self.blocked_floors |= {int(x) for x in c.get("blocked_floors", [])}
        for r in c.get("unblock_rooms", []):
            self.blocked_rooms.discard(sid(r))
        for fl in c.get("unblock_floors", []):
            self.blocked_floors.discard(int(fl))
        if "evacuate_blocked" in c:
            self.evacuate = bool(c["evacuate_blocked"])
        if c.get("cleaners") is not None:
            self.cleaners = int(c["cleaners"])
        self.extra_clean += [sid(r) for r in c.get("clean_first", [])]
        self.paused = bool(c.get("pause"))
        log.warning(f"control.json loaded: blocked rooms {sorted(self.blocked_rooms)}, floors {sorted(self.blocked_floors)}, "
                    f"evacuate={self.evacuate}, cleaners={self.cleaners}, pause={self.paused}")

    # ------------------------------------------------------------- rooms
    def refresh_rooms(self):
        code, data = self.api.get("/rooms")
        if code != 200:
            return False
        rooms = {}
        for r in find_list(data, "rooms"):
            rn = sid(r.get("room"))
            if rn is None:
                continue
            self.room_raw[rn] = r.get("room")
            r.setdefault("floor", int(rn[0]) if rn[0].isdigit() else None)
            if not r.get("type"):
                last = rn[-1]
                r["type"] = "single" if last in "12" else "double" if last in "34" else "family"
            rooms[rn] = r
            if r.get("clean") is False and rn not in self.dirty_since and not r.get("occupied_by"):
                self.dirty_since[rn] = self.now()
            if r.get("clean") and not r.get("cleaner_inside"):
                self.dirty_since.pop(rn, None)
                self.cleaning.pop(rn, None)
        self.rooms = rooms
        return True

    def refresh_bookings(self, force=False):
        if not force and time.monotonic() - self.last_bookings < BOOKINGS_REFRESH_SECONDS:
            return
        # the report comes in pages: {"page": 1, "pages": 3, "bookings": [...]}
        allb, page, pages = [], 1, 1
        while page <= pages and page <= 20:
            code, data = self.api.get(f"/bookings?page={page}")
            if code != 200:
                return
            allb += find_list(data, "bookings")
            try:
                pages = int(data.get("pages") or 1) if isinstance(data, dict) else 1
            except (TypeError, ValueError):
                pages = 1
            page += 1
        self.last_bookings = time.monotonic()
        for bk in allb:
            bid = sid(bk.get("booking_id"))
            if bid is None:
                continue
            self.bookings[bid] = bk
            st = str(bk.get("status") or "").lower()
            if "cancel" in st:
                self.cancelled.add(bid)
            self.read_comment_later(bid)

    def is_blocked(self, rn):
        if rn is None:
            return False
        room = self.rooms.get(rn, {})
        return rn in self.blocked_rooms or room.get("floor") in self.blocked_floors

    def needs(self, bid):
        bk = self.b(bid)
        p = self.prefs.get(bid) or {}
        need = TYPE_RANK.get(str(bk.get("room_type") or "single").lower(), 1)
        if p.get("upsize"):
            need = min(3, need + 1)
        need = max(need, TYPE_RANK.get(p.get("min_room_type"), 0))
        step_free = bool(bk.get("step_free")) or bool(p.get("needs_step_free"))
        floors = {1} if step_free else set(int(f) for f in p.get("allowed_floors") or [] if str(f).isdigit())
        try:
            kids = int(bk.get("children") or 0)
        except (TypeError, ValueError):
            kids = 0
        # NOTICE 13:59: lift stops at floor 2 -> anyone with a child must be on floor 1 or 2
        # (children in the booking, a child mentioned in the comment, or a child mentioned in a message)
        if kids > 0 or p.get("has_child") or bid in CHILD_GUESTS:
            floors = (floors & {1, 2}) if floors else {1, 2}
            if bid in CHILD_GUESTS:
                need = TYPE_RANK.get(str(bk.get("room_type") or "single").lower(), 1)
        soft_need = need
        if kids >= 2:
            soft_need = max(need, 3)
        elif kids == 1:
            soft_need = max(need, 2)
        return {
            "need": need, "soft_need": soft_need, "step_free": step_free, "floors": floors,
            "avoid_floors": set(int(f) for f in p.get("avoid_floors") or []),
            "avoid_rooms": set(sid(r) for r in p.get("avoid_rooms") or []),
            "wanted": set(sid(r) for r in p.get("wanted_rooms") or []),
            "prefer": p.get("prefer") or "none",
        }

    def suits(self, bid, rn, n=None, strict=True):
        n = n or self.needs(bid)
        room = self.rooms.get(rn)
        if not room or self.is_blocked(rn):
            return False
        rank = TYPE_RANK.get(str(room.get("type")).lower(), 0)
        if rank < (n["soft_need"] if strict else n["need"]):
            return False
        floor = room.get("floor")
        if n["floors"] and floor not in n["floors"]:
            return False
        if floor in n["avoid_floors"] or rn in n["avoid_rooms"]:
            return False
        if room.get("broken") or room.get("out_of_order"):
            return False
        return True

    def taken_by_other(self, rn, bid):
        occ = self.occupant_booking(rn)
        if occ and occ != bid and self.status_of(occ) not in ("left", "cancelled"):
            return True
        for other, r in list(self.assigned.items()) + list(self.planned.items()):
            if r == rn and other != bid and self.status_of(other) not in ("left", "cancelled"):
                return True
        return False

    def score(self, bid, rn, n, upcoming_step_free):
        room = self.rooms[rn]
        rank = TYPE_RANK.get(str(room.get("type")).lower(), 0)
        s = (rank - n["soft_need"]) * 10
        floor = room.get("floor") or 0
        if floor == 1 and not n["step_free"]:
            s += 4 + 6 * upcoming_step_free
        if n["prefer"] == "high_floor":
            s += (4 - floor) * 3
        elif n["prefer"] == "low_floor":
            s += (floor - 1) * 3
        if rn in n["wanted"]:
            s -= 15
        if not room.get("clean"):
            s += 25
        return s

    def pick_room(self, bid, allow_dirty):
        n = self.needs(bid)
        upcoming_sf = sum(1 for o in self.active_expected() if o != bid and self.needs(o)["step_free"]
                          and o not in self.assigned)
        tiers = (True, False)
        if n["soft_need"] > n["need"]:
            # only upsize for children if later guests who *need* that size still have enough rooms
            big = sum(1 for rn, r in self.rooms.items() if TYPE_RANK.get(str(r.get("type")).lower(), 0) >= n["soft_need"]
                      and not self.is_blocked(rn) and not self.taken_by_other(rn, bid))
            demand = sum(1 for o in self.active_expected() if o != bid and o not in self.assigned
                         and self.needs(o)["need"] >= n["soft_need"])
            if big - demand <= 0:
                tiers = (False,)
        for strict in tiers:
            cands = []
            for rn, room in self.rooms.items():
                if not self.suits(bid, rn, n, strict) or self.taken_by_other(rn, bid):
                    continue
                if room.get("cleaner_inside") and not allow_dirty:
                    continue
                if not room.get("clean") and not allow_dirty:
                    continue
                cands.append((self.score(bid, rn, n, upcoming_sf), rn))
            if cands:
                return min(cands)[1]
        return None

    def active_expected(self):
        return [bid for bid in set(self.bookings) | set(self.overrides) if self.status_of(bid) == "expected"]

    def do_assign(self, bid, rn, why):
        bk = self.b(bid)
        code, data = self.api.post("/assign", {"booking_id": bk.get("booking_id", bid), "room": self.room_raw.get(rn, rn)})
        if code and code < 300:
            moved = bid in self.arrived and self.current_room(bid) not in (None, rn)
            self.assigned[bid] = rn
            self.planned.pop(bid, None)
            self.overrides.setdefault(bid, {})["room"] = self.room_raw.get(rn, rn)
            self.stats["move" if moved else "assign"] += 1
            self.save_state()
            log.info(f"  {'MOVED' if moved else 'ASSIGNED'} {bid} ({bk.get('guest')}, {bk.get('room_type')}, "
                     f"step_free={bk.get('step_free')}, kids={bk.get('children')}) -> {rn}  [{why}]")
            return True
        return False

    def plan_rooms(self):
        now = self.now()
        # 1) guests in the house without a usable room: most urgent
        in_house = {b for b in set(self.bookings) | set(self.overrides) | self.arrived if self.status_of(b) == "in_house"}
        for bid in sorted(in_house):
            rn = self.current_room(bid)
            room = self.rooms.get(rn) if rn else None
            if rn and room:
                if self.evacuate and self.is_blocked(rn):
                    new = self.pick_room(bid, allow_dirty=False)
                    if new:
                        self.do_assign(bid, new, f"room {rn} closed by notice")
                    continue
                # assigned but guest found it dirty / taken -> give a clean one (they are still at reception)
                if bid in self.assigned and not room.get("clean") and not self.occupant_is(room, bid) \
                        and now - self.arrival(bid, now) < 30:
                    new = self.pick_room(bid, allow_dirty=False)
                    if new:
                        self.do_assign(bid, new, "arrived but planned room not clean yet")
                continue
            new = self.pick_room(bid, allow_dirty=False) or self.steal_room(bid, now)
            if new:
                self.do_assign(bid, new, "guest waiting at reception")
            else:
                if self.warned.get(bid, -999) < now - 10:
                    self.warned[bid] = now
                    log.warning(f"  !! no clean suitable room for waiting guest {bid} {self.needs(bid)}")
                self.planned[bid] = self.pick_room(bid, allow_dirty=True) or self.planned.get(bid)

        # 2) guests arriving soon, earliest first; step-free / special needs first on ties
        exp = sorted(self.active_expected(),
                     key=lambda x: (self.arrival(x, now), not self.needs(x)["step_free"], not self.prefs.get(x)))
        for bid in exp:
            arr = self.arrival(bid, now)
            if arr - now > ASSIGN_HORIZON:
                continue
            if bid in self.pref_jobs and arr - now > 20:
                continue  # wait for the comment to be read first
            cur = self.assigned.get(bid) or (sid(self.b(bid).get("room")) if self.b(bid).get("room") else None)
            if cur and cur in self.rooms and self.suits(bid, cur, strict=False) and not self.taken_by_other(cur, bid):
                self.assigned.setdefault(bid, cur)
                continue
            if cur and bid in self.assigned:
                log.info(f"  room {cur} no longer fits {bid}; choosing again")
                self.assigned.pop(bid, None)
            plan = self.planned.get(bid)
            if plan and self.rooms.get(plan, {}).get("clean") and not self.rooms[plan].get("cleaner_inside") \
                    and self.suits(bid, plan, strict=False) and not self.taken_by_other(plan, bid):
                self.do_assign(bid, plan, "planned room now clean")
                continue
            new = self.pick_room(bid, allow_dirty=False)
            if new:
                self.do_assign(bid, new, f"arrives {Clock.fmt(arr)}")
            else:
                dirty = self.pick_room(bid, allow_dirty=True)
                if dirty and dirty != self.planned.get(bid):
                    self.planned[bid] = dirty
                    log.info(f"  planned {dirty} for {bid} (arr {Clock.fmt(arr)}), needs cleaning first")

    def steal_room(self, waiting_bid, now):
        """A guest is at reception with no room: take a clean room promised to someone arriving later."""
        n = self.needs(waiting_bid)
        best = None
        for other, rn in list(self.assigned.items()):
            if other in self.arrived or self.status_of(other) != "expected":
                continue
            room = self.rooms.get(rn, {})
            if not room.get("clean") or room.get("cleaner_inside") or not self.suits(waiting_bid, rn, n, strict=False):
                continue
            occ = self.occupant_booking(rn)
            if occ and occ not in (other, waiting_bid):
                continue
            arr = self.arrival(other, now)
            if arr - now < 45:
                continue  # they are almost here too
            key = (TYPE_RANK.get(str(room.get("type")).lower(), 0), -arr)
            if best is None or key < best[0]:
                best = (key, rn, other)
        if best:
            _, rn, other = best
            log.info(f"  taking {rn} from {other} (arrives {Clock.fmt(self.arrival(other, now))}) for waiting {waiting_bid}")
            self.assigned.pop(other, None)
            return rn
        return None

    def arrival(self, bid, now):
        a = self.clock.parse(self.b(bid).get("arrival_time"))
        return a if a is not None else now

    # -------------------------------------------------------------- clean
    def plan_cleaning(self):
        now = self.now()
        busy = {rn for rn, r in self.rooms.items() if r.get("cleaner_inside")}
        for rn, sent in list(self.cleaning.items()):
            if now - sent > 90:
                self.cleaning.pop(rn, None)
        busy |= set(self.cleaning)
        free = self.cleaners - len(busy)
        if free <= 0:
            return
        need_by = {}
        for bid, rn in self.planned.items():
            if rn:
                need_by[rn] = min(need_by.get(rn, 10 ** 9), self.arrival(bid, now))
        cands = []
        for rn, r in self.rooms.items():
            if r.get("clean") or r.get("cleaner_inside") or rn in self.cleaning:
                continue
            occ = self.occupant_booking(rn)
            if occ and self.status_of(occ) == "in_house":
                continue  # never send a cleaner in while a guest is staying
            if occ and occ not in self.bookings and occ not in self.overrides:
                continue  # someone we do not know is in there: leave it
            if self.is_blocked(rn) and rn not in self.extra_clean:
                continue  # closed rooms: keep cleaners out unless a notice asks
            elif rn in self.extra_clean:
                prio = -1
            elif rn in need_by:
                prio = need_by[rn] - 60
            else:
                prio = self.dirty_since.get(rn, now) + CLEAN_DEADLINE - 60
            cands.append((prio, rn))
        for _, rn in sorted(cands)[:free]:
            code, _ = self.api.post("/clean", {"room": self.room_raw.get(rn, rn)})
            if code and code < 300:
                self.cleaning[rn] = now
                self.stats["clean"] += 1
                if rn in self.extra_clean:
                    self.extra_clean = [x for x in self.extra_clean if x != rn]
                log.info(f"  CLEANER -> {rn} (dirty since {Clock.fmt(self.dirty_since.get(rn))})")

    # ------------------------------------------------------------- repair
    def queue_repair(self, rn, prio, since, why):
        if not rn or rn not in self.rooms:
            log.warning(f"  cannot queue repair: unknown room {rn} ({why})")
            return
        for q in self.repair_queue:
            if q["room"] == rn:
                q["prio"] = min(q["prio"], prio)
                return
        if self.repairing and self.repairing[0] == rn:
            return
        self.repair_queue.append({"room": rn, "prio": prio, "since": since, "why": why})
        log.info(f"  repair queued for {rn} (prio {prio}, {why})")

    def plan_repairs(self):
        now = self.now()
        if self.repairing and now >= self.repairing[1]:
            self.repairing = None
        if self.repairing or not self.repair_queue or not self.repair_ok:
            return
        self.repair_queue.sort(key=lambda q: (q["prio"], q["since"]))
        q = None
        for cand in self.repair_queue:
            pr = self.protect.get(cand["room"])
            if pr and now + 45 + 30 > pr[0] and now < pr[1] and not self.occupant_booking(cand["room"]):
                continue  # an empty room the inspector needs: fix it after the hold
            q = cand
            break
        if q is None:
            return
        code, data = self.api.post("/repair", {"room": self.room_raw.get(q["room"], q["room"])})
        if code and code < 300:
            self.repair_queue.remove(q)
            ready = self.clock.parse((data or {}).get("ready_at")) if isinstance(data, dict) else None
            self.repairing = (q["room"], ready or now + 45)
            self.stats["repair"] += 1
            log.info(f"  REPAIR -> {q['room']} ({q['why']}, waited {now - q['since']} min)")
        elif code == 409 and re.search(r"busy until (\d{1,2}:\d{2})", str(data)):
            until = self.clock.parse(re.search(r"busy until (\d{1,2}:\d{2})", str(data)).group(1))
            self.repairing = ("(someone else)", until or now + 15)
        elif code and 400 <= code < 500 and not re.search(r"busy|already|progress", str(data), re.I):
            self.repair_queue.remove(q)  # refused for good; do not block the queue

    # ----------------------------------------------------------- messages
    def handle_messages(self):
        now = self.now()
        for m in self.messages.values():
            if m["done"]:
                continue
            job = m["job"]
            waited = now - m["at"]
            looks_urgent = bool(re.search(SAFETY_RE, m["text"].lower()))
            if job and not job.done():
                if waited < (8 if looks_urgent else 30):
                    continue
                res = rule_message(m["text"])
                log.warning(f"  Claude too slow for {m['id']}; replying with rules")
            else:
                try:
                    res = job.result() if job else rule_message(m["text"])
                except Exception:
                    res = rule_message(m["text"])
            self.act_on_message(m, res)

    def act_on_message(self, m, res):
        topics = [t for t in res.get("topics", []) if t in TOPICS] or ["question"]
        hurt = bool(res.get("someone_could_get_hurt")) or "safety" in topics
        money = bool(res.get("wants_money_back")) or "refund" in topics
        if hurt and "safety" not in topics:
            topics.append("safety")
        if money and "refund" not in topics:
            topics.append("refund")
        escalate = hurt or money
        broken = bool(res.get("needs_repair"))
        text = safe_reply(res.get("reply"), topics, hurt, money, broken)
        code, data = self.api.post("/reply", {"message_id": m["raw_id"], "text": text,
                                              "topics": topics, "escalate": escalate})
        if code is None:
            return  # API down: try again next loop
        if code >= 400 and not re.search(r"already", str(data), re.I) and not m.get("retried"):
            m["retried"] = True  # retry once next loop with the safe template
            m["job"] = None
            return
        m["done"] = True
        self.saved["replied"].add(m["id"])
        self.save_state()
        self.stats["reply"] += 1
        log.info(f"  REPLIED {m['id']} topics={topics} escalate={escalate} ({res.get('source')}, "
                 f"{self.now() - m['at']} min after): {text[:160]!r}")

        bid = m["booking"]
        room = sid(res.get("repair_room")) if res.get("repair_room") else (self.current_room(bid) if bid else None)
        if broken and m["id"] not in self.saved["repaired"]:
            self.saved["repaired"].add(m["id"])
            self.queue_repair(room, 0 if hurt else 1, m["at"], f"message {m['id']}")
        # new room needs (e.g. "I broke my leg, need ground floor")
        needs = res.get("room_needs") or {}
        if bid and needs.get("affects_room"):
            old = self.prefs.get(bid) or {}
            merged = {**old, **{k: v for k, v in needs.items() if v not in (None, "", [], "none", False)}}
            merged["affects_room"] = True
            self.prefs[bid] = merged
            log.info(f"  room needs of {bid} updated from message: {merged}")
            if self.status_of(bid) != "in_house":
                self.release(bid, "message changed needs")
            else:
                cur = self.current_room(bid)
                if cur and not self.suits(bid, cur, strict=False):
                    new = self.pick_room(bid, allow_dirty=False)
                    if new:
                        self.do_assign(bid, new, f"room {cur} no longer suitable: {m['text'][:60]}")
        if bid and res.get("move_guest") and self.status_of(bid) == "in_house":
            cur = self.current_room(bid)
            new = self.pick_room(bid, allow_dirty=False)
            if new and new != cur:
                self.do_assign(bid, new, f"guest problem: {m['text'][:60]}")

    # --------------------------------------------------------------- loop
    def finished(self):
        code, data = self.api.get("/status")
        if code in (409, 410):
            return True  # "No hotel day is running" / "The hotel day is over"
        if code != 200 or not isinstance(data, dict):
            return False
        flags = [data.get(k) for k in ("finished", "done", "over", "ended")]
        st = str(data.get("status") or data.get("state") or "").lower()
        return any(f is True for f in flags) or st in ("finished", "done", "ended", "over", "complete", "completed")

    def summary(self):
        log.info("=" * 70)
        log.info(f"Day summary: {self.stats}, API requests {self.api.count}")
        waiting = [m["id"] for m in self.messages.values() if not m["done"]]
        log.info(f"Unanswered messages: {waiting}; repair queue: {self.repair_queue}")
        log.info(f"Dirty rooms: {sorted(r for r, x in self.rooms.items() if not x.get('clean'))}")
        log.info(f"Log file: {LOG_FILE}")

    def run(self):
        code, data = self.api.get("/status")
        if code == 401:
            log.error("The hotel key is wrong or missing. Put HOTEL_KEY=... in .env")
            return
        def not_running(c, d):
            return c in (409, 410) or (c == 200 and isinstance(d, dict) and d.get("finished") is True)
        if not_running(code, data):
            log.info("No hotel day running yet (or only the last, finished one). Start the day on the website; "
                     "I am waiting for it...")
            while not_running(code, data) or code is None:
                time.sleep(1.0)
                code, data = self.api.call("GET", "/status", retries=0)
        log.info(f"Status: {code} {data}")
        self.day_started = True
        self.refresh_rooms()
        self.refresh_bookings(force=True)
        log.info(f"Hotel time {self.t()}: {len(self.rooms)} rooms, {len(self.bookings)} bookings")
        last_status = 0.0
        while True:
            t0 = time.monotonic()
            try:
                self.read_control()
                self.poll_events()
                self.refresh_rooms()
                self.refresh_bookings()
                self.collect_comment_results()
                self.handle_notices()
                if not self.paused:
                    self.handle_messages()
                    self.plan_rooms()
                    self.plan_cleaning()
                    self.plan_repairs()
                if time.monotonic() - last_status > 10:
                    last_status = time.monotonic()
                    if self.finished():
                        self.poll_events()
                        self.handle_messages()
                        log.info("The day is finished.")
                        break
            except KeyboardInterrupt:
                raise
            except Exception as e:
                log.exception(f"loop error: {e}")
            time.sleep(max(0.0, LOOP_SECONDS - (time.monotonic() - t0)))
        self.summary()


def manual(args):
    """python hotel.py call METHOD PATH [JSON]"""
    api = Api(BASE, KEY)
    method, path = args[0].upper(), args[1]
    body = json.loads(args[2]) if len(args) > 2 else None
    code, data = api.call(method, path, body, retries=1)
    print(code, json.dumps(data, indent=2))


def main():
    if not KEY:
        print("Missing HOTEL_KEY. Create a .env file next to hotel.py with:  HOTEL_KEY=your_key")
        sys.exit(1)
    if len(sys.argv) > 2 and sys.argv[1] == "call":
        return manual(sys.argv[2:])
    # state.json only matters when restarting during the same day: use --resume then.
    if "--resume" not in sys.argv and os.path.exists(os.path.join(HERE, "state.json")):
        os.remove(os.path.join(HERE, "state.json"))
    log.info(f"Hotel autopilot starting. API {BASE}. Log: {LOG_FILE}")
    hotel = Hotel(Api(BASE, KEY), Brain())
    try:
        hotel.run()
    except KeyboardInterrupt:
        log.info("Stopped by hand.")
        hotel.summary()


if __name__ == "__main__":
    main()
