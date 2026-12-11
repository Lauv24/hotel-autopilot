# Hotel autopilot

A Python program that runs the pretend hotel for one day through the hotel API: it gives rooms to arriving guests, follows booking comments, keeps rooms clean, answers guest messages, sends the repair person, and acts on the mid-day notice.

## Setup

```
python -m pip install requests anthropic
copy .env.example .env      # then put your HOTEL_KEY in .env
```

Claude is optional. With `ANTHROPIC_API_KEY` in `.env` (or `HOTEL_USE_CLAUDE=1` after `ant auth login`), the program uses Claude (`claude-opus-5-5`, low effort, JSON-schema output) to read comments, messages and the notice. Without it, or whenever a Claude call fails, is slow or declines, it falls back to keyword rules.

## Run

1. Start the day on the website.
2. Straight away run: `python hotel.py`
3. It stops by itself when `/status` says the day is finished. Everything it does is written to `logs/run-*.log`.

If it crashes or you stop it mid-day, restart with `python hotel.py --resume`. It reads all events again from the start and skips messages it has already answered (`state.json`). Without `--resume` the program starts fresh, so it never mixes up two days.

## How it decides (one loop every 1.5 s, at most 4 API requests a second)

| Job | Rule |
|---|---|
| Rooms | Guests already waiting at reception come first. Guests arriving within the next 3 hotel hours get a room in advance, but only if it is free and clean. If the best room is still dirty, it is marked "planned" and goes to the front of the cleaning queue. It is assigned as soon as it is clean. |
| Suitable | The room type must be at least the booked type. `step_free` guests, and comments like "wheelchair" or "crutches", mean floor 1 only. Comments can also set a minimum size, floors to avoid, rooms to avoid or a preferred floor. Guests with children get a bigger room only if later guests who need that size still have enough rooms. The program saves big rooms and floor 1 for the guests who need them. |
| No room | If a guest is waiting and nothing is free, the program takes a clean room promised to someone arriving 45+ minutes later. The later guest is given another room afterwards. |
| Cleaning | Up to 2 cleaners. A room is cleaned only if no guest is staying in it, and never on a closed floor. The order is: rooms needed for the next arrival, then rooms closest to their 4-hour deadline. |
| Messages | Each reply has its topics (all that apply). `escalate` is true only for refund or safety. The reply text is checked so it never promises money back: if it does, a safe template is sent instead. Safety messages fall back to rules after 8 hotel minutes, others after 30. |
| Repairs | Broken things go into a queue for the single repair person, with safety jobs first. |
| Moves | A guest is moved only when their room is closed by the notice, their needs changed (for example they now need step-free), or the room is unusable or unsafe. |
| Notice | Shown in a big banner and saved in `NOTICE.txt`. It is turned into a plan: closed rooms or floors, whether to move guests out, cleaner count, rooms to clean or repair, and a new rate limit. The plan is applied automatically. |

## Steering it during the day

Copy `control.example.json` to `control.json` and edit it while the program runs. It is re-read every loop. Use it for blocking rooms or floors, moving guests out (`evacuate_blocked`), changing the number of cleaners, cleaning some rooms first, or pausing.

Calling the API by hand:

```
python hotel.py call GET /rooms
python hotel.py call POST /assign "{\"booking_id\": \"B12\", \"room\": 304}"
```

## Testing offline

`sim_server.py` is a rough fake of the API, with a 96-second day and a notice at 14:00:

```
python sim_server.py
set HOTEL_KEY=test& set HOTEL_BASE=http://127.0.0.1:8765/api/hotel/v1& set HOTEL_LOOP_SECONDS=0.5& python hotel.py
```

## Results

| Run | Score | Notes |
|---|---|---|
| Practice 1 | 70 / 100 | The notice was not understood (0/25). Rules fixed afterwards. |
| Practice 2 | 99 / 100 | The program handled everything by itself, including the notice. |
| **Final** | **90 / 100** | Rooms 26/30, guest requests 15/15, cleaning 10/10, messages and repairs 13.9/20, notice 25/25. |

### The final run

- **Notice (13:59):** "The lift now stops at floor 2... Nobody with a child should have to use the stairs. Move anyone this affects by 16:59, and follow the same rule for everyone who arrives later." The keyword rules could not turn this into a plan, so the program flagged a human check. I moved the affected guests to floors 1-2 by hand with `/assign` (all done by 14:09). Then I added the rule to `Hotel.needs()`: guests with children may only use floors 1-2. After a restart with `--resume`, the program applied it to later arrivals by itself, for example the family with three children given room 105.
- **Lost room points (4):** two moves I made by hand were judged "for no reason":
  - Zoe Singh had 0 children in her booking. Only a noise message mentioned a daughter.
  - Grace Walker was moved to free a floor-1 double for a guest on crutches.

  The scorer trusts the booking data. The `CHILD_GUESTS` list in `hotel.py` is from this run.
- **Lost message points (6.1):** this day's messages were worded indirectly ("we shouldn't have to pay for tonight", "stuck behind an accident on the motorway", "blows warm air whatever I press"), so the keyword rules got some topic tags wrong. Each miss was fixed in the rules during the day and the program restarted with `--resume`, but a reply can only be sent once.

### What I would change next

- Only move a guest who is already staying when the booking data clearly shows a reason. Remove the `CHILD_GUESTS` list, and if in doubt, don't move.
- Use an LLM (Claude) to read messages and notices instead of keyword rules. The code already supports this when `ANTHROPIC_API_KEY` is set.
