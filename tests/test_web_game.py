import json
import threading
import urllib.request

from levelforge.grid import Level
from levelforge.web_game import WEB_DIR, GameSession, make_handler

# 1 = down: the player stands above a crate that sits above a plate
LEVEL = "#####\n# @ #\n# n #\n# . #\n#   #\n#####"


def session(**kw):
    return GameSession(Level.from_ascii(LEVEL), None, learn=False, **kw)


def test_push_onto_plate_reports_the_event_the_client_animates():
    s = session()
    ev = s.move(1)["event"]
    assert ev["moved"] and ev["from"] == [2, 1] and ev["to"] == [2, 2]
    assert ev["push"] == {"from": [2, 2], "to": [2, 3], "kind": 0, "placed": True, "removed": False, "broken": False}
    assert ev["solved"] and ev["energy_cost"] == 1
    st = s.state()
    assert st["solved"] and st["moves"] == 1 and st["pushes"] == 1 and st["on_goal"] == 1


def test_bumps_are_not_recorded_and_undo_replays_to_the_previous_position():
    s = session()
    assert s.move(0)["event"]["blocked"]           # wall above: nothing changes
    assert s.state()["moves"] == 0
    s.move(2)                                     # step left
    s.move(1)                                     # walk down beside the crate
    before = s.state()
    s.move(3)                                     # push the crate right, against the far wall (a dead push)
    s.undo()
    assert s.state()["agent"] == before["agent"] and s.state()["boxes"] == before["boxes"]
    assert s.state()["moves"] == before["moves"]


def test_blocked_push_does_not_end_and_undo_reopens_a_finished_attempt():
    s = GameSession(Level.from_ascii("######\n#@n .#\n#    #\n######"), None, learn=False)
    s.move(1)                                     # step down
    s.move(3)                                     # right, under the crate
    ev = s.move(0)["event"]                       # push the crate up into the wall: blocked, not failed
    assert ev["invalid_push"] and not ev["done"]
    s.move(2); s.move(0)                          # back to the start
    ev = s.move(3)["event"]                       # push right: (3,1) is not a corner, fine
    assert ev["push"] and not ev["done"]
    ev = s.move(3)["event"]                       # onto the plate
    assert ev["solved"]
    s.undo()
    assert not s.state()["done"] and s.state()["on_goal"] == 0


def test_astar_mode_plays_to_a_solve_and_marks_the_attempt_assisted():
    s = session()
    s.set_mode("astar")
    assert s.state()["mode"] == "astar"
    for _ in range(10):
        if s.agent_step()["event"] is None or s.state()["done"]:
            break
    st = s.state()
    assert st["solved"] and st["assisted"] and st["mode"] == "player"


def test_rl_mode_without_a_model_explains_why():
    s = session(ppo_model="does/not/exist.zip")
    s.set_mode("rl")
    assert s.state()["mode"] == "player" and "No RL model" in s.state()["notice"]


def test_http_api_serves_the_page_and_moves():
    from http.server import ThreadingHTTPServer

    s = session()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(s))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "game.js" in page and (WEB_DIR / "game.js").exists()
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
        conn.request("GET", "/../web_game.py")              # no reading outside web/
        assert conn.getresponse().status == 404
        conn.close()
        req = urllib.request.Request(base + "/api/move", data=json.dumps({"action": 1}).encode(),
                                     headers={"Content-Type": "application/json"})
        out = json.loads(urllib.request.urlopen(req).read())
        assert out["event"]["solved"] and out["state"]["solved"]
    finally:
        server.shutdown()
        server.server_close()
