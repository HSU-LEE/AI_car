"""The browser view of a running program: a small web server that sends the latest view and takes keys and boxes back.

Used by lane_follow.py and the tune / camera tools (through lane_follow, which re-exports these names).
The page itself is view_page.html next to this file. Keys need the secret in web_key.json (aicar opens the address with it).
"""
import collections
import hmac
import json
import secrets
import os
import select
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from overlay import Canvas
from safe_io import write_json

WEB_KEY_FILE = Path(__file__).with_name("web_key.json")


def web_key():
    """Secret for sending keys from the web page, made once and kept on the Pi. aicar puts it in the address it opens."""
    try:
        return json.loads(WEB_KEY_FILE.read_text())
    except (OSError, ValueError):
        key = secrets.token_urlsafe(16)
        write_json(WEB_KEY_FILE, key, backup=False, mode=0o600)
        return key


# Keys typed with the Korean layout on: the English key at the same place (two-set layout), shifted ones too.
_KO_KEYS = dict(zip("ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔㅁㄴㅇㄹㅎㅗㅓㅏㅣㅋㅌㅊㅍㅠㅜㅡㅃㅉㄸㄲㅆㅒㅖ",
                    "qwertyuiopasdfghjklzxcvbnmQWERTOP"))
_KO_FIRST = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
_KO_MID = ["ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅗㅏ", "ㅗㅐ", "ㅗㅣ", "ㅛ", "ㅜ", "ㅜㅓ", "ㅜㅔ", "ㅜㅣ", "ㅠ", "ㅡ",
           "ㅡㅣ", "ㅣ"]
_KO_LAST = ["", "ㄱ", "ㄲ", "ㄱㅅ", "ㄴ", "ㄴㅈ", "ㄴㅎ", "ㄷ", "ㄹ", "ㄹㄱ", "ㄹㅁ", "ㄹㅂ", "ㄹㅅ", "ㄹㅌ", "ㄹㅍ", "ㄹㅎ", "ㅁ", "ㅂ",
            "ㅂㅅ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
_KO_PAIRS = {"ㄳ": "ㄱㅅ", "ㄵ": "ㄴㅈ", "ㄶ": "ㄴㅎ", "ㄺ": "ㄹㄱ", "ㄻ": "ㄹㅁ", "ㄼ": "ㄹㅂ", "ㄽ": "ㄹㅅ", "ㄾ": "ㄹㅌ", "ㄿ": "ㄹㅍ",
             "ㅀ": "ㄹㅎ", "ㅄ": "ㅂㅅ", "ㅘ": "ㅗㅏ", "ㅙ": "ㅗㅐ", "ㅚ": "ㅗㅣ", "ㅝ": "ㅜㅓ", "ㅞ": "ㅜㅔ", "ㅟ": "ㅜㅣ", "ㅢ": "ㅡㅣ"}


def english_keys(text):
    """Text typed with the Korean layout on, as the English keys pressed (ㅈ -> w; a syllable the input method built from
    several keys, such as 녀 from s u, back into those keys). Other characters are left as they are."""
    out = []
    for c in text:
        code = ord(c) - 0xAC00
        if 0 <= code < 11172:       # A whole syllable: its parts, in the order they were typed.
            jamo = _KO_FIRST[code // 588] + _KO_MID[(code % 588) // 28] + _KO_LAST[code % 28]
        else:
            jamo = _KO_PAIRS.get(c, c)
        out.append("".join(_KO_KEYS.get(j, j) for j in jamo))
    return "".join(out)


def terminal_lines(fd):
    """Keys typed in the terminal, in its normal line mode: nothing counts until Enter. Each finished line gives its keys
    (spaces left out); an empty line (Enter alone) gives Enter, "\n". "" while no line is finished; "q" once the terminal is gone."""
    if not select.select([fd], [], [], 0)[0]:
        return ""
    data = os.read(fd, 4096)        # (Bytes: the terminal's own line, no Python buffer.)
    if not data:
        # End of input (ssh dropped, window closed): quit without saving ("q" in every tool), so the camera is let go. Above
        # all not Enter: that saves what was half registered.
        return "q"
    text = data.decode("utf-8", "ignore")
    keys = ""
    for line in text.split("\n")[:-1] if text.endswith("\n") else text.split("\n"):
        line = english_keys("".join(line.split()))
        keys += line if line else "\n"
    return keys


class KeyInbox:
    """Keys typed on the web page, waiting for the running program. Keys only: the page can run nothing else on the car."""

    def __init__(self):
        self.pending = collections.deque(maxlen=64)     # A program that reads none keeps only the newest.

    def add(self, text):
        self.pending.extend(c for c in text if " " <= c <= "~" or c in "\n\r\x03")

    def take(self):
        """Keys typed since the last call. Ctrl+C acts as it does in a terminal, so each program's existing clean exit runs."""
        keys = ""
        while self.pending:
            keys += self.pending.popleft()
        if "\x03" in keys:
            raise KeyboardInterrupt
        return keys


class Stream:
    """Send the debug view to a browser, and take keys from it for the running program (self.keys).

    The page fetches the latest view one at a time (/frame.bin): the camera picture as JPEG plus the drawing commands
    (overlay.Canvas), which the browser paints itself. The Pi draws nothing and encodes only the plain picture.
    If Wi-Fi drops briefly or the program restarts, the page reconnects on its own, and a slow client always gets the latest view with none queued up.
    Encoding runs on the browser request thread, not the main loop, and only while someone is watching (not while the page is paused or hidden).
    """

    PAGE = (Path(__file__).with_name("view_page.html")).read_text(encoding="utf-8")     # The page: HTML, CSS and its script.

    def __init__(self, port, title="AICAR", keys_help=None, confirm="", key=None, serve=True, drag_share=0):
        """keys_help: the keys this program reads, shown under the view. With it, keys pressed on the page go straight to the program, with no click.

        confirm: of those, the ones that save or quit. The page asks for them twice, so a stray key cannot.
        A browser sends keys only with the secret in the address aicar opens (web_key). Without it the page only shows the view.

        drag_share: how much of the picture's width, from the left, is the camera view a box can be dragged on (read_box). 0 turns dragging off.
        """
        import logging
        import flask.cli
        from flask import Flask, Response, request
        from werkzeug.serving import make_server
        logging.getLogger("werkzeug").setLevel(logging.ERROR)   # Turn off the request log printed for every frame.
        flask.cli.show_server_banner = lambda *_: None          # And the startup lines.
        self.img, self.seq = None, 0            # Latest view (Canvas or ndarray) and its number, written by the main loop.
        self.jpg, self.jpg_seq = None, -1       # Last painted JPEG (legacy /frame.jpg, /video) and the view number it came from.
        self.bin, self.bin_seq = None, -1       # Last page payload (/frame.bin) and the view number it came from.
        self.lock = threading.Lock()
        self.new_frame = threading.Condition()  # Wakes the requests waiting for a newer view.
        self.last_request = -1e9                # Time a browser last fetched a frame (used for watching).
        self.keys = KeyInbox()
        self.dragged = None                     # Last box dragged on the page, not yet read.
        self.key = web_key() if key is None else key
        self.program = secrets.token_hex(4)     # Tells this program from whichever one a page was opened for.
        app = Flask(__name__)
        page = (self.PAGE.replace("__TITLE__", title).replace("__KEYS_TO_PROGRAM__", "true" if keys_help else "false")
                .replace("__KEYS_HELP__", keys_help or "").replace("__PROGRAM__", self.program)
                .replace("__CONFIRM__", json.dumps(confirm)).replace("__DRAG__", json.dumps(drag_share)))

        @app.route("/")
        def index():
            allowed = hmac.compare_digest(request.args.get("key", ""), self.key)
            return Response(page.replace("__KEY__", self.key if allowed else ""), mimetype="text/html",
                            headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

        def latest(get, mimetype):
            # Wait up to 1 second for a view newer than after, then send only the latest one.
            self.last_request = time.monotonic()
            after = request.args.get("after", -1, type=int)
            if after > self.seq:        # The program restarted and the number went back to the start, so just send the latest view.
                after = -1
            with self.new_frame:
                self.new_frame.wait_for(lambda: self.img is not None and self.seq > after, timeout=1.0)
            data, seq = get()
            if data is None or seq <= after:
                return Response(status=204, headers={"X-AICAR-Program": self.program})
            return Response(data, mimetype=mimetype,
                            headers={"X-Seq": str(seq), "X-AICAR-Program": self.program, "Cache-Control": "no-store"})

        @app.route("/frame.bin")
        def frame_bin():
            """The page's view: picture plus drawing commands (overlay.Canvas.payload)."""
            return latest(self.payload, "application/octet-stream")

        @app.route("/frame.jpg")
        def frame():
            """The view painted on the Pi, for other programs that open the URL directly."""
            return latest(self.encoded, "image/jpeg")

        @app.route("/ping")
        def ping():
            """Connection check while the page is paused. Does not count as watching, so nothing is drawn or encoded."""
            return Response(status=204, headers={"X-AICAR-Program": self.program, "Cache-Control": "no-store"})

        @app.route("/key", methods=["POST"])
        def key():
            if not hmac.compare_digest(request.headers.get("X-AICAR-Key", ""), self.key):
                return Response(status=403)
            if (request.content_length or 0) > 32:
                return Response(status=413)
            text = request.get_data(as_text=True)
            # A page opened for an earlier program must not press this one's keys. It can still stop it.
            if request.headers.get("X-AICAR-Program") != self.program and text != "\x03":
                return Response(status=409)
            self.keys.add(text)
            return Response(status=204)

        @app.route("/box", methods=["POST"])
        def box():
            if not drag_share:
                return Response(status=404)
            if not hmac.compare_digest(request.headers.get("X-AICAR-Key", ""), self.key):
                return Response(status=403)
            if request.headers.get("X-AICAR-Program") != self.program:
                return Response(status=409)
            if (request.content_length or 0) > 64:
                return Response(status=413)
            try:
                x0, y0, x1, y1 = (float(v) for v in request.get_data(as_text=True).split(","))
            except ValueError:
                return Response(status=400)
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):       # Also refuses nan.
                return Response(status=400)
            self.dragged = (x0, y0, x1, y1)
            return Response(status=204)

        @app.route("/video")
        def video():
            """Legacy MJPEG stream, for other programs that open the URL directly."""
            def gen():
                last = -1
                while True:
                    time.sleep(0.05)
                    self.last_request = time.monotonic()
                    jpg, seq = self.encoded()
                    if jpg is not None and seq != last:
                        last = seq
                        yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

        self.app = app
        if serve:
            try:
                server = make_server("0.0.0.0", port, app, threaded=True)
            except (OSError, SystemExit) as e:   # Otherwise the page and its keys would still reach whichever program holds the port.
                raise SystemExit(f"port {port} is in use by another program. Run aicar stop first ({e})")
            threading.Thread(target=server.serve_forever, daemon=True).start()

    @property
    def watching(self):
        """Whether a browser fetched a frame in the last 2 seconds. If nobody is watching, the view does not need to be drawn."""
        return time.monotonic() - self.last_request < 2.0

    def read_keys(self, terminal=True):
        """Keys pressed since the last call: on the web page, then in the terminal the program was started from (a line at a
        time: what is typed counts once Enter is pressed, see terminal_lines)."""
        keys = self.keys.take()
        if terminal:
            keys += terminal_lines(sys.stdin.fileno())
        return keys

    def read_box(self):
        """The box dragged on the page since the last call, as (left, top, right, bottom) fractions of the camera view, or None."""
        box, self.dragged = self.dragged, None
        return box

    def update(self, view):
        """Store the view without drawing or encoding it: an overlay.Canvas (commands the browser paints) or a plain ndarray.

        Neither the view nor its base picture may be modified afterward.
        """
        with self.new_frame:
            self.img = view
            self.seq += 1
            self.new_frame.notify_all()

    def payload(self):
        """Page payload of the latest view. Built only when the view is new, once even if several browsers are connected."""
        with self.lock:
            view, seq = self.img, self.seq
            if view is not None and seq != self.bin_seq:
                self.bin = (view if isinstance(view, Canvas) else Canvas(view)).payload()
                self.bin_seq = seq
            return self.bin, self.bin_seq

    def encoded(self):
        """JPEG of the latest view painted on the Pi (legacy URLs only). Encodes only when the view is new."""
        with self.lock:
            view, seq = self.img, self.seq
            if view is not None and seq != self.jpg_seq:
                self.jpg = cv2.imencode(".jpg", np.asarray(view), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                self.jpg_seq = seq
            return self.jpg, self.jpg_seq
