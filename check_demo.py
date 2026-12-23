"""Run real requests against a temporary local instance of the demo."""
import json
import socket
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import uvicorn


def check():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config("demo:app", log_level="warning"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 120
            while not server.started:
                if not worker.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Server did not start")
                time.sleep(.1)
            with urlopen(url, timeout=10) as response:
                assert "مشاعر" in response.read().decode()

            def post(text, aspect=""):
                body = json.dumps(dict(text=text, aspect=aspect)).encode()
                req = Request(url + "/predict", body, {"Content-Type": "application/json"})
                with urlopen(req, timeout=60) as response:
                    return json.load(response)

            mixed = "الغرفة نظيفة لكن الخدمة سيئة"
            for text, aspect in [("الخدمة ممتازة", ""), ("الفندق سيئ جدا", ""),
                                 (mixed, "الغرفة"), (mixed, "الخدمة")]:
                result = post(text, aspect)
                assert result["task"] == ("aspect" if aspect else "sentence")
                print(text, aspect, result)
            try:
                post(mixed, "الموقع")
            except HTTPError as error:
                assert error.code == 422
            else:
                raise AssertionError("Absent target accepted")
        finally:
            server.should_exit = True
            worker.join(timeout=10)


if __name__ == "__main__":
    check()
