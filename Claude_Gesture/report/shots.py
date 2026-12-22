"""Report screenshots: drives headless Edge over the DevTools protocol, scrolls for real, captures PNGs.
Needs the app running on localhost:8000.  python report/shots.py"""
import sys, asyncio, base64, json, os, subprocess, tempfile, time, urllib.request
import websockets

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUT = os.path.join(os.path.dirname(__file__), "fig")
SHOTS = [  # name, url, width, height, js run before capture
    ("hero", "/", 1440, 900, "window.scrollTo(0,0)"),
    ("studio", "/", 1440, 1000, "window.scrollTo(0, document.getElementById('studio').offsetTop - 20)"),
    ("how", "/", 1440, 1000, "window.scrollTo(0, document.getElementById('how').offsetTop - 20)"),
    ("lab", "/", 1440, 1250, "window.scrollTo(0, document.getElementById('lab').offsetTop - 20)"),
    ("chart", "/chart.html", 1200, 1500, "0"),
    ("mobile", "/", 390, 844, "window.scrollTo(0, document.getElementById('studio').offsetTop + 120)"),
    ("mobile_tiles", "/", 390, 844, "window.scrollTo(0, document.querySelector('.boardCard').getBoundingClientRect().top + scrollY - 70)"),
]


async def main():
    port = 9333
    prof = tempfile.mkdtemp()
    p = subprocess.Popen([EDGE, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={prof}",
                          "--hide-scrollbars", "--autoplay-policy=no-user-gesture-required", "about:blank"])
    try:
        for _ in range(50):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json")); break
            except Exception:
                time.sleep(0.2)
        ws_url = next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"]
        async with websockets.connect(ws_url, max_size=50_000_000) as ws:
            n = 0
            async def cdp(method, **params):
                nonlocal n; n += 1; my = n
                await ws.send(json.dumps({"id": my, "method": method, "params": params}))
                while True:
                    m = json.loads(await ws.recv())
                    if m.get("id") == my: return m.get("result", {})
            await cdp("Page.enable")
            # fake camera: the reference photo of the letter H, so screenshots show live recognition
            await cdp("Page.addScriptToEvaluateOnNewDocument", source="""
              navigator.mediaDevices.getUserMedia = async () => {
                const img = new Image(); img.src = '/ref/H.jpg'; await img.decode();
                const c = document.createElement('canvas'); c.width = 640; c.height = 480; const g = c.getContext('2d');
                setInterval(() => { g.fillStyle = '#222'; g.fillRect(0, 0, 640, 480); g.drawImage(img, 120, 40, 400, 400); }, 33);
                return c.captureStream(30);
              };""")
            for name, url, w, h, js in [s for s in SHOTS if len(sys.argv) < 2 or s[0] in sys.argv[1:]]:
                await cdp("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=2 if w < 500 else 1, mobile=w < 500)
                await cdp("Page.navigate", url="http://localhost:8000" + url)
                await asyncio.sleep(9 if "studio" in name or "mobile" == name else 4)
                await cdp("Runtime.evaluate", expression=js)
                await asyncio.sleep(8 if name in ("studio","mobile") else 2.5)  # let reveal / word animations finish
                img = await cdp("Page.captureScreenshot", format="png")
                open(os.path.join(OUT, name + ".png"), "wb").write(base64.b64decode(img["data"]))
                print("saved", name)
    finally:
        p.terminate()

asyncio.run(main())
