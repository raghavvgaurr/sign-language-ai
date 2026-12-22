// MediaPipe runs here, off the main thread, so video and UI stay smooth while a model frame takes ~20 ms.
// Classic worker (not module): MediaPipe's wasm loader needs importScripts; the bundle comes in via dynamic import().
let gesture, delegate = "GPU";

async function load() {
  const { FilesetResolver, GestureRecognizer } = await import("./vendor/vision_bundle.mjs");
  const files = await FilesetResolver.forVisionTasks(new URL("./vendor/wasm", location.href).href);
  const make = async (Cls, opts) => {
    try { return await Cls.createFromOptions(files, { ...opts, baseOptions: { ...opts.baseOptions, delegate: "GPU" } }); }
    catch { delegate = "CPU"; return await Cls.createFromOptions(files, { ...opts, baseOptions: { ...opts.baseOptions, delegate: "CPU" } }); }
  };
  gesture = await make(GestureRecognizer, { baseOptions: { modelAssetPath: "/models/gesture_recognizer.task" },
    runningMode: "VIDEO", numHands: 1, minHandDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  postMessage({ type: "ready", delegate });
}

const plain = (l) => l && l.map((q) => ({ x: q.x, y: q.y, z: q.z }));
onmessage = (e) => {
  const { frame, ts } = e.data;
  try {
    const r = gesture.recognizeForVideo(frame, ts);
    const g = r.gestures?.[0]?.[0];
    postMessage({ type: "gesture", ts, lm: plain(r.landmarks?.[0]), g: g && { categoryName: g.categoryName, score: g.score } });
  } catch (err) { postMessage({ type: "error", text: String(err) }); }
  frame.close();
};

load().catch((err) => postMessage({ type: "fatal", text: String(err) }));
