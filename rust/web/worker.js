// Runs training or evolution for the page (app/src/background.rs): a second copy of the app's wasm that steps
// the job, posting each round's messages and file changes back.
import init, { worker_start, worker_step } from "./rocket-lander.js";

const ready = init();
let stop = false;

function loop() {
  const r = worker_step(stop);
  postMessage(r);
  if (!r.done) setTimeout(loop, 0); // let a stop message in between rounds
}

onmessage = async (e) => {
  await ready;
  if (e.data.stop) { stop = true; return; }
  const r = worker_start(e.data.kind, e.data.spec, e.data.files);
  postMessage(r);
  if (!r.done) setTimeout(loop, 0);
};
