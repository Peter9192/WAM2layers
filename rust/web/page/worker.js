// Runs the model in the background, so that the page keeps responding.
import init, { Model } from "./engine/wam2layers.js";

const ready = init();
const model = ready.then(() => new Model());

onmessage = async ({ data }) => {
  try {
    if (data.files) for (const { name, bytes } of data.files) (await model).add_file(name, bytes);
    if (data.config) await run(await model, data.config, data.preprocess);
  } catch (error) {
    postMessage({ error: error.message ?? String(error) });
  }
};

async function run(model, config, preprocess) {
  let start = performance.now();
  const seconds = () => (performance.now() - start) / 1000;
  const timing = {};
  if (preprocess) {
    postMessage({ status: "Preprocessing..." });
    model.preprocess(config);
    timing.preprocess = seconds();
  }
  start = performance.now();
  model.start(config);
  const [latitude, longitude] = [model.latitude(), model.longitude()];
  postMessage({ grid: { latitude, longitude, mask: model.mask(), backward: model.is_backward() } });

  let drawn = 0;
  while (true) {
    const step = model.advance();
    const now = performance.now();
    if (step.finished || now - drawn > 100) {
      postMessage({ map: { time: step.time, tracked: model.tracked(), air: model.in_the_air() } });
      drawn = now;
    }
    if (step.file) {
      const bytes = model.file(step.file);
      const name = step.file.split("/").pop();
      postMessage({ output: { name, summary: step.summary, bytes } }, [bytes.buffer]);
    }
    if (step.finished) break;
  }
  timing.track = seconds();
  postMessage({ done: timing });
}
