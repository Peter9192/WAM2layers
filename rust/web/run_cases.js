// Run the small test cases with the web engine, without the page. Used by compare_hosts.py, both
// in Node and in a browser. Returns the SHA-256 of every file that the model makes.

export const CASES = [
  ["config_rhine.yaml", true, true],
  ["config_west_africa.yaml", false, true],
  ["config_rhine_pl.yaml", true, false], // pressure levels; the mask is a shapefile
];

export async function runCases(Model, inputs) {
  const hashes = {};
  for (const [config, preprocess, track] of CASES) {
    const model = new Model();
    for (const [name, bytes] of Object.entries(inputs)) model.add_file(name, bytes);
    const text = new TextDecoder().decode(inputs[config]);
    if (preprocess) model.preprocess(text);
    if (track) {
      model.start(text);
      while (!model.advance().finished);
    }
    for (const name of model.files().filter((name) => !(name in inputs))) {
      const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", model.file(name)));
      hashes[name] = Array.from(hash, (byte) => byte.toString(16).padStart(2, "0")).join("");
    }
    model.free();
  }
  return hashes;
}
