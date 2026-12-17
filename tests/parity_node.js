// usage: node tests/parity_node.js model.json file.wav[:rpm] ...  -> JSON lines
const fs = require("fs");
const T = require("../web/thrumscope.js");
const bundle = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
for (const arg of process.argv.slice(3)) {
  const [path, rpm] = arg.split(":");
  const buf = fs.readFileSync(path);
  const { x, fs: sr } = T.parseWav(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length));
  const r = T.analyze(bundle, x, sr, { rpm: rpm ? Number(rpm) : null, units: "g" });
  const fm = new T.FlowMeter();
  console.log(JSON.stringify({ file: path, speed_rpm: r.speed_rpm, features: r.features, p_bearing: r.bearing_wear,
    condition: r.condition, velocity: r.velocity_rms_mm_s, flow_level: fm.level(x, sr) }));
}
