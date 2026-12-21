// A form for WAM2layers config files, drawn from the JSON schema of the Config class.
//
// The page puts the schema in window.WAM2LAYERS_SCHEMA when the documentation is built
// (see userguide/config_form.md), so the form follows the code. Help texts are the
// docstrings of the fields; "more" links to the reference on the config page. The
// checks are those of the schema (types, choices, ranges, patterns, required); checks
// that compare settings, such as the order of the dates, are left to WAM2layers.

(function () {
  const schema = window.WAM2LAYERS_SCHEMA;
  const root = document.getElementById("config-form");
  if (!schema || !root) return;

  const REFERENCE = "config.html#wam2layers.config.";
  const CLASSES = { "": "Config", raw_data: "RawDataSettings", forcing_data: "ForcingSettings" };
  const inputs = []; // {path, field, input, read}

  function resolve(field) {
    if (field.$ref) return schema.$defs[field.$ref.split("/").pop()];
    return field;
  }

  // The options of a field, without null; and whether it may be empty.
  function options(field) {
    const all = (field.anyOf || [field]).map(resolve);
    const nullable = all.some((o) => o.type === "null");
    return { all: all.filter((o) => o.type !== "null"), nullable };
  }

  // The first paragraph of the docstring, and the example in its code block.
  function help(description) {
    if (!description) return { text: "", example: "" };
    const text = description.split("\n\n")[0].replace(/`/g, "").replace(/\n/g, " ");
    const block = description.split(".. code-block:: yaml")[1] || "";
    const line = block.split("\n").map((l) => l.trim()).find((l) => l.includes(":"));
    const example = line ? line.slice(line.indexOf(":") + 1).trim().replace(/^["']|["']$/g, "") : "";
    return { text, example };
  }

  function isBox(o) {
    return o.type === "array" && o.prefixItems && o.prefixItems.length === 4;
  }

  // Read the text of an input as the value the schema wants, or throw a message.
  function parse(text, field) {
    const { all } = options(field);
    text = text.trim();
    const kinds = [];
    for (const o of all) {
      let value;
      try {
        value = convert(text, o);
      } catch (e) {
        kinds.push(e.message); // not this kind of value
        continue;
      }
      return check(value, o); // the right kind: say what is wrong with it
    }
    throw new Error(kinds.join(", or "));
  }

  function convert(text, o) {
    if (o.const !== undefined) {
      if (text === o.const) return text;
      throw new Error(`"${o.const}"`);
    }
    if (o.type === "integer" || o.type === "number") {
      if (text === "" || isNaN(Number(text))) throw new Error("a number");
      return Number(text);
    }
    if (o.type === "array") {
      let value;
      try {
        value = JSON.parse(text);
      } catch (e) {
        throw new Error("a list such as [0, 50, 10, 55]");
      }
      if (!Array.isArray(value)) throw new Error("a list");
      return value;
    }
    if (o.type === "string") {
      if (text.startsWith("[")) throw new Error("text, not a list");
      return text;
    }
    throw new Error(o.type);
  }

  function check(value, o) {
    if (o.enum && !o.enum.includes(value)) throw new Error(`one of ${o.enum.join(", ")}`);
    if (o.type === "integer" && !Number.isInteger(value)) throw new Error("a whole number");
    if (o.minimum !== undefined && value < o.minimum) throw new Error(`at least ${o.minimum}`);
    if (o.maximum !== undefined && value > o.maximum) throw new Error(`at most ${o.maximum}`);
    if (o.pattern && !new RegExp(o.pattern).test(value)) {
      throw new Error('a date such as "2021-07-15T23:00"');
    }
    if (o.format === "uri" && !/^https?:\/\//.test(value)) throw new Error("a URL");
    if (o.type === "array") {
      const items = o.prefixItems || value.map(() => o.items || {});
      if (o.minItems && value.length < o.minItems) throw new Error(`${o.minItems} values`);
      if (o.maxItems && value.length > o.maxItems) throw new Error(`${o.maxItems} values`);
      value.forEach((v, i) => {
        const item = resolve(items[i] || {});
        if (item.type && typeof v !== "number") throw new Error("numbers");
        try {
          check(v, item);
        } catch (e) {
          throw new Error(`${item.title || "each value"}: ${e.message}`);
        }
      });
    }
    return value;
  }

  function control(name, field) {
    const { all } = options(field);
    if (all.length === 1 && all[0].enum) {
      const select = document.createElement("select");
      const empty = field.default === undefined ? [""] : [];
      for (const value of [...empty, ...all[0].enum]) {
        const option = document.createElement("option");
        option.value = option.textContent = value;
        select.appendChild(option);
      }
      if (field.default !== undefined) select.value = field.default;
      return { input: select, read: () => (select.value === "" ? undefined : select.value) };
    }
    if (all.length === 1 && all[0].type === "boolean") {
      const box = document.createElement("input");
      box.type = "checkbox";
      box.checked = field.default === true;
      return { input: box, read: () => box.checked };
    }
    const text = document.createElement("input");
    text.type = "text";
    const { example } = help(field.description);
    text.placeholder = example;
    if (field.default !== undefined && field.default !== null) {
      text.value = typeof field.default === "object" ? JSON.stringify(field.default) : field.default;
    }
    return {
      input: text,
      read: () => (text.value.trim() === "" ? undefined : parse(text.value, field)),
    };
  }

  function row(container, path, name, field, required) {
    const div = document.createElement("div");
    div.className = "cf-row";
    const label = document.createElement("label");
    label.textContent = name + (required ? " *" : "");
    const { input, read } = control(name, field);
    input.id = "cf-" + [...path, name].join("-");
    label.htmlFor = input.id;
    const message = document.createElement("div");
    message.className = "cf-error";
    const info = document.createElement("div");
    info.className = "cf-help";
    const { text } = help(field.description);
    info.textContent = text + " ";
    const more = document.createElement("a");
    more.href = REFERENCE + CLASSES[path.join(".")] + "." + name;
    more.textContent = "more";
    info.appendChild(more);
    div.append(label, input, message, info);
    container.appendChild(div);
    const entry = { path, name, field, required, input, read, message };
    inputs.push(entry);
    input.addEventListener("input", update);
    input.addEventListener("change", update);
  }

  function section(container, path, model) {
    const required = new Set(model.required || []);
    for (const [name, field] of Object.entries(model.properties)) {
      const target = resolve(field);
      if (target.properties) {
        const set = document.createElement("fieldset");
        const legend = document.createElement("legend");
        legend.textContent = name;
        set.appendChild(legend);
        const about = document.createElement("div");
        about.className = "cf-help";
        about.textContent = help(target.description).text;
        set.appendChild(about);
        container.appendChild(set);
        section(set, [...path, name], target);
      } else {
        row(container, path, name, field, required.has(name));
      }
    }
  }

  // YAML of the settings that are set and differ from the default.
  function yaml(value, indent = "") {
    let out = "";
    for (const [key, v] of Object.entries(value)) {
      if (v !== null && typeof v === "object" && !Array.isArray(v)) {
        const inner = yaml(v, indent + "  ");
        if (inner) out += `${indent}${key}:\n${inner}`;
      } else {
        const text = Array.isArray(v) ? `[${v.join(", ")}]` : typeof v === "string" && /[:#{}\[\],]|^\d/.test(v) ? JSON.stringify(v) : v;
        out += `${indent}${key}: ${text}\n`;
      }
    }
    return out;
  }

  function update() {
    const settings = {};
    let problems = 0;
    for (const entry of inputs) {
      entry.message.textContent = "";
      let value;
      try {
        value = entry.read();
      } catch (e) {
        entry.message.textContent = "Should be " + e.message + ".";
        problems += 1;
        continue;
      }
      if (value === undefined) {
        if (entry.required) {
          entry.message.textContent = "Required.";
          problems += 1;
        }
        continue;
      }
      const unchanged = JSON.stringify(value) === JSON.stringify(entry.field.default);
      if (unchanged && !entry.required) continue;
      let target = settings;
      for (const key of entry.path) target = target[key] = target[key] || {};
      target[entry.name] = value;
    }
    output.textContent = yaml(settings);
    status.textContent = problems ? `${problems} setting(s) to fix.` : "This config is complete.";
    status.className = problems ? "cf-status cf-bad" : "cf-status cf-good";
  }

  const form = document.createElement("form");
  form.className = "cf-form";
  form.addEventListener("submit", (e) => e.preventDefault());
  section(form, [], schema);
  const status = document.createElement("p");
  const output = document.createElement("pre");
  output.className = "cf-output";
  const copy = document.createElement("button");
  copy.type = "button";
  copy.textContent = "Copy";
  copy.addEventListener("click", () => navigator.clipboard.writeText(output.textContent));
  const result = document.createElement("div");
  result.className = "cf-result";
  const heading = document.createElement("strong");
  heading.textContent = "config.yaml";
  result.append(heading, copy, status, output);
  root.append(form, result);
  update();
})();
