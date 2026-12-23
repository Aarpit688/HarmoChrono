// Side panel text comes from _locales through chrome.i18n, with the English in
// sidepanel.html and sidepanel.js as the fallback for plain web pages (no chrome.i18n).
// Check that every key exists, that the fallbacks match the English messages,
// and that the lookup works with and without chrome.i18n.
import assert from "node:assert/strict";
import fs from "node:fs";
import { localizePage, t } from "../../sidepanel/i18n.js";

const root = new URL("../../", import.meta.url);
const read = (path) => fs.readFileSync(new URL(path, root), "utf8");
const en = JSON.parse(read("_locales/en/messages.json"));
const html = read("sidepanel/sidepanel.html");
const js = read("sidepanel/sidepanel.js");
const decode = (text) => text.replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"');
const squash = (text) => decode(text).replace(/\s+/g, " ").trim();

// messages.json writes $NAME$ placeholders; the fallbacks write $1, $2…
function english(key) {
  const entry = en[key];
  assert.ok(entry?.message, `_locales/en/messages.json has no message "${key}"`);
  return entry.message.replace(/\$([A-Za-z0-9_]+)\$/g, (_, name) => {
    const placeholder = entry.placeholders?.[name.toLowerCase()];
    assert.ok(placeholder, `"${key}" uses $${name}$ without a placeholder`);
    return placeholder.content;
  }).replace(/\$\$/g, "$");
}

for (const [key, entry] of Object.entries(en)) {
  assert.match(key, /^[A-Za-z0-9_@]+$/, `invalid message name "${key}"`);
  assert.equal(typeof entry.description, "string", `"${key}" needs a description for translators`);
}

let checked = 0;
for (const [, tag, key, inner] of html.matchAll(/<([a-z0-9]+)\b[^>]*\bdata-i18n="([^"]+)"[^>]*>([^<]*)<\/\1>/g)) {
  assert.equal(squash(inner), english(key), `<${tag} data-i18n="${key}"> text differs from messages.json`);
  checked++;
}
assert.equal(checked, (html.match(/\bdata-i18n="/g) || []).length, "every data-i18n element must hold plain text only");

for (const attribute of ["title", "aria-label", "placeholder"]) {
  for (const [tag] of html.matchAll(new RegExp(`<[a-z0-9]+\\b[^>]*\\bdata-i18n-${attribute}="[^"]+"[^>]*>`, "g"))) {
    const key = tag.match(new RegExp(`data-i18n-${attribute}="([^"]+)"`))[1];
    const value = tag.match(new RegExp(`\\s${attribute}="([^"]*)"`));
    assert.ok(value, `data-i18n-${attribute}="${key}" is on an element without ${attribute}`);
    assert.equal(squash(value[1]), english(key), `${attribute} for "${key}" differs from messages.json`);
    checked++;
  }
}

for (const [, key, fallback] of js.matchAll(/\bt\("([^"]+)", "((?:[^"\\]|\\.)*)"/g)) {
  assert.equal(JSON.parse(`"${fallback}"`), english(key), `t("${key}") fallback differs from messages.json`);
  checked++;
}

// Without chrome.i18n (plain web page, as in the browser tests) the fallback is used.
assert.equal(globalThis.chrome, undefined);
assert.equal(t("modelTurnOn", "Turn on $1", "Voice Clean"), "Turn on Voice Clean");
assert.equal(t("badgeDownloadSize", "≈ $1 MB", 24), "≈ 24 MB");

// With chrome.i18n the browser's message wins, and an unknown key falls back.
const vi = { modelTurnOn: "Bật $1", tabClean: "Lọc", settings: "Cài đặt" };
globalThis.chrome = {
  i18n: { getMessage: (key, subs = []) => (vi[key] || "").replace("$1", subs[0]) },
};
assert.equal(t("modelTurnOn", "Turn on $1", "Voice Clean"), "Bật Voice Clean");
assert.equal(t("missingKey", "Fallback"), "Fallback");

// localizePage swaps marked text and attributes, keeping the markup's English as the fallback.
const element = (dataset, textContent = "", attrs = {}) => ({
  dataset, textContent, attrs,
  getAttribute: (name) => attrs[name] ?? null,
  setAttribute: (name, value) => { attrs[name] = value; },
});
const tab = element({ i18n: "tabClean" }, "\n  Clean\n");
const untranslated = element({ i18n: "missingKey" }, " Kept ");
const button = element({ i18nTitle: "settings", i18nAriaLabel: "missingKey" }, "", { title: "Settings", "aria-label": "Kept label" });
localizePage({
  querySelectorAll: (selector) => ({
    "[data-i18n]": [tab, untranslated],
    "[data-i18n-title]": [button],
    "[data-i18n-aria-label]": [button],
  })[selector] || [],
});
assert.equal(tab.textContent, "Lọc");
assert.equal(untranslated.textContent, "Kept");
assert.equal(button.attrs.title, "Cài đặt");
assert.equal(button.attrs["aria-label"], "Kept label");
delete globalThis.chrome;

console.log(`sidepanel i18n: ${checked} strings match _locales/en/messages.json`);
