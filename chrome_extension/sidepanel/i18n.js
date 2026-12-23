/**
 * Side panel text lookup through `chrome.i18n`.
 *
 * Every string has an English fallback next to it (the text in sidepanel.html,
 * or the second argument of `t()`), so the panel still reads correctly when it is
 * opened as a plain web page, where `chrome.i18n` does not exist. The browser
 * tests open it that way.
 */

const ATTRIBUTES = [
  ["i18nTitle", "title"],
  ["i18nAriaLabel", "aria-label"],
  ["i18nPlaceholder", "placeholder"],
];

function fillPlaceholders(text, substitutions) {
  return text.replace(/\$([1-9])/g, (match, n) => {
    const value = substitutions[Number(n) - 1];
    return value === undefined ? match : String(value);
  });
}

/**
 * Returns the message for `key` in the browser's language, or `fallback` when
 * there is no `chrome.i18n` or no message. `$1`, `$2`… in the fallback are
 * replaced by the substitutions, the same way messages.json placeholders are.
 */
export function t(key, fallback, ...substitutions) {
  const subs = substitutions.map(String);
  let message = "";
  try {
    message = globalThis.chrome?.i18n?.getMessage?.(key, subs) || "";
  } catch (_) {
    message = "";
  }
  return message || fillPlaceholders(fallback, subs);
}

/**
 * Replaces the text of every element marked with `data-i18n`, and the attributes
 * marked with `data-i18n-title`, `data-i18n-aria-label` and `data-i18n-placeholder`.
 * The English already in the markup is kept as the fallback.
 */
export function localizePage(root = document) {
  for (const el of root.querySelectorAll("[data-i18n]")) {
    el.textContent = t(el.dataset.i18n, el.textContent.trim());
  }
  for (const [dataKey, attribute] of ATTRIBUTES) {
    const selector = `[data-${dataKey.replace(/[A-Z]/g, (c) => "-" + c.toLowerCase())}]`;
    for (const el of root.querySelectorAll(selector)) {
      el.setAttribute(attribute, t(el.dataset[dataKey], el.getAttribute(attribute) || ""));
    }
  }
}
