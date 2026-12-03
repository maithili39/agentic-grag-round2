// The public link carries its access code as #code=...; it is kept for later visits and sent
// with every request. After the # it never reaches a server log.
let code = "";
try {
  const fromLink = new URLSearchParams(window.location.hash.slice(1)).get("code");
  if (fromLink) {
    localStorage.setItem("code", fromLink);
    window.history.replaceState(null, "", "#ask");
  }
  code = localStorage.getItem("code") || "";
} catch { /* storage is off: the code works for this visit only */ }

export const setCode = (value) => {
  code = value.trim();
  try { localStorage.setItem("code", code); } catch { /* as above */ }
};

export const api = (path, options = {}) =>
  fetch(path, { ...options, headers: { ...options.headers, ...(code && { "X-Access-Code": code }) } });
