"use strict";
// Applies a saved light or dark theme before the page paints (loaded without defer, on purpose).
// Without a saved choice the page follows the system setting.
try {
  const saved = localStorage.getItem("rag-theme");
  if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
} catch {
  /* storage can be blocked; the system theme then applies */
}
