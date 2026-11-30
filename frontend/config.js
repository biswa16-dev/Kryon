// Runtime API configuration for Kryon split deployment:
// - Localhost / 127.0.0.1 / local Docker: uses same-origin relative "/api/v1/..." paths.
// - Firebase Hosting (*.web.app / *.firebaseapp.com): targets the Render FastAPI backend.
(function () {
  const host = (window.location && window.location.hostname) || "";
  const isLocal = host === "localhost" || host === "127.0.0.1" || host === "";
  const DEFAULT_PROD_API = "https://kryon-rag-api.onrender.com";

  window.KRYON_API_BASE = isLocal ? "" : DEFAULT_PROD_API.replace(/\/+$/, "");

  window.kryonApiUrl = function (path) {
    const normalized = path.startsWith("/") ? path : "/" + path;
    return window.KRYON_API_BASE ? `${window.KRYON_API_BASE}${normalized}` : normalized;
  };

  if (window.KRYON_API_BASE && typeof window.fetch === "function") {
    const nativeFetch = window.fetch.bind(window);
    window.fetch = function (input, init) {
      if (typeof input === "string" && input.startsWith("/api/")) {
        return nativeFetch(window.kryonApiUrl(input), init);
      }
      return nativeFetch(input, init);
    };

    // Pre-warm Render free-tier backend quietly on page load (throttled to 5 min)
    try {
      const now = Date.now();
      const lastPing = Number(sessionStorage.getItem("kryon_api_warmed_at") || "0");
      if (!lastPing || now - lastPing > 300000) {
        sessionStorage.setItem("kryon_api_warmed_at", String(now));
        nativeFetch(window.kryonApiUrl("/api/v1/health"), {
          method: "GET",
          mode: "cors",
          keepalive: true
        }).catch(() => {});
      }
    } catch (e) {}
  }
})();
