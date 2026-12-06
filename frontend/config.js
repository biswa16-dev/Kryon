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

  const nativeFetch = typeof window.fetch === "function" ? window.fetch.bind(window) : null;

  if (window.KRYON_API_BASE && nativeFetch) {
    window.fetch = function (input, init) {
      if (typeof input === "string" && input.startsWith("/api/")) {
        return nativeFetch(window.kryonApiUrl(input), init);
      }
      return nativeFetch(input, init);
    };
  }

  let activeWakePromise = null;
  let activeResetBtn = null;

  async function probeHealthOnce(perRequestMs) {
    if (!nativeFetch) return false;
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), perRequestMs) : null;
    try {
      const res = await nativeFetch(window.kryonApiUrl("/api/v1/health"), {
        method: "GET",
        mode: "cors",
        cache: "no-store",
        signal: controller ? controller.signal : undefined
      });
      if (!res.ok) return false;
      const ct = (res.headers && res.headers.get("content-type")) || "";
      if (!ct.toLowerCase().includes("application/json")) return false;
      const data = await res.json();
      return Boolean(data && typeof data.status === "string");
    } catch (e) {
      return false;
    } finally {
      if (timer) clearTimeout(timer);
    }
  }

  // Polls /api/v1/health via CORS until FastAPI answers with JSON (never Render's HTML splash page).
  window.kryonEnsureBackendAwake = function (options) {
    if (!window.KRYON_API_BASE) return Promise.resolve(true);
    if (activeWakePromise) return activeWakePromise;

    const opts = options || {};
    const timeoutMs = Number(opts.timeoutMs) || 90000;

    activeWakePromise = (async function () {
      const deadline = Date.now() + timeoutMs;
      let attempt = 0;

      try {
        while (Date.now() < deadline) {
          attempt += 1;
          const ok = await probeHealthOnce(15000);
          if (ok) {
            try {
              sessionStorage.setItem("kryon_api_warmed_at", String(Date.now()));
            } catch (e) {}
            return true;
          }
          const remaining = deadline - Date.now();
          if (remaining <= 0) break;
          await new Promise((resolve) => setTimeout(resolve, Math.min(attempt === 1 ? 1500 : 2000, remaining)));
        }
        return false;
      } finally {
        activeWakePromise = null;
      }
    })();

    return activeWakePromise;
  };

  window.kryonStartGoogleAuth = async function ({ mode = "login", btn = null, onError = null } = {}) {
    if (window.__kryonOAuthPending) return;
    window.__kryonOAuthPending = true;

    const span = btn ? btn.querySelector("span") : null;
    const originalText = span ? span.innerText : "";

    const resetButton = () => {
      window.__kryonOAuthPending = false;
      if (btn) {
        btn.disabled = false;
        btn.style.opacity = "";
        btn.style.cursor = "";
        if (span) span.innerText = originalText || "Continue with Google";
      }
    };
    activeResetBtn = resetButton;

    if (btn) {
      btn.disabled = true;
      btn.style.opacity = "0.7";
      btn.style.cursor = "wait";
      if (span) span.innerText = "Connecting to Google...";
    }

    const slowTimer = setTimeout(() => {
      if (window.__kryonOAuthPending && span) {
        span.innerText = "Waking server & connecting Google...";
      }
    }, 2000);

    let awake = false;
    try {
      awake = await window.kryonEnsureBackendAwake({ timeoutMs: 90000 });
    } finally {
      clearTimeout(slowTimer);
    }

    if (!awake) {
      resetButton();
      if (typeof onError === "function") {
        onError("Server is still starting up. Please click Continue with Google once more.");
      }
      return;
    }

    const origin = encodeURIComponent(window.location.origin);
    const safeMode = encodeURIComponent(mode === "signup" ? "signup" : "login");
    window.location.href = window.kryonApiUrl(`/api/v1/auth/google/login?mode=${safeMode}&origin=${origin}`);
  };

  window.addEventListener("pageshow", function () {
    if (activeResetBtn) {
      activeResetBtn();
      activeResetBtn = null;
    } else {
      window.__kryonOAuthPending = false;
    }
  });

  // Pre-warm Render free-tier backend quietly on page load (throttled to 2 min)
  if (window.KRYON_API_BASE && nativeFetch) {
    try {
      const now = Date.now();
      const lastPing = Number(sessionStorage.getItem("kryon_api_warmed_at") || "0");
      if (!lastPing || now - lastPing > 120000) {
        window.kryonEnsureBackendAwake({ timeoutMs: 75000 }).catch(() => {});
      }
    } catch (e) {}
  }
})();
