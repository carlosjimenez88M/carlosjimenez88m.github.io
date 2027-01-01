/* Loaded only in production when GoatCounter or Google Analytics is configured.
   These events record intent, never confirmation of signup or a sale. */
(() => {
  "use strict";
  const track = (name, details) => {
    if (navigator.doNotTrack === "1" || navigator.globalPrivacyControl === true) return;
    const page = window.location.pathname;
    if (typeof window.goatcounter?.count === "function") {
      window.goatcounter.count({ path: `${name}:${page}`, title: name, event: true });
    }
    if (typeof window.gtag === "function") {
      window.gtag("event", name, { page_path: page, ...details });
    }
  };
  document.addEventListener("click", (event) => {
    if (!(event.target instanceof Element)) return;
    const link = event.target.closest("a[href]");
    if (!link) return;
    const url = new URL(link.href, window.location.href);
    if (url.protocol === "mailto:") {
      track(window.location.pathname.endsWith("/work-with-me/") ? "consultation_contact" : "email_contact", {});
    } else if (/(^|\.)linkedin\.com$/.test(url.hostname)) {
      track("linkedin_visit", {});
    } else if (url.origin === window.location.origin && /\.(zip|md)$/.test(url.pathname)) {
      track("study_download", { resource_path: url.pathname });
    }
  });
  document.addEventListener("submit", (event) => {
    if (!(event.target instanceof HTMLFormElement)) return;
    const form = event.target;
    if (new URL(form.action, window.location.href).hostname !== "buttondown.com") return;
    if (!form.checkValidity()) return;
    track("newsletter_submit", { placement: form.classList.contains("newsletter-form") ? "footer" : "follow_page" });
  });
})();
