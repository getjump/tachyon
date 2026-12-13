/* Runs before first paint (not deferred) so the macOS title-bar insets in
   app.css apply from the first frame instead of after app.js loads. */
if (/Mac/.test(navigator.platform || navigator.userAgent)) document.documentElement.classList.add("mac");
