(function() {
    let params = new URLSearchParams(window.location.search);
    let pKey = params.get("pKey");
    if (pKey) {
        browser.runtime.sendMessage({ type: "found_pKey", pKey });
    }
})();
