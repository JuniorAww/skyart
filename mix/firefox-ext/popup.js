document.getElementById("save").addEventListener("click", () => {
    let token = document.getElementById("token").value;
    browser.storage.local.set({ api_token: token });
});
