browser.runtime.onMessage.addListener(async (message) => {
  if (message.type === "found_pKey") {
    let { api_token } = await browser.storage.local.get("api_token");
    if (!api_token) {
      console.error("API token не задан");
      return;
    }

    let apiUrl = `https://graph.mapillary.com/${message.pKey}?fields=thumb_2048_url&access_token=${api_token}`;
    let resp = await fetch(apiUrl);
    let data = await resp.json();

    if (data.thumb_2048_url) {
      let filename = `${message.pKey}.jpg`;
      browser.downloads.download({
        url: data.thumb_2048_url,
        filename: filename,
        saveAs: true
      });
    }
  }
});
