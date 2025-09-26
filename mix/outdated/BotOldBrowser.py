@request()
def scrape_responses_task(request: AntiDetectRequests, data):
    #lat, lng = data['lat'], data['lng']
    #URL = f"https://wplace.live/?lat={lat}&lng={lng}&zoom=10.9"
    #print("=== URL:", URL)
  
    lon = -89.69405306572264
    lat = 35.063743310293034
    z = 10  # уровень зума

    n = 2 ** z
    xtile = floor((lon + 180) / 360 * n)
    ytile = floor((1 - log(tan(lat * pi/180) + 1/cos(lat * pi/180)) / pi) / 2 * n)

    print(xtile, ytile)
    
    #def after_response_handler(
    #    request_id: str,
    #    response: cdp.network.Response,
    #    event: cdp.network.ResponseReceived,
    #):
    #    url = response.url
    #    if ".png" in url and "/tiles/" in url:
    #        print('=== GOT', url)
    #        driver.responses.append(request_id)

    #driver.after_response_received(after_response_handler)
    #driver.get(URL)
    #driver.sleep(5)
    # TODO check if any image is loaded instead of sleep
    
    #collected_responses = driver.responses.collect()
    #print('=== FINAL GOT', collected_responses)
    #return collected_responses
