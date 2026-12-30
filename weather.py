import requests

API_KEY = "YOUR_ACTUAL_API_KEY"

def get_weather(city):

    url = "https://api.openweathermap.org/data/2.5/weather"

    params = {
        "q": city,
        "appid": API_KEY,
        "units": "metric"
    }

    response = requests.get(url, params=params)

    if response.status_code == 200:
        return response.json()
    else:
        print("Error:", response.json())
        return None


city = input("Enter city name: ")

weather = get_weather(city)

if weather:
    print("City:", weather["name"])
    print("Temperature:", weather["main"]["temp"], "°C")
    print("Weather:", weather["weather"][0]["description"])