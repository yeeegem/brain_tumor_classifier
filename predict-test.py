import requests

url = "http://localhost:8080/predict"

with open("sample.jpg", "rb") as f:
    response = requests.post(url, files={"file": ("sample.jpg", f, "image/jpeg")})

print(response.json())
