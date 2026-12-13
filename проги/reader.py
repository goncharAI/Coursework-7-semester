import json

with open("D:/Курсач/Датасет/Telegram/andromedica.json", encoding="utf-8") as f:
    data = json.load(f)

for message in data[:20]:
    print(message)