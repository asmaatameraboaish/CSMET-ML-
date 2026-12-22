"""Generates a labelled dataset (data/messages.csv) of Spam / Ham messages.

This is a template-based dataset so the project works offline out of the box.
For a more realistic model, replace data/messages.csv with the UCI
"SMS Spam Collection" (columns: label,text with labels 'spam' / 'ham').
"""
import csv
import itertools
import random

random.seed(42)

prizes = ["iPhone 15", "$1000 gift card", "free vacation", "brand new car", "$500 Amazon voucher",
          "free cruise", "cash prize", "PlayStation 5", "luxury watch", "laptop"]
links = ["http://bit.ly/claim-now", "www.win-prize-now.com", "http://free-gifts.biz/get", "http://secure-login-update.net",
         "www.cash-fast.info", "http://tinyurl.com/yourprize"]
money = ["500", "1000", "2500", "5000", "10000"]
pct = ["50", "70", "80", "90"]
products = ["watches", "sunglasses", "shoes", "handbags", "electronics", "supplements"]
pharma = ["pills", "meds", "weight loss tablets", "enhancement pills"]
crypto = ["Bitcoin", "Ethereum", "a new coin", "crypto"]
codes = ["WIN", "CASH", "FREE", "GIFT", "PRIZE"]
nums = ["80888", "63333", "87121", "44100"]

spam_openers = ["", "", "Congratulations! ", "URGENT: ", "WINNER! ", "Dear customer, ", "FINAL NOTICE: ",
                "ALERT: ", "Limited offer: ", "Hi there, ", "Attention: "]
spam_closers = ["", "", " Act now!", " Hurry, offer ends today!", " Reply STOP to opt out.", " Don't miss out!!!",
                " Limited time only.", " Click here now."]
spam_bodies = [
    "You have won a {prize}. Click {link} to claim now",
    "Claim your free {prize} today, just text {code} to {num}",
    "Your account has been suspended. Verify your password at {link} immediately",
    "Earn ${money} per week working from home, no experience needed. Sign up now",
    "Get {pct}% off {products}. Buy now, limited time offer",
    "You are selected for a cash prize of ${money}. Reply YES to receive your money",
    "Cheap {pharma} with no prescription needed, order online today",
    "Lowest mortgage rates guaranteed. Apply now and get approved instantly",
    "Your package could not be delivered. Pay a small fee at {link} to reschedule",
    "Hot singles in your area want to meet you. Click {link} for free",
    "Increase your followers fast, 10000 followers for just $5. Visit {link}",
    "Invest in {crypto} now and double your money in 24 hours, guaranteed returns",
    "Your bank account is locked. Confirm your details at {link} to avoid closure",
    "Free entry to win a {prize}! Text {code} to {num} now, 18+ only",
    "Make ${money} fast with this secret trick. Click {link}",
    "You have been pre-approved for a loan of ${money}. No credit check, apply today",
    "Exclusive deal: {pct}% discount on {products}. Order now while stock lasts",
    "Winner! As a valued customer you have been chosen to receive a {prize}. Call now to claim",
    "Lose 10kg in 2 weeks with these {pharma}. Order today and get a free bonus",
    "Security alert: unusual login detected. Verify your account now at {link}",
]

names = ["Sara", "Ahmed", "John", "Mona", "Omar", "Lina", "Karim", "Nour", "Youssef", "Hana"]
meals = ["lunch", "dinner", "coffee", "breakfast"]
times = ["5pm", "7pm", "noon", "9am", "3:30pm", "8pm"]
docs = ["report", "slides", "invoice", "assignment", "contract draft", "meeting notes"]
things = ["the project", "moving house", "my presentation", "the homework", "fixing my laptop", "the trip"]
groceries = ["milk", "bread", "eggs", "rice", "vegetables", "water"]
days = ["Monday", "Tuesday", "Thursday", "Friday", "Sunday", "next week"]

ham_openers = ["", "", "Hi {name}, ", "Hey {name}, ", "Hello, ", "Good morning, ", "Hey, "]
ham_closers = ["", "", " Thanks!", " Let me know.", " See you soon.", " Talk later.", " Cheers."]
ham_bodies = [
    "are we still meeting for {meal} at {time}?",
    "can you send me the {doc} before the meeting tomorrow",
    "thanks for your help with {things}, I really appreciate it",
    "don't forget to pick up {groceries} on your way home",
    "the project deadline has moved to {day}, please update your tasks",
    "happy birthday {name}! Hope you have a great day",
    "I'll be late, the traffic is terrible. Start without me",
    "attached are the notes from today's class, tell me if anything is unclear",
    "mom called, she wants us over for dinner on {day}",
    "reminder: team standup at {time} in the main room",
    "did you see the match last night? That was an amazing goal",
    "please review my pull request when you get a chance",
    "I finished the {doc}, I will upload it tonight",
    "what time does the movie start? I can pick you up at {time}",
    "I'm at the library studying, call me when you are free",
    "sorry I missed your call, I was in a meeting. Can we talk at {time}?",
    "the doctor appointment is on {day} at {time}, don't forget",
    "can we move our {meal} to {day}? I have a class",
    "I booked the table for {meal} at {time}, see you there",
    "good luck with your exam {day}, you'll do great",
]


def fill(template):
    return template.format(
        prize=random.choice(prizes), link=random.choice(links), money=random.choice(money),
        pct=random.choice(pct), products=random.choice(products), pharma=random.choice(pharma),
        crypto=random.choice(crypto), code=random.choice(codes), num=random.choice(nums),
        name=random.choice(names), meal=random.choice(meals), time=random.choice(times),
        doc=random.choice(docs), things=random.choice(things), groceries=random.choice(groceries),
        day=random.choice(days),
    )


def build(openers, bodies, closers, label, count):
    combos = list(itertools.product(openers, bodies, closers))
    random.shuffle(combos)
    seen, rows = set(), []
    for o, b, c in combos:
        text = fill(o + b + c)
        if label == "ham":  # lowercase-start bodies after an empty opener look odd; capitalise
            text = text[0].upper() + text[1:]
        if text not in seen:
            seen.add(text)
            rows.append((label, text))
        if len(rows) >= count:
            break
    return rows


rows = build(spam_openers, spam_bodies, spam_closers, "spam", 700) + \
       build(ham_openers, ham_bodies, ham_closers, "ham", 700)
random.shuffle(rows)

with open("data/messages.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["label", "text"])
    w.writerows(rows)

print(f"Wrote {len(rows)} rows to data/messages.csv")
