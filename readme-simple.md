# Trading AI — Explained Simply

Hey! This document explains everything in plain English — no trading experience or
computer science knowledge needed. If you're a developer friend who just wants to
understand what this thing does, you're in the right place.

---

## What Is This Project?

Imagine you have a robot that watches the stock market 24/7. Its job is to spot
good moments to buy and sell — and then do it automatically. It's like having a
friend who sits in front of a computer all day, staring at charts, and making
decisions... except this friend is a program, never sleeps, and doesn't get
emotional.

**But here's the key thing:** right now it trades with **fake money** (called
"paper trading"). It's practising. We want to see if it's good enough before
letting it use real money.

---

## What Does It Actually Do?

Every time the market publishes new price data (every hour for example), the
robot does this:

1. **Look at the numbers** — price, volume, patterns
2. **Think about it** — run the AI model
3. **Decide** — should we buy? should we sell? should we wait?
4. **If it buys:**
   - Write down why it bought and at what price
   - Set a safety limit (stop loss: "if price drops X%, sell immediately")
   - Set a profit target (take profit: "if price rises Y%, sell and take profits")
5. **If it already owns something:**
   - Check if we should sell (hit profit target? hit stop loss? market closed?)
6. **Log everything** — every decision, every trade, every reason

It also **retrains itself** every Sunday at 2 AM, looking at the last 3 months
of data to see if it can make better decisions.

---

## Key Concepts Explained

### "Paper Trading" vs "Real Trading"

Think of it like a flight simulator:
- **Paper trading** = flying in a simulator. You make decisions, but no real
  plane or passengers are at risk. You're practising.
- **Real trading** = flying a real plane. Actual money is on the line.

We're in the simulator phase. The robot trades with fake money, and we watch
how it performs. If it does well for months, we might let it try with real
money later.

### "The AI Model"

The AI is not magic. It's more like a very simple pattern-matcher:

- You show it thousands of past examples: "Here's what the market looked like
  before prices went up" and "Here's what it looked like before prices went down"
- It learns patterns: "Oh, when RSI is low AND MACD crosses, prices often go up"
- Then when new data comes in, it says: "Based on what I've seen before, I'm
  78% confident prices will rise in the next 24 hours"

That's it. It's just a clever pattern-matcher trained on history.

### "Stop Loss" and "Take Profit"

These are safety nets:
- **Stop Loss**: "If the price drops 3% below what I paid, sell immediately."
  This prevents small losses from becoming big ones.
- **Take Profit**: "If the price rises 6% above what I paid, sell and lock in
  profits." This makes sure we don't get greedy and lose gains.

Together they enforce a 1:2 risk/reward ratio — we risk $1 to try to make $2.

### "Training" (or "Retraining")

When the robot "trains", it does homework:
1. Look at the last 90 days of price history
2. Find patterns that predicted price rises
3. Update its internal rules based on those patterns
4. Test the new rules against history to see if they're better
5. If the new rules are clearly better, use them going forward

This happens automatically every Sunday at 2 AM (middle of the night, nobody
cares). You can also trigger it manually with `python main.py --retrain`.

---

## What You'll See on Screen

When the robot is running, you'll see messages like this in your terminal:

```
═══════════════════════════════════════════════════
  ENTRY SIGNAL — AAPL — 2024-01-15 10:30:00 UTC
═══════════════════════════════════════════════════
  Probability: 78.0%
  Entry Price: $185.50
  Quantity:    539 shares
  Invested:    $90,000
  Stop Loss:   $180.05 (if price drops 3%)
  Take Profit: $196.65 (if price rises 6%)
  Risk/Reward: 1:2.0
  Reason:      RSI oversold (32.5), MACD bullish (+0.45)
═══════════════════════════════════════════════════
```

This tells you:
- **What** it bought (AAPL = Apple stock)
- **Why** it bought (RSI oversold + MACD bullish — technical patterns)
- **How confident** it is (78%)
- **How much** fake money it used ($90,000)
- **When it will sell** (if it drops 3% or rises 6%)

And when it sells:

```
═══════════════════════════════════════════════════
  EXIT SIGNAL — AAPL — 2024-01-16 16:00:00 UTC
═══════════════════════════════════════════════════
  Exit Price:  $196.65
  Entry Price: $185.50
  Quantity:    539 shares
  PnL:         +$6,010 (+6.00%)
  Reason:      take_profit
═══════════════════════════════════════════════════
  Status:      PROFIT
  Cash:        $106,010
  Equity:      $106,010
═══════════════════════════════════════════════════
```

---

## Risk Management (The Safety Rules)

The robot has strict safety rules — it won't just gamble:

| Rule | What It Means |
|------|---------------|
| **10% Max Drawdown** | If the fake account loses 10% of its highest value, trading stops |
| **3% Stop Loss** | Every trade has a hard limit: sell if it drops 3% |
| **6% Take Profit** | Every trade has a profit target: sell if it rises 6% |
| **5 Consecutive Losses** | If 5 trades in a row lose money, pause for 60 minutes |
| **15% Emergency Stop** | Absolute emergency: if total losses hit 15%, everything stops |
| **2% Risk Per Trade** | Never risk more than 2% of the account on a single trade |

Think of it like a car with multiple safety systems. If one fails, another
catches it.

---

## What You Can Do With This

### 1. Run a Test (Synthetic Data)
```bash
python main.py
```
This uses fake, computer-generated data. It's useful to check if the code
works. The results are meaningless for real trading — it's just a smoke test.

### 2. Test With Real Crypto Data
```bash
python main.py --source binance --symbol BTCUSDT
```
This downloads real Bitcoin price history from Binance (free, no account
needed) and tests the strategy against it. You'll see how it would have
performed historically.

### 3. Paper Trade Crypto (Continuous)
```bash
python main.py --paper --source binance --symbol BTCUSDT
```
This runs continuously. The robot watches Bitcoin prices every 5 minutes
(during market-like hours), makes predictions, and executes paper trades.
No API keys needed. Let it run for days or weeks.

### 4. Paper Trade US Stocks (No Account Needed)
```bash
python main.py --paper --source yahoo --symbol AAPL
```
Uses Yahoo Finance — **no account, no API key, no sign-up.** Just works.
Apple stock data straight out of the box.

### 5. Paper Trade US Stocks (With Alpaca)
```bash
export ALPACA_API_KEY="your_key_here"
export ALPACA_SECRET_KEY="your_secret_here"
python main.py --paper --symbol AAPL
```
Same but uses Alpaca. You need a free account, but Alpaca gives you a proper
paper trading dashboard where you can see your positions and history online.

### 5. Force the Robot to Retrain
```bash
python main.py --retrain
```
This makes the robot redo its homework immediately (instead of waiting for
Sunday).

### 6. See How Accurate Its Predictions Are
```bash
python main.py --stats
```
Shows how many predictions it made, how many were correct, and the average
return.

---

## What Does It Need From You?

| Thing | Required? | Where to Get It |
|-------|-----------|-----------------|
| Python 3.11+ | ✅ Yes | https://python.org |
| Binance (crypto) | 🙅 No account needed | Works out of the box |
| Alpaca (stocks) | ⚠️ Only if trading stocks | Free at https://alpaca.markets |
| A computer to run 24/7 | ⚠️ For paper trading | Your laptop works (as long as it stays on) |

### Setting Up Alpaca for Stocks (Optional — Only If You Want a Dashboard)

> **Shortcut:** If you just want to test the robot, use `--source yahoo` instead
> of Alpaca — no sign-up needed, works immediately. Only bother with Alpaca if
> you want a web dashboard to see your paper trading history visually.

Alpaca is 100% free. You don't need to deposit any money. It gives you a
**paper trading account** with $100,000 of fake money and a web dashboard.

**⚠️ Important:** Do NOT sign up for "Connect Your App" or "OAuth" — that's for
letting other people use your app, not for trading yourself. You want a plain
**trading account**, same as a normal person opening a brokerage account.

**Step 1 — Go directly to the sign-up page**
- Open this link: https://app.alpaca.markets/signup
- (Or go to https://alpaca.markets → click "Get Started" → pick the option
  that says "Stock trading for individuals")
- This is a standard brokerage account sign-up. It asks for your name, address,
  etc. — that's normal even for paper trading.

**Step 2 — Sign up and verify your email**
- Fill in the form and submit
- Check your email for a confirmation link and click it

**Step 3 — Log into your dashboard**
- Go to https://app.alpaca.markets and log in
- You'll see your account dashboard

**Step 4 — Find your API keys**
- On the left sidebar, look for **"API Keys"**
  (if you don't see it, click your profile icon / settings)
- Click **"Generate New Key"**
- A popup shows two values:

  ```
  API Key ID:     AK12345ABCDEFG...
  Secret Key:     abcDEF123456789...
  ```

- **Copy both of them right now.** The Secret Key is shown only once — if you
  close the popup, you'll have to delete that key and generate a new one.

**Step 6 — Set the keys on your computer**
- Open your terminal (Command Prompt on Windows, Terminal on Mac/Linux)
- Type these two lines (replacing the values with your actual keys):

```bash
export ALPACA_API_KEY="AK12345ABCDEFG..."
export ALPACA_SECRET_KEY="abcDEF123456789..."
```

> **Important:** Every time you close and reopen your terminal, you need to type
> these export commands again. To avoid that, you can add them to your
> `~/.bashrc` or `~/.zshrc` file (ask your developer friend for help).

**Step 7 — Save the keys in a .env file (so you don't have to type them every time)**
- In the project folder, find the file called `.env.example`
- **Duplicate it** and rename the copy to `.env` (just `.env`, no other name)
- Open `.env` in a text editor and paste your keys:

```
ALPACA_API_KEY=AK12345ABCDEFG...
ALPACA_SECRET_KEY=abcDEF123456789...
```

- Save the file. The robot will read it automatically whenever you run it.

> The `.env` file is listed in `.gitignore` so your keys will NEVER be
> committed to the code repository by accident.

**Step 8 — Run the robot**
- Open a terminal and run:
```bash
python main.py --paper --symbol AAPL
```
- The robot reads the keys from `.env`, connects to Alpaca, and starts trading
  Apple stock with fake money

**That's it!** For crypto (Bitcoin, Ethereum, etc.), you don't need any of
this — just use `--source binance` and it works immediately.

---

## Installation (One-Time Setup)

Open your terminal and run:

```bash
# Step 1: Go to the project folder
cd AlgoTrading

# Step 2: Install everything
pip install -e ".[dev]"

# Step 3: Run a quick test to make sure it works
pytest -q

# Step 4: Done! Try it out
python main.py
```

> If `pip` doesn't work, try `pip3` instead. Make sure you have Python 3.11+
> installed (check with `python --version`).

---

## How to Keep It Running

If you want the robot to run continuously (for paper trading):

**On your laptop:**
```bash
python main.py --paper --source binance --symbol BTCUSDT
```
Just keep the terminal window open. Close it to stop.

**To run in the background (Linux/Mac):**
```bash
nohup python main.py --paper --source binance --symbol BTCUSDT > output.log 2>&1 &
```
This keeps running even after you close the terminal. To stop it later:
```bash
kill %1
```

---

## The Files and Folders (What's What)

| File/Folder | What It Is |
|-------------|------------|
| `main.py` | The start button — run this |
| `configs/` | Settings files (tells the robot what to trade) |
| `execution/paper_trader.py` | The fake trading engine |
| `execution/risk_manager.py` | The safety rules |
| `execution/paper_runner.py` | The main loop that keeps everything going |
| `data/scheduler.py` | Fetches new prices every few minutes |
| `data/prediction_tracker.py` | Remembers every prediction and what actually happened |
| `models/current_model.txt` | The AI's brain (the trained model) |
| `models/` | Saved AI models (keeps history of each week's retrain) |
| `logs/` | All the messages and trade records |
| `experiments/` | Test results when you run backtests |

---

## What It's NOT Good At (Limitations)

This is important to understand — the robot is not magic:

- **It only looks at prices and technical patterns.** It doesn't read news,
  doesn't check Twitter, doesn't know about company earnings or politics.
- **It only buys.** It never shorts (betting on prices going down).
- **It only trades one thing at a time.** It won't manage a whole portfolio.
- **The model is simple.** It's not using fancy deep learning or AI. Just a
  solid, proven algorithm (LightGBM) that's good at spotting patterns.
- **It needs real data to be useful.** The synthetic (fake) data is just for
  testing the code — the results mean nothing.

---

## How We Could Make It Smarter (Future Plans)

There's a file called `docs/ENHANCEMENTS.md` that lists ideas for later:

1. **Read the news** — use FinBERT (an AI that understands financial news)
   to check whether news is positive or negative about a stock
2. **Check social media** — see what Reddit and Twitter are saying about a stock
3. **Track our own mistakes** — learn from past trades that went wrong
4. **Use multiple AI models** — combine different types of AI and take a vote
5. **Track everything with MLflow** — keep a detailed history of every model
   version so we can compare "was last week's model better?"

But right now, we start simple and add features one at a time, checking if
each one actually helps.

---

## Questions?

If something doesn't make sense, just ask! This project is meant to be
understood by everyone, not just traders or programmers.
