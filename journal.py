# Day 3: Personal AI Chat Journal (with memory + charts)
# Features:
# - Add journal entries (stored in JSON)
# - Sentiment analysis with explanation
# - Keyword frequency
# - View recent entries
# - Trend chart (matplotlib) and CSV export
# - Rich console UI
import datetime
import json, os, re, datetime
from collections import Counter, defaultdict

# ---- Third-party libs ----
from textblob import TextBlob
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

# Optional: charts & data export
import matplotlib.pyplot as plt
import pandas as pd
import json
import os
from datetime import datetime
from textblob import TextBlob
from rich.console import Console
from rich.table import Table

console = Console()

JOURNAL_FILE = "journal.json"


# ---- NLTK setup (tokenizer + stopwords) ----
try:
    import nltk
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    try:
        nltk.download('punkt_tab', quiet=True)  # newer NLTK sometimes needs this
    except Exception:
        pass
    from nltk.corpus import stopwords
    STOP = set(stopwords.words("english"))
except Exception:
    STOP = set()  # fallback if NLTK fails; app still runs

console = Console()

DB_PATH = "journal_db.json"

# ---------- Utilities ----------
def load_db():
    if not os.path.exists(DB_PATH):
        return {"entries": []}
    with open(DB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_db(db):
    with open(DB_PATH, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2, ensure_ascii=False)

def tokenize(text: str):
    # Lowercase, remove punctuation except apostrophes inside words, split on non-letters
    text = text.lower()
    text = re.sub(r"[^a-z0-9\'\s]", " ", text)
    tokens = re.split(r"\s+", text.strip())
    tokens = [t.strip("'") for t in tokens if t]
    return tokens

def extract_keywords(text: str, top_k=10):
    tokens = tokenize(text)
    tokens = [t for t in tokens if t not in STOP and len(t) > 2 and not t.isdigit()]
    return Counter(tokens).most_common(top_k)

def label_sentiment(score: float):
    if score > 0.1:
        return "Positive", "green", "Your entry leans optimistic or encouraging."
    elif score < -0.1:
        return "Negative", "red", "Your entry expresses frustration, sadness, or concern."
    else:
        return "Neutral", "yellow", "Your entry is balanced without strong emotional charge."

def analyze_text(text: str):
    blob = TextBlob(text)
    score = float(blob.sentiment.polarity)  # [-1, 1]
    label, color, note = label_sentiment(score)

    words = tokenize(text)
    sentences = max(1, text.count(".") + text.count("!") + text.count("?"))
    word_count = len(words)
    char_count = len(text)

    # Simple readability proxy (Flesch-like approximation, not exact syllables)
    avg_words_per_sentence = word_count / max(1, sentences)
    avg_chars_per_word = (sum(len(w) for w in words) / max(1, word_count))
    readability = round(206.835 - (1.015 * avg_words_per_sentence) - (84.6 * (avg_chars_per_word / 3.0)), 2)

    keywords = extract_keywords(text, top_k=10)

    return {
        "sentiment": {"score": score, "label": label, "color": color, "note": note},
        "counts": {
            "words": word_count,
            "characters": char_count,
            "sentences": sentences,
        },
        "readability": readability,
        "keywords": keywords,
    }

def add_entry(db, text: str):
    analysis = analyze_text(text)
    entry = {
        "id": (db["entries"][-1]["id"] + 1) if db["entries"] else 1,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "text": text,
        "analysis": analysis,
    }
    db["entries"].append(entry)
    save_db(db)
    return entry

def recent_entries(db, limit=5):
    return list(reversed(db["entries"]))[:limit]

def aggregate_keywords(db, top_k=10):
    c = Counter()
    for e in db["entries"]:
        for w, cnt in e["analysis"]["keywords"]:
            c[w] += cnt
    return c.most_common(top_k)

def export_csv(db, path="entries.csv"):
    if not db["entries"]:
        return False
    rows = []
    for e in db["entries"]:
        rows.append({
            "id": e["id"],
            "timestamp": e["timestamp"],
            "sentiment_score": e["analysis"]["sentiment"]["score"],
            "sentiment_label": e["analysis"]["sentiment"]["label"],
            "word_count": e["analysis"]["counts"]["words"],
            "char_count": e["analysis"]["counts"]["characters"],
            "sentence_count": e["analysis"]["counts"]["sentences"],
            "readability": e["analysis"]["readability"],
            "text": e["text"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False, encoding="utf-8")
    return True

def plot_sentiment(db, path="sentiment_trend.png"):
    if not db["entries"]:
        return False
    # Sort by timestamp
    data = sorted(db["entries"], key=lambda e: e["timestamp"])
    xs = [e["timestamp"] for e in data]
    ys = [e["analysis"]["sentiment"]["score"] for e in data]
    plt.figure()
    plt.plot(xs, ys, marker="o")  # (no explicit colors per your constraints)
    plt.xticks(rotation=45, ha="right")
    plt.title("Sentiment Over Time")
    plt.xlabel("Timestamp")
    plt.ylabel("Sentiment Score (-1..1)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return True

# ---------- UI ----------
def print_header():
    console.rule("[bold cyan]🧠 Personal AI Chat Journal[/bold cyan]")

def menu():
    print_header()
    table = Table(show_header=False, box=None)
    table.add_row("[bold white]1[/bold white]", "Add a new journal entry")
    table.add_row("[bold white]2[/bold white]", "View recent entries")
    table.add_row("[bold white]3[/bold white]", "Analytics (keywords + stats)")
    table.add_row("[bold white]4[/bold white]", "Export CSV")
    table.add_row("[bold white]5[/bold white]", "Plot sentiment trend")
    table.add_row("[bold white]0[/bold white]", "Exit")
    console.print(table)
    choice = console.input("[bold green]Select option[/bold green]: ").strip()
    return choice

def show_entry(entry):
    s = entry["analysis"]["sentiment"]
    counts = entry["analysis"]["counts"]
    console.print(Panel.fit(
        f"[bold]{entry['timestamp']}[/bold] (id {entry['id']})\n\n{entry['text']}",
        title="[bold cyan]Entry[/bold cyan]", border_style="cyan")
    )
    console.print(f"[bold]Sentiment:[/bold] [{s['color']}]{s['label']}[/] ({s['score']:.2f}) – {s['note']}")
    console.print(f"[bold]Counts:[/bold] {counts['words']} words, {counts['characters']} chars, {counts['sentences']} sentences")
    console.print(f"[bold]Readability:[/bold] {entry['analysis']['readability']}")
    kw = ", ".join([f"{w}({c})" for w, c in entry["analysis"]["keywords"]])
    console.print(f"[bold]Keywords:[/bold] {kw if kw else '—'}")
    console.rule()

def show_analytics(db):
    print_header()
    if not db["entries"]:
        console.print("[yellow]No entries yet.[/yellow]")
        return
    # Overall keyword frequency
    top_kw = aggregate_keywords(db, top_k=10)
    t = Table(title="Top Keywords (overall)", show_lines=True)
    t.add_column("Word", style="cyan"); t.add_column("Count", style="magenta", justify="right")
    for w, c in top_kw:
        t.add_row(w, str(c))
    console.print(t)

    # Average sentiment
    scores = [e["analysis"]["sentiment"]["score"] for e in db["entries"]]
    avg = sum(scores) / len(scores)
    label, color, note = label_sentiment(avg)
    console.print(Panel.fit(
        f"[bold {color}]Average Sentiment: {label} ({avg:.2f})[/bold {color}]\n{note}",
        title="Sentiment Summary", border_style=color
    ))

    # Latest 3 entries quick peek
    console.print("[bold]Latest 3 entries:[/bold]")
    for e in recent_entries(db, limit=3):
        s = e["analysis"]["sentiment"]
        console.print(f"• {e['timestamp']}  [{s['color']}]{s['label']}[/] ({s['score']:.2f})  – {len(e['text'])} chars")

# ---- Save Entry ----
def save_entry(entry, sentiment, sentiment_score, analysis):
    date_str = datetime.now().strftime("%Y-%m-%d (%A)")
    entry_data = {
        "date": date_str,
        "entry": entry,
        "sentiment": sentiment,
        "score": sentiment_score,
        "analysis": analysis
    }

    if os.path.exists(JOURNAL_FILE):
        with open(JOURNAL_FILE, "r") as file:
            data = json.load(file)
    else:
        data = []

    data.append(entry_data)

    with open(JOURNAL_FILE, "w") as file:
        json.dump(data, file, indent=4)

# ---- Sentiment Analysis ----
def analyze_sentiment(entry):
    analysis = TextBlob(entry)
    polarity = analysis.sentiment.polarity

    if polarity > 0.1:
        return "Positive", polarity, "Your entry reflects positivity and optimism."
    elif polarity < -0.1:
        return "Negative", polarity, "Your entry reflects negativity or stress."
    else:
        return "Neutral", polarity, "Your text feels balanced without strong emotions."

# ---- Mood Recall by Date ----
def get_mood_by_date(date_str):
    if not os.path.exists(JOURNAL_FILE):
        console.print("[red]No journal entries found.[/red]")
        return

    with open(JOURNAL_FILE, "r") as file:
        data = json.load(file)

    found_entries = [entry for entry in data if entry["date"].startswith(date_str)]

    if not found_entries:
        console.print(f"[yellow]No entry found for {date_str}[/yellow]")
        return

    for entry in found_entries:
        table = Table(title=f"Mood on {entry['date']}")
        table.add_column("Field", style="cyan")
        table.add_column("Details", style="magenta")

        table.add_row("Entry", entry["entry"])
        table.add_row("Sentiment", entry["sentiment"])
        table.add_row("Score", str(round(entry["score"], 2)))
        table.add_row("Analysis", entry["analysis"])

        console.print(table)

# ---- Main ----
if __name__ == "__main__":
    console.print("[bold green]Welcome to your AI Journal![/bold green]")
    console.print("Type your journal entry below. Or type [cyan]'recall'[/cyan] to look up a past entry.\n")

    user_input = input("Your choice: ")

    if user_input.lower() == "recall":
        date_str = input("Enter date to recall (format: YYYY-MM-DD): ")
        get_mood_by_date(date_str)
    else:
        sentiment, score, analysis = analyze_sentiment(user_input)
        save_entry(user_input, sentiment, score, analysis)

        table = Table(title="Journal Entry Saved")
        table.add_column("Field", style="cyan")
        table.add_column("Details", style="magenta")

        table.add_row("Sentiment", sentiment)
        table.add_row("Score", str(round(score, 2)))
        table.add_row("Analysis", analysis)

        console.print(table)
def main():
    db = load_db()
    while True:
        choice = menu()
        if choice == "1":
            console.print("[bold]Write your entry. Finish with Enter.[/bold]")
            text = console.input("> ")
            if not text.strip():
                console.print("[yellow]Empty entry ignored.[/yellow]")
                continue
            entry = add_entry(db, text)
            console.print("[green]Saved![/green]")
            show_entry(entry)

        elif choice == "2":
            if not db["entries"]:
                console.print("[yellow]No entries yet.[/yellow]")
            else:
                for e in recent_entries(db, limit=5):
                    show_entry(e)

        elif choice == "3":
            show_analytics(db)

        elif choice == "4":
            ok = export_csv(db)
            if ok:
                console.print("[green]Exported to entries.csv[/green]")
            else:
                console.print("[yellow]Nothing to export.[/yellow]")

        elif choice == "5":
            ok = plot_sentiment(db)
            if ok:
                console.print("[green]Saved chart to sentiment_trend.png[/green]")
            else:
                console.print("[yellow]Add entries first to plot.[/yellow]")
        

        elif choice == "6":
            date = input("Enter the date to recall (YYYY-MM-DD): ").strip()
            cursor = db.cursor()
            cursor.execute(
                "SELECT entry, sentiment, timestamp FROM entries WHERE date(timestamp) = ?",
                (date,),
            )
            rows = cursor.fetchall()

            if not rows:
                console.print(f"[yellow]No entries found for {date}.[/yellow]")
            else:
                from rich.table import Table
                table = Table(title=f"Entries for {date}")
                table.add_column("Time", style="cyan")
                table.add_column("Sentiment", style="magenta")
                table.add_column("Entry", style="white", overflow="fold")

                for entry, sentiment, timestamp in rows:
                    table.add_row(timestamp, sentiment, entry)

                console.print(table)



        elif choice == "0":
            console.print("[bold cyan]Goodbye.[/bold cyan]")
            break
        else:
            console.print("[yellow]Invalid option. Try again.[/yellow]")

if __name__ == "__main__":
    main()
