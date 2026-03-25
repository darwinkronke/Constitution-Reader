from pathlib import Path
import re

# Directory containing your .txt files
DIRECTORY = Path("constitutions")

# Pattern: Country_Year.txt
pattern = re.compile(r"^(?P<country>.+)_(?P<year>\d{4})\.txt$")

latest_files = {}

for file in DIRECTORY.glob("*.txt"):
    match = pattern.match(file.name)
    if not match:
        continue

    country = match.group("country")
    year = int(match.group("year"))

    # Keep only the most recent year per country
    if country not in latest_files or year > latest_files[country][1]:
        latest_files[country] = (file, year)

# Extract final list of most recent files
most_recent_files = [info[0] for info in latest_files.values()]

# Print them
for file in sorted(most_recent_files):
    print(file.name)

for file in DIRECTORY.glob("*.txt"):
    if file not in most_recent_files:
        file.unlink()
