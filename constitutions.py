import requests
from bs4 import BeautifulSoup
from pathlib import Path
import time

BASE_URL = "https://www.constituteproject.org/service"

OUTPUT_DIR = Path("constitutions")
OUTPUT_DIR.mkdir(exist_ok=True)

LANG = "en"  # change to 'es' or 'ar' if needed


def get_all_constitutions():
    """
    Get header data for all constitutions.
    """
    url = f"{BASE_URL}/constitutions"
    params = {
        "lang": LANG,
        "historic": "false"  # set to "true" if you want historic ones too
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    return response.json()


def get_constitution_html(cons_id):
    """
    Get full HTML for a single constitution.
    """
    url = f"{BASE_URL}/html"
    params = {
        "cons_id": cons_id,
        "lang": LANG
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    return response.json()


def html_to_text(html_content):
    """
    Convert HTML to clean plain text.
    """
    soup = BeautifulSoup(html_content, "html.parser")

    # Remove script/style tags
    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator="\n")

    # Clean excessive whitespace
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def main():
    constitutions = get_all_constitutions()

    print(f"Found {len(constitutions)} constitutions.")

    for cons in constitutions:
        cons_id = cons["id"]
        country = cons["country"]
        print(f"Downloading {cons_id}...")

        try:
            data = get_constitution_html(cons_id)
            html = data["html"]
            title = data["title"]

            text = html_to_text(html)

            file_path = OUTPUT_DIR / f"{cons_id}.txt"
            file_path.write_text(text, encoding="utf-8")

            print(f"Saved: {file_path}")

            time.sleep(0.5)  # polite rate limiting

        except Exception as e:
            print(f"Error with {cons_id}: {e}")


main()
