# main.py
import csv
import json
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from google import genai
from google.genai.errors import ServerError

# =========================
# Config
# =========================
MODEL_NAME = "gemini-3-flash-preview"
INPUT_DIR = Path("constitutions")  # folder of *.txt constitutions

# Limits / pacing
ONE_REQUEST_PER_MINUTE = True
SECONDS_BETWEEN_REQUESTS = 60
MAX_REQUESTS_PER_DAY = 20

# Token budgeting (estimated)
MAX_TOKENS_PER_REQUEST = 250_000
TARGET_TOKENS_PER_REQUEST = int(MAX_TOKENS_PER_REQUEST * 0.94)  # buffer for estimator errors

# Strategy A chunking
OVERLAP_TOKENS = 3000  # overlap between chunks (tokens)

# =========================
# Token estimator
# =========================
def estimate_tokens(text: str) -> int:
    # crude but workable; keep buffers above
    return max(1, len(text) // 4)

# =========================
# Filename parsing
# =========================
COUNTRY_YEAR_RE = re.compile(r"^(?P<country>.+?)_(?P<year>\d{4})$")

def constitution_id_from_filename(path: Path) -> str:
    return path.stem  # e.g., Afghanistan_2004

def country_from_filename(path: Path) -> str:
    stem = path.stem
    m = COUNTRY_YEAR_RE.match(stem)
    if m:
        return m.group("country").replace("_", " ").strip()
    return stem.replace("_", " ").strip()

# =========================
# Variable spec
# =========================
@dataclass
class VariableSpec:
    name: str
    description: str
    decision_rule: str
    bit_labels: List[str]  # fixed order labels for the bitstring

# ---- CURRENT VARIABLE (4-bit) ----
CURRENT_VARIABLE = VariableSpec(
    name="emergency_core_rights_control",
    description=(
        "Determine whether, under a constitutionally declared emergency, the government is permitted to "
        "restrict or suspend the following rights:\n"
        "1) Right to vote\n"
        "2) Right to equality\n"
        "3) Right to privacy\n"
        "4) Right to express opinions (freedom of expression)\n\n"
        "You must assess emergency powers and derogations/suspensions. Also consider if the constitution "
        "already permits broad control of these freedoms by default."
    ),
    decision_rule=(
        "Return a 4-character bit string in this exact fixed order:\n"
        "[vote][equality][privacy][expression]\n\n"
        "For each bit:\n"
        "- 0 if that right CAN be restricted/suspended/derogated during emergency, OR is already broadly controlled by default.\n"
        "- 1 if that right CANNOT be restricted during emergency, OR emergency declaration is not constitutionally permitted.\n"
        "- If unclear, default to 0.\n\n"
        "Example: 0101 means vote restrictable, equality protected, privacy restrictable, expression protected."
    ),
    bit_labels=["vote", "equality", "privacy", "expression"],
)

# Output files (include variable name in filenames to avoid mixing runs)
OUTPUT_CSV = Path(f"results_{CURRENT_VARIABLE.name}.csv")
OUTPUT_EXPL_CSV = Path(f"results_explanations_{CURRENT_VARIABLE.name}.csv")

# =========================
# Prompt builders
# =========================
def build_full_prompt_header(variable: VariableSpec) -> str:
    labels = ", ".join(variable.bit_labels)
    return (
        "You are coding constitutions into machine-readable variables.\n\n"
        f"Variable: {variable.name}\n"
        f"{variable.description}\n\n"
        f"{variable.decision_rule}\n\n"
        f"Bit labels (order): {labels}\n\n"
        "Return ONLY valid JSON as an array of objects with EXACT keys:\n"
        "[\n"
        "  {\n"
        "    \"constitution_id\": \"Afghanistan_2004\",\n"
        "    \"country\": \"Afghanistan\",\n"
        f"    \"{variable.name}\": \"0101\",\n"
        "    \"explanation\": \"<=80 words\",\n"
        "    \"source_quote\": \"<=60 words (verbatim excerpts)\"\n"
        "  }, ...\n"
        "]\n\n"
        "Strict rules:\n"
        f"- \"{variable.name}\" MUST be exactly 4 characters, each '0' or '1', in the fixed order above.\n"
        "- No extra keys. No markdown. No commentary outside JSON.\n\n"
    )

def build_chunk_prompt_header(variable: VariableSpec) -> str:
    labels = ", ".join(variable.bit_labels)
    return (
        "You will receive ONE CHUNK of a constitution. Do NOT assume you have the full document.\n\n"
        f"Variable: {variable.name}\n"
        f"{variable.description}\n\n"
        f"{variable.decision_rule}\n\n"
        f"Bit labels (order): {labels}\n\n"
        "Return ONLY valid JSON object with EXACT keys:\n"
        "{\n"
        "  \"constitution_id\": \"Afghanistan_2004\",\n"
        "  \"country\": \"Afghanistan\",\n"
        "  \"chunk_index\": 0,\n"
        f"  \"{variable.name}\": \"-1-1\" (4 chars, each -1/0/1),\n"
        "  \"explanation\": \"<=80 words\",\n"
        "  \"source_quote\": \"<=60 words (verbatim excerpts from THIS chunk)\"\n"
        "}\n\n"
        "Chunk rules:\n"
        "- If this chunk provides NO relevant evidence for a specific bit, use -1 in that position.\n"
        "- Otherwise use 0 or 1 for that bit as defined in the decision rule.\n"
        "- The value MUST be exactly 4 characters, each either '0', '1', or '-' to represent -1.\n"
        "  Use '-' for -1 (so a chunk string looks like \"0-1-\").\n"
        "- No extra keys. JSON only.\n\n"
    )

def block_for(cons_id: str, country: str, text: str) -> str:
    return (
        f"\n=== CONSTITUTION_ID: {cons_id} ===\n"
        f"=== COUNTRY: {country} ===\n"
        f"{text}\n"
    )

# =========================
# JSON parsing helpers
# =========================
def parse_json_array(text: str) -> List[dict]:
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    m = re.search(r"\[.*]", text, flags=re.DOTALL)
    if not m:
        raise ValueError("Model did not return a JSON array.")
    data = json.loads(m.group(0))
    if not isinstance(data, list):
        raise ValueError("Parsed JSON is not a list.")
    return data

def parse_json_object(text: str) -> dict:
    text = text.strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*}", text, flags=re.DOTALL)
    if not m:
        raise ValueError("Model did not return a JSON object.")
    data = json.loads(m.group(0))
    if not isinstance(data, dict):
        raise ValueError("Parsed JSON is not an object.")
    return data

# =========================
# CSV helpers
# =========================
def ensure_headers(variable: VariableSpec) -> None:
    if not OUTPUT_CSV.exists():
        with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["constitution_id", "country", variable.name])

    if not OUTPUT_EXPL_CSV.exists():
        with OUTPUT_EXPL_CSV.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                ["constitution_id", "country", variable.name, "explanation", "source_quote"]
            )

def load_processed_ids() -> set:
    processed = set()
    if OUTPUT_CSV.exists():
        with OUTPUT_CSV.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if not header:
                return processed
            if "constitution_id" not in header:
                return processed
            idx = header.index("constitution_id")
            for row in reader:
                if len(row) > idx and row[idx]:
                    processed.add(row[idx])
    return processed

# =========================
# Request retry + pacing
# =========================
def call_with_retry(client, prompt: str, max_retries: int = 8):
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(model=MODEL_NAME, contents=[prompt])
        except ServerError as e:
            # 503 "high demand" is common; backoff + jitter
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                sleep_time = min(60, (2 ** attempt) + random.uniform(0, 1))
                print(f"503/UNAVAILABLE. Sleeping {sleep_time:.2f}s...")
                time.sleep(sleep_time)
            else:
                raise
    raise RuntimeError("Max retries exceeded due to repeated server errors.")

def enforce_one_request_per_minute(last_request_ts: Optional[float]) -> float:
    now = time.time()
    if ONE_REQUEST_PER_MINUTE and last_request_ts is not None:
        elapsed = now - last_request_ts
        if elapsed < SECONDS_BETWEEN_REQUESTS:
            time.sleep(SECONDS_BETWEEN_REQUESTS - elapsed)
    return time.time()

# =========================
# Strategy A chunking with overlap
# =========================
def hard_split_by_token_budget(
    text: str,
    token_budget: int,
    overlap_tokens: int = OVERLAP_TOKENS
) -> List[str]:
    """
    Naive fixed-size window splitting with overlap.
    Uses 4 chars/token approximation.
    """
    chars_per_token = 4
    chunk_chars = max(1, token_budget * chars_per_token)
    overlap_chars = max(0, overlap_tokens * chars_per_token)

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_chars, n)
        chunks.append(text[start:end])
        if end >= n:
            break
        start = max(0, end - overlap_chars)

    return chunks

def validate_full_bits(bits: str) -> str:
    bits = (bits or "").strip()
    if len(bits) != 4 or any(c not in ("0", "1") for c in bits):
        return "0000"
    return bits

def validate_chunk_bits(bits: str) -> str:
    """
    Chunk returns 4 chars, each in {'0','1','-'} where '-' means unknown (-1).
    """
    bits = (bits or "").strip()
    if len(bits) != 4 or any(c not in ("0", "1", "-") for c in bits):
        return "----"
    return bits

def aggregate_chunk_bits(outputs: List[dict], var_name: str) -> Tuple[str, str, str]:
    """
    Aggregate chunk bitstrings into final 4-bit string.

    Rule per bit:
      - If ANY chunk has '1' => final '1'
      - Else if ANY chunk has '0' => final '0'
      - Else (all '-') => final '0' (default to 0 if unclear)
    """
    final = ["0", "0", "0", "0"]  # default-to-0 for unclear

    # Keep one explanation/quote: prefer one that supports a '1', else one that supports a '0'
    best_expl = ""
    best_quote = ""

    for i in range(4):
        saw0 = False
        saw1 = False
        expl1 = quote1 = ""
        expl0 = quote0 = ""

        for o in outputs:
            b = validate_chunk_bits(str(o.get(var_name, "----")))
            if b[i] == "1":
                saw1 = True
                if not expl1:
                    expl1 = str(o.get("explanation", "")).strip()
                    quote1 = str(o.get("source_quote", "")).strip()
            elif b[i] == "0":
                saw0 = True
                if not expl0:
                    expl0 = str(o.get("explanation", "")).strip()
                    quote0 = str(o.get("source_quote", "")).strip()

        if saw1:
            final[i] = "1"
            if not best_expl and expl1:
                best_expl, best_quote = expl1, quote1
        elif saw0:
            final[i] = "0"
            if not best_expl and expl0:
                best_expl, best_quote = expl0, quote0
        else:
            final[i] = "0"

    if not best_expl:
        best_expl = "Aggregated across chunks; defaulted unclear bits to 0."
    return ("".join(final), best_expl, best_quote)

def process_large_constitution_strategy_a(
    client,
    variable: VariableSpec,
    cons_id: str,
    country: str,
    full_text: str,
    per_request_token_budget: int,
    last_request_ts: Optional[float],
    requests_left_today: int,
) -> Tuple[str, str, str, int, Optional[float]]:
    """
    Splits one constitution into overlapping fixed-size chunks.
    Each chunk is processed in a separate request (1 request/min enforced).
    Returns:
      (final_bits, explanation, quote, requests_used, last_request_ts)
    """
    chunk_header = build_chunk_prompt_header(variable)
    header_tokens = estimate_tokens(chunk_header)

    # leave room for wrapper tags; chunk_budget is what goes into the prompt after chunk_header
    chunk_token_budget = max(10_000, per_request_token_budget - header_tokens - 4_000)
    chunks = hard_split_by_token_budget(full_text, chunk_token_budget, overlap_tokens=OVERLAP_TOKENS)

    outputs: List[dict] = []
    used_requests = 0

    for idx, chunk in enumerate(chunks):
        if used_requests >= requests_left_today:
            break

        last_request_ts = enforce_one_request_per_minute(last_request_ts)

        prompt = (
            chunk_header
            + f"\nCONSTITUTION_ID: {cons_id}\nCOUNTRY: {country}\nCHUNK_INDEX: {idx}\n\n"
            + chunk
        )

        resp = call_with_retry(client, prompt)
        obj = parse_json_object(resp.text)

        var = variable.name
        obj[var] = validate_chunk_bits(str(obj.get(var, "----")))
        obj["constitution_id"] = cons_id
        obj["country"] = country
        obj["chunk_index"] = idx

        outputs.append(obj)
        used_requests += 1

    final_bits, explanation, quote = aggregate_chunk_bits(outputs, variable.name)
    final_bits = validate_full_bits(final_bits)
    return final_bits, explanation, quote, used_requests, last_request_ts

# =========================
# Packing (count-max then utilization-improve)
# =========================
def build_one_prompt_batch_better(
    items: List[Tuple[str, str, str, int]],
    token_budget: int,
    full_prompt_header: str
) -> Tuple[List[Tuple[str, str, str, int]], int]:
    """
    items is modified by caller afterwards; this function only selects a batch.
    Objective: maximize number of constitutions in the request, then maximize utilization.
    Heuristic:
      1) smallest-first to maximize count
      2) swap-in larger items where possible without reducing count
    """
    header_tokens = estimate_tokens(full_prompt_header)
    budget = token_budget

    # Step 1: max count via smallest-first
    items_sorted = sorted(items, key=lambda x: x[3])  # small->large
    selected: List[Tuple[str, str, str, int]] = []
    used = header_tokens

    remaining: List[Tuple[str, str, str, int]] = []
    for it in items_sorted:
        bt = it[3]
        if used + bt <= budget:
            selected.append(it)
            used += bt
        else:
            remaining.append(it)

    if not selected and items_sorted:
        # take the smallest alone if nothing fits (rare)
        it = items_sorted[0]
        return [it], header_tokens + it[3]

    # Step 2: utilization improvement via best-fit swaps (single-item swap)
    selected.sort(key=lambda x: x[3])                # small->large
    remaining.sort(key=lambda x: x[3], reverse=True) # large->small

    def try_swap_in(candidate) -> bool:
        nonlocal used, selected
        cand_tokens = candidate[3]
        slack = budget - used
        needed_out = cand_tokens - slack  # outgoing must be >= needed_out to keep under budget

        if needed_out <= 0:
            # candidate fits in slack; swap only if bigger than smallest
            if cand_tokens > selected[0][3]:
                used = used - selected[0][3] + cand_tokens
                selected[0] = candidate
                selected.sort(key=lambda x: x[3])
                return True
            return False

        # Find smallest outgoing that frees enough tokens
        for i, out in enumerate(selected):
            if out[3] >= needed_out and cand_tokens > out[3]:
                used = used - out[3] + cand_tokens
                selected[i] = candidate
                selected.sort(key=lambda x: x[3])
                return True
        return False

    improved = True
    while improved:
        improved = False
        for cand in list(remaining):
            if try_swap_in(cand):
                remaining.remove(cand)
                improved = True

    return selected, used

# =========================
# Main
# =========================
def main():
    ensure_headers(CURRENT_VARIABLE)

    client = genai.Client()
    processed_ids = load_processed_ids()

    full_header = build_full_prompt_header(CURRENT_VARIABLE)
    header_tokens = estimate_tokens(full_header)

    # Load unprocessed constitutions
    files = sorted(INPUT_DIR.glob("*.txt"))
    all_items: List[Tuple[str, str, str, int, int]] = []
    # (cons_id, country, text, block_tokens, total_if_alone)

    for fp in files:
        cons_id = constitution_id_from_filename(fp)
        if cons_id in processed_ids:
            continue

        country = country_from_filename(fp)
        text = fp.read_text(encoding="utf-8", errors="replace")
        bt = estimate_tokens(block_for(cons_id, country, text))
        total_if_alone = header_tokens + bt
        all_items.append((cons_id, country, text, bt, total_if_alone))

    # Sort to help packing (small first for max-count)
    all_items.sort(key=lambda x: x[3])

    print(f"Unprocessed constitutions: {len(all_items)}")
    if not all_items:
        print("Nothing to do.")
        return

    requests_made_today = 0
    last_request_ts: Optional[float] = None

    while all_items and requests_made_today < MAX_REQUESTS_PER_DAY:
        # If the smallest item is too large to fit in one request even alone, use Strategy A chunking
        cons_id0, country0, text0, bt0, total0 = all_items[0]
        if total0 > TARGET_TOKENS_PER_REQUEST:
            print(f"Oversize constitution: {cons_id0} (est tokens alone ~{total0}). Using Strategy A chunking.")
            requests_left = MAX_REQUESTS_PER_DAY - requests_made_today

            final_bits, expl, quote, used_reqs, last_request_ts = process_large_constitution_strategy_a(
                client=client,
                variable=CURRENT_VARIABLE,
                cons_id=cons_id0,
                country=country0,
                full_text=text0,
                per_request_token_budget=TARGET_TOKENS_PER_REQUEST,
                last_request_ts=last_request_ts,
                requests_left_today=requests_left,
            )

            # write rows
            with OUTPUT_CSV.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([cons_id0, country0, final_bits])

            with OUTPUT_EXPL_CSV.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([cons_id0, country0, final_bits, expl, quote])

            requests_made_today += used_reqs
            print(f"Saved {cons_id0}: {final_bits} (used {used_reqs} request(s))")

            all_items.pop(0)
            continue

        # Pack as many as possible into one request (maximize count, then fill)
        packable = [(a, b, c, d) for (a, b, c, d, _) in all_items]
        batch, used_tokens = build_one_prompt_batch_better(packable, TARGET_TOKENS_PER_REQUEST, full_header)

        if not batch:
            # fallback: take smallest
            batch = [packable[0]]
            used_tokens = header_tokens + batch[0][3]

        # Remove selected ids from queue
        selected_ids = {it[0] for it in batch}
        all_items = [it for it in all_items if it[0] not in selected_ids]

        # Build request prompt
        prompt = full_header
        for cons_id, country, text, _ in batch:
            prompt += block_for(cons_id, country, text)

        # Enforce 1 request/minute
        last_request_ts = enforce_one_request_per_minute(last_request_ts)

        print(
            f"Request {requests_made_today + 1}/{MAX_REQUESTS_PER_DAY}: "
            f"{len(batch)} constitutions, est tokens ~{used_tokens}"
        )

        response = call_with_retry(client, prompt)
        data = parse_json_array(response.text)

        # Index by constitution_id for stable writing
        var = CURRENT_VARIABLE.name
        by_id: Dict[str, Tuple[str, str, str]] = {}
        # cons_id -> (country, bits, explanation, quote) packed later

        for obj in data:
            if not isinstance(obj, dict):
                continue
            cid = str(obj.get("constitution_id", "")).strip()
            ctry = str(obj.get("country", "")).strip()
            bits = validate_full_bits(str(obj.get(var, "")).strip())
            expl = str(obj.get("explanation", "")).strip()
            quote = str(obj.get("source_quote", "")).strip()
            if cid:
                by_id[cid] = (ctry, bits, expl, quote)

        # Write rows for the batch in sent order (default if missing)
        with OUTPUT_CSV.open("a", newline="", encoding="utf-8") as f_res, \
             OUTPUT_EXPL_CSV.open("a", newline="", encoding="utf-8") as f_expl:
            w_res = csv.writer(f_res)
            w_expl = csv.writer(f_expl)

            for cons_id, country_sent, _, _ in batch:
                if cons_id in by_id:
                    ctry, bits, expl, quote = by_id[cons_id]
                    country = ctry or country_sent
                else:
                    country = country_sent
                    bits = "0000"
                    expl = "Model did not return an entry; defaulted to 0000."
                    quote = ""

                w_res.writerow([cons_id, country, bits])
                w_expl.writerow([cons_id, country, bits, expl, quote])

        requests_made_today += 1
        print(f"Saved {len(batch)} rows. Requests today: {requests_made_today}")

    if all_items:
        print(f"Stopped due to daily cap. Remaining constitutions: {len(all_items)}")
    else:
        print("All done.")

if __name__ == "__main__":
    main()