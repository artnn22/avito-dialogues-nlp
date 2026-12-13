"""Combine frozen QA, rule-based candidates, and optional message embeddings."""
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from random import Random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from extractive_qa import SEED, VERTICALS, best_answers, make_windows, price_f1

DASHES = "-–—−"
DASH_TABLE = str.maketrans("–—−", "---")
MONEY_SUFFIXES = (
    "рублей", "рубля", "рубль", "тысяч", "тыс.", "тыс", "млн.", "млн",
    "руб.", "руб", "₽", "р.", "р", "к",
)


def range_number(bound):
    number = bound.casefold()
    for suffix in MONEY_SUFFIXES:
        if number.endswith(suffix):
            number = number[:-len(suffix)]
            break
    number = "".join(number.split()).replace(",", ".")
    parts = number.split(".")
    if len(parts) <= 2 and all(part.isdecimal() for part in parts):
        return Decimal(number)
    return None


def simple_upper_bound(span):
    if span.translate(DASH_TABLE).count("-") != 1:
        return None
    separator = next(i for i, char in enumerate(span) if char in DASHES)
    left, right = span[:separator].strip(), span[separator + 1:].strip()
    low, high = range_number(left), range_number(right)
    if low is not None and high is not None and low < high:
        return right
    return None


def take_upper_bound(span):
    """Keep the original upper-bound spelling from the QA span."""
    upper = simple_upper_bound(span)
    if upper is not None:
        return upper
    for i, char in enumerate(span):
        if char != ",":
            continue
        tail = span[i + 1:].casefold().split(maxsplit=1)
        if len(tail) == 2 and tail[0] == "за" and tail[1][0].isdecimal():
            upper = simple_upper_bound(span[:i])
            if upper is not None:
                return upper
    return span


def qa_calibration_rows(train_rows):
    """Recreate the subset held out by extractive_qa.run_experiment."""
    order = list(range(len(train_rows)))
    Random(SEED).shuffle(order)
    return [train_rows[i] for i in order[:max(1, len(train_rows) // 10)]]


def infer_spans(checkpoint, rows, batch_size=32):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForQuestionAnswering.from_pretrained(checkpoint).to(device)
    # Omit targets before encoding even when they are available for evaluation.
    inference_rows = [{"payload": row["payload"]} for row in rows]
    windows, _ = make_windows(tokenizer, inference_rows)
    if device == "cpu":
        old_threads = torch.get_num_threads()
        torch.set_num_threads(4)
    try:
        return best_answers(model, windows, len(rows), batch_size, device, tokenizer.pad_token_id)
    finally:
        if device == "cpu":
            torch.set_num_threads(old_threads)


def locate_span(messages, span):
    """Select the latest literal occurrence, preferring the buyer."""
    found = None
    for index, message in reversed(list(enumerate(messages))):
        text = message["text"]
        start = text.find(span)
        while start >= 0:
            end = start + len(span)
            left = text[start - 1] if start else ""
            right = text[end:end + 1]
            if not (left.isalnum() or left == "_" or right.isalnum() or right == "_"):
                if not message["side"]:
                    return index
                if found is None:
                    found = index
                break
            start = text.find(span, start + 1)
    return found


def candidate_features(rows, answers, rule_prices, threshold, embeddings=None, text_to_index=None):
    """Return one group of feature rows per chat and the candidates they describe."""
    groups = []
    empty = np.zeros(embeddings.shape[1], dtype=np.float32) if embeddings is not None else None
    for row, (raw_span, margin), rule in zip(rows, answers, rule_prices, strict=True):
        qa = take_upper_bound(raw_span)
        accepted = margin > threshold and qa != "NONE"
        margin = float(np.clip(margin, -20.0, 20.0))
        messages = json.loads(row["payload"])
        options = list(dict.fromkeys((qa, rule, "NONE")))
        features, vectors = [], []
        for candidate in options:
            none = candidate == "NONE"
            from_qa = not none and candidate == qa
            from_rules = not none and candidate == rule
            position = None if none else locate_span(messages, candidate)
            current, previous, buyer = "", "", False
            if position is not None:
                msg = messages[position]
                current, buyer = msg["text"], not msg["side"]
                previous = next(
                    (prior["text"] for prior in reversed(messages[:position]) if prior["side"] != msg["side"]),
                    "",
                )
            current_index = text_to_index.get(current) if text_to_index is not None else None
            previous_index = text_to_index.get(previous) if text_to_index is not None else None
            has_current = current_index is not None if text_to_index is not None else bool(current.strip())
            has_previous = previous_index is not None if text_to_index is not None else bool(previous.strip())
            features.append([
                none, from_qa, from_rules, from_qa and from_rules,
                from_qa and accepted, none and not accepted,
                margin if from_qa else 0.0, margin if none else 0.0,
                position is not None, buyer,
                (position + 1) / len(messages) if position is not None else 0.0,
                len(candidate) if not none else 0,
                len(messages), has_current, has_previous,
                *(none and row["vertical"] == vertical for vertical in VERTICALS),
            ])
            if embeddings is not None:
                vectors.append(np.concatenate((
                    embeddings[current_index] if current_index is not None else empty,
                    embeddings[previous_index] if previous_index is not None else empty,
                )))
        groups.append((options, np.asarray(features, dtype=np.float32), np.asarray(vectors) if vectors else None))
    return groups


def rank_prices(training, targets, validation, with_embeddings=False, return_scores=False):
    """Train a candidate classifier and select its highest score in each chat."""
    usable = [(group, target) for group, target in zip(training, targets, strict=True) if target in group[0]]
    if not usable:
        raise ValueError("No matching training candidates.")
    engineered = np.concatenate([group[1] for group, _ in usable])
    scaler = StandardScaler().fit(engineered)

    def inputs(groups):
        basic = scaler.transform(np.concatenate([group[1] for group in groups]))
        if with_embeddings:
            return np.concatenate((basic, np.concatenate([group[2] for group in groups])), axis=1)
        return basic

    labels = [candidate == target for (options, _, _), target in usable for candidate in options]
    weights = [1 / len(options) for (options, _, _), _ in usable for _ in options]
    model = LogisticRegression(C=1.0, max_iter=500)
    with threadpool_limits(limits=4):
        model.fit(inputs([group for group, _ in usable]), labels, sample_weight=weights)
        scores = model.decision_function(inputs(validation))

    predictions, grouped_scores, offset = [], [], 0
    for options, _, _ in validation:
        candidate_scores = scores[offset:offset + len(options)]
        index = int(np.argmax(candidate_scores))
        predictions.append(options[index])
        grouped_scores.append(candidate_scores)
        offset += len(options)
    if return_scores:
        return predictions, len(usable), grouped_scores
    return predictions, len(usable)


def rescue_service_price(row, group, scores, qa_span, prediction):
    """Try narrow contextual exceptions when the Services ranker chose NONE."""
    if row["vertical"] != "Services" or prediction != "NONE":
        return prediction
    options, features, _ = group
    none_score = scores[options.index("NONE")]
    messages = json.loads(row["payload"])
    seller_qa = [msg["text"].casefold() for msg in messages
                 if msg["side"] and qa_span in msg["text"]]
    qa_is_buyer = any(feature[1] and feature[9] for feature in features)
    budget_cues = ("располагаю около", "располагаю", "мой бюджет", "бюджет",
                   "бюджет до", "бюджет около", "максимум", "потолок",
                   "готов заплатить", "готова заплатить")
    for candidate, feature, score in zip(options, features, scores, strict=True):
        if candidate == "NONE" or not feature[9]:
            continue
        gap = none_score - score
        buyer_messages = [msg["text"].casefold() for msg in messages
                          if not msg["side"] and candidate in msg["text"]]
        amount = candidate.casefold()
        if gap <= 3 and any(text[:text.index(amount)].strip(" ,.:").endswith(budget_cues)
                            for text in buyer_messages):
            return candidate
        if not feature[2] or qa_span in ("NONE", candidate) or qa_is_buyer or not seller_qa:
            continue
        quoted_amount = qa_span.casefold()
        if gap <= 2 and any(text.strip(" ?.!,") == amount for text in buyer_messages):
            for text in seller_qa:
                position = text.index(quoted_amount)
                nearby = text[max(0, position - 50):position].split()
                if any(word.strip(",.!?") == "бы" for word in nearby):
                    return candidate
        if gap <= 5 and any("за " + amount in text for text in buyer_messages):
            if any("требовал" in text or "мошенн" in text for text in seller_qa):
                return candidate
    return prediction


PRICE_ACTIONS = {"предложение", "предел", "согласие"}
AMOUNT_LITERAL = re.compile(
    r"(?P<number>\d+(?:(?:[.,]|\s)\d+)*)\s*"
    r"(?P<scale>млн\.?|миллион\w*|тысяч\w*|тыс\.?|т\.?\s*р\.?|тр\.?|[кkт])?\s*"
    r"(?P<currency>₽|рубл(?:ей|я|ь)|руб\.?|р\.?|доллар\w*|\$|евро|€)?",
    re.IGNORECASE,
)
RATE = re.compile(r"^\s*(?:/\s*|за\s+|в\s+)(час\w*|сут\w*|день|месяц\w*|штуку|кг)\b", re.I)
FOREIGN_CURRENCY = re.compile(r"^\s*(?:доллар\w*\b|евро\b|[$€])", re.I)
BUDGET = re.compile(
    r"\b(?:бюджет(?:ом)?(?:\s+(?:до|около|примерно))?|располагаю(?:\s+около)?|"
    r"максимум|потолок|не\s+больше|не\s+более|не\s+дороже)\s*[:=+~ -]*$", re.I,
)
OFFER_LEFT = re.compile(
    r"\b(?:за|предлагаю|заплачу|дам|готов[аы]?(?:\s+заплатить)?|соглас(?:ен|на|ны)\s+на)\s*[:= ]*$", re.I,
)
OFFER_RIGHT = re.compile(r"^\s*(?:могу\s+(?:предложить|забрать)|заберу|куплю|отдадите|готов[аы]?)\b", re.I)
SELLER_QUOTE = re.compile(r"\b(?:цена|стоимость|стоит|итого|сделаю|отдам|могу предложить|окончательно)\b", re.I)
SELLER_EXCLUDED = re.compile(r"\b(?:бы|требовал\w*|мошенн\w*|не\s+соглас\w*|не\s+отдам|не\s+могу)\b", re.I)
NON_OFFER = re.compile(r"\b(?:уже\s+(?:наш[её]л|продан\w*|купил\w*|уехал\w*)|потратил\w*|"
                       r"предложили|раньше|обошл\w*|расход\w*|за\s+год|был[аи]?\s+куплен\w*)\b", re.I)
EXTRA_CHARGE = re.compile(r"\b(?:доставк\w*|предоплат\w*|комисси\w*|агентск\w*)\s*[:= ]*$", re.I)
NON_PRICE_UNIT = re.compile(
    r"^\s*(?:минут\w*|час\w*|день|дня|дней|утра|вечера|ночи|год\w*|кг|км|см|мм|м²|шт\w*|футбол\w*)\b", re.I,
)
SCHEDULE_VALUE = re.compile(r"\d{1,2}[.:]\d{2}")
SCHEDULE_BEFORE = re.compile(r"\b(?:с|по|до|в)\s*$", re.I)
SCHEDULE_AFTER = re.compile(r"^\s*(?:по|до|утра|вечера|был[аи]?\b)", re.I)
NEGATED_PRICE = re.compile(r"\bне\s+(?:готов[аы]?|могу|беру|возьму|отдам|куплю)\s+за\s*$", re.I)
ACCEPT = re.compile(r"\b(?:соглас(?:ен|на|ны)|договорились|по\s+рукам|беру|забираю|подходит|устраивает)\b", re.I)
SHORT_ACCEPT = re.compile(r"\s*(?:да|ок|хорошо|ладно|давайте|подходит)[\s.!]*", re.I)
PRICE_REJECT = re.compile(r"\b(?:не\s+(?:соглас\w*|подходит|устраивает|беру|буду|могу)|дорого|отказываюсь)\b", re.I)
LOGISTICS = re.compile(r"\b(?:где|когда|во\s+сколько|адрес|метро|удобно|время|доставк\w*|завтра|послезавтра)\b", re.I)
QUESTION_PRICE = re.compile(r"\b(?:за|цена|стоимость|рублей|устроит|подойд[её]т|согласны)\b|₽", re.I)


@dataclass(frozen=True)
class Offer:
    text: str
    amount: Decimal
    currency: str
    rate: str | None

    @property
    def unit(self):
        return self.currency, self.rate


def parse_offer(span, after=""):
    literal = span.strip()
    prefix_currency = literal[:1] if literal.startswith(("$", "€")) else ""
    match = AMOUNT_LITERAL.fullmatch(literal[len(prefix_currency):].strip())
    if not match:
        return None
    numeric = "".join(match["number"].split())
    if numeric.count(".") > 1 and "," not in numeric:
        chunks = numeric.split(".")
        if not all(len(chunk) == 3 for chunk in chunks[1:]):
            return None
        numeric = "".join(chunks)
    numeric = numeric.replace(",", ".")
    if numeric.count(".") > 1 or not all(part.isdecimal() for part in numeric.split(".")):
        return None

    amount = Decimal(numeric)
    scale = (match["scale"] or "").casefold()
    if scale.startswith(("млн", "миллион")):
        amount *= 1_000_000
    elif scale:
        amount *= 1_000
    currency = (match["currency"] or prefix_currency or "₽").casefold()
    currency = "USD" if currency.startswith(("доллар", "$")) else "EUR" if currency in {"€", "евро"} else "RUB"
    term = RATE.match(after)
    rate = None
    if term:
        unit = term[1].casefold()
        rate = "день" if unit.startswith(("сут", "день")) else "час" if unit.startswith("час") else "месяц" if unit.startswith("месяц") else unit
    return Offer(span, amount, currency, rate)


def turn_offers(row, tags, price_pattern, qa_span=""):
    """Use known price spans and amounts next to explicit offer or budget cues."""
    text = row["text"]
    amounts = {}
    standalone = text.strip(" .,!?:()")
    whole_range = take_upper_bound(standalone)
    if whole_range != standalone:
        offer = parse_offer(whole_range)
        if offer is not None:
            return [offer]

    starts = list(price_pattern.finditer(text))
    accepted_text = row.get("price")
    for match in starts:
        start, end = match.span()
        foreign = FOREIGN_CURRENCY.match(text[end:])
        if foreign:
            end += foreign.end()
        if start > 0 and text[start - 1] in "$€":
            start -= 1
        span = text[start:end]
        before = text[:start].rstrip()
        after = text[end:]
        # Check the clause containing the number, so unrelated later text does not veto it.
        clause_before = re.split(r"[\n;!?]|\.(?=\s)", before)[-1]
        clause_after = re.split(r"[\n;!?]|\.(?=\s)", after, maxsplit=1)[0]
        if (EXTRA_CHARGE.search(clause_before) or NON_PRICE_UNIT.match(after) or NEGATED_PRICE.search(before)
                or NON_OFFER.search(clause_before + " " + clause_after)):
            continue
        if SCHEDULE_VALUE.fullmatch(span) and (SCHEDULE_BEFORE.search(before) or SCHEDULE_AFTER.match(after)):
            continue
        direct = OFFER_LEFT.search(clause_before) or OFFER_RIGHT.match(clause_after)
        budget = not row["seller"] and BUDGET.search(clause_before)
        known = accepted_text in (match.group(), span) and PRICE_ACTIONS.intersection(tags)
        qa_offered = span == qa_span and bool(PRICE_ACTIONS.intersection(tags))
        if not (direct or budget or known or qa_offered):
            continue
        offer = parse_offer(span, after)
        if offer is not None and offer.amount > 0:
            amounts[match.start()] = offer
    return list(amounts.values())


def is_price_acceptance(text, last_seller_text, offers, quote):
    if PRICE_REJECT.search(text) or "?" in text:
        return False
    if offers and any((offer.unit, offer.amount) != (quote.unit, quote.amount) for offer in offers):
        return False
    if ACCEPT.search(text):
        return not LOGISTICS.search(text) and (bool(offers) or not LOGISTICS.search(last_seller_text))
    if not SHORT_ACCEPT.fullmatch(text) or LOGISTICS.search(last_seller_text):
        return False
    return "?" not in last_seller_text or bool(QUESTION_PRICE.search(last_seller_text))


def service_price(turns, price_pattern, qa_span=""):
    """Select an accepted seller quote, then the greatest comparable buyer offer."""
    accepted = active_quote = None
    buyer_offers = []
    last_seller_text = ""
    last_turn_was_quote = False
    for row, tags in turns:
        text = row["text"]
        offers = turn_offers(row, tags, price_pattern, qa_span)
        if row["seller"]:
            last_seller_text = text
            last_turn_was_quote = False
            if offers and not SELLER_EXCLUDED.search(text) and (
                "предложение" in tags or SELLER_QUOTE.search(text) or len(offers) == 1
                and text.strip(" .,!?:()") == offers[0].text
            ):
                new_quote = offers[-1]
                if accepted and (new_quote.unit, new_quote.amount) != (accepted.unit, accepted.amount):
                    accepted = None
                active_quote, last_turn_was_quote = new_quote, True
            elif PRICE_REJECT.search(text) or text.strip(" .,!").casefold() == "нет":
                active_quote = accepted = None
            continue

        reject = PRICE_REJECT.search(text) or (
            "отказ" in tags and last_turn_was_quote and not LOGISTICS.search(text)
        )
        if reject:
            active_quote = accepted = None
        elif active_quote and (last_turn_was_quote or ACCEPT.search(text)) and is_price_acceptance(
            text, last_seller_text, offers, active_quote
        ):
            accepted = active_quote
            # A repeated seller quote in an acceptance is not a new independent offer.
            last_turn_was_quote = False
            continue
        elif active_quote and "предложение" in tags and any(
            (offer.unit, offer.amount) != (active_quote.unit, active_quote.amount) for offer in offers
        ):
            accepted = active_quote = None

        buyer_offers.extend(offers)
        last_turn_was_quote = False

    if accepted:
        return accepted.text
    if not buyer_offers:
        return "NONE"
    current_unit = buyer_offers[-1].unit
    # max returns the first tie, so start at the latest offer.
    return max((offer for offer in reversed(buyer_offers) if offer.unit == current_unit),
               key=lambda offer: offer.amount).text


def services_price_predictions(rows, turn_rows, turn_tags, qa_answers, baseline, price_pattern):
    conversations = defaultdict(list)
    for row, tags in zip(turn_rows, turn_tags, strict=True):
        conversations[row["chat_id"]].append((row, tags))
    return [
        service_price(conversations[row["chat_id"]], price_pattern, take_upper_bound(qa_span))
        if row["vertical"] == "Services" else prediction
        for row, (qa_span, _), prediction in zip(rows, qa_answers, baseline, strict=True)
    ]


def evaluate_price_variants(rows, variants):
    """Report the common metric and the three error classes on Services."""
    summaries = {}
    for name, predictions in variants.items():
        score, by_vertical = price_f1(rows, predictions)
        missed = false = wrong = 0
        for row, prediction in zip(rows, predictions, strict=True):
            if row["vertical"] != "Services" or row["target"] == prediction:
                continue
            if prediction == "NONE":
                missed += 1
            elif row["target"] == "NONE":
                false += 1
            else:
                wrong += 1
        summaries[name] = (score, by_vertical["Services"], missed, false, wrong)
        print(f"{name}: Macro price F1 {score:.4f}, F1 Services {by_vertical['Services']:.4f}")
        print(f"  Ошибки Services: пропуски {missed}, ложные цены {false}, неверные цены {wrong}")
    return summaries


def service_misses(rows, baseline, rescues, new_prices):
    return [
        (row["chat_id"], row["target"], previous, latest)
        for row, old, previous, latest in zip(rows, baseline, rescues, new_prices, strict=True)
        if row["vertical"] == "Services" and row["target"] != "NONE" and old == "NONE"
    ]
