"""Candidate prices from the dialogue rules and the context classifier."""

import csv
import json
import re
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from threadpoolctl import threadpool_limits


# Число с разделителями тысяч и необязательной дробной частью.
thousands = r"\d{1,3}(?:[ .,\u00a0\u202f]\d{3})+"
price_number = rf"(?:{thousands}|\d+)(?:[.,]\d+)?"

# Обозначение валюты или разряда после числа, например ₽, руб, к, тыс.
price_suffix = (
    r"₽|рубл(?:ей|я|ь)|руб|р|тысяч(?:а|и)?|тыс|"
    r"т\.?[ \u00a0\u202f]*р|млн|миллион(?:а|ов)?|[ктk]"
)
price_pattern = re.compile(
    rf"(?<![\w+])(?<!\d[.:/,-])(?P<number>{price_number})"
    rf"(?P<suffix>[ \u00a0\u202f]*(?:{price_suffix}))?(?!\w|[.:/,-]\d)",
    re.IGNORECASE,
)

offer_before = re.compile(
    r"\b(?:за|до|по|только|максимум|бюджет|дам|заплачу|возьму|заберу|"
    r"куплю|предлагаю|могу|готов[аы]?|готов[аы]? заплатить)\s*[:=–—-]?\s*$",
    re.IGNORECASE,
)
offer_after = re.compile(
    r"^(?:дам|заплачу|возьму|заберу|куплю|предлагаю|устроит|подойд[её]т)\b",
    re.IGNORECASE,
)
delivery_or_deposit = re.compile(
    r"\b(?:доставк\w*|предоплат\w*)\s*[:=–—-]?\s*$", re.IGNORECASE
)
measurement = re.compile(
    r"^(?:год\w*|г|день|дня|дней|час\w*|минут\w*|шт\w*|кг|км|см|мм|м²)\b",
    re.IGNORECASE,
)
short_date = re.compile(r"(?:0?[1-9]|[12]\d|3[01])\.(?:0[1-9]|1[0-2])")


def price_from_message(text):
    for match in reversed(list(price_pattern.finditer(text))):
        before = text[:match.start()].rstrip()
        after = text[match.end():].lstrip()

        if delivery_or_deposit.search(before):
            continue
        if match["suffix"]:
            return match.group()
        if measurement.match(after):
            continue
        if offer_before.search(before) or offer_after.match(after):
            return match.group()

        only_number = not before.strip(" ([–—-") and not after.strip(" .,!?;)]")
        if only_number and not short_date.fullmatch(match["number"]):
            return match.group()

    return None


def last_buyer_price(payload):
    for message in reversed(json.loads(payload)):
        if message["side"] is not False:
            continue

        price = price_from_message(message["text"])
        if price is not None:
            return price

    return "NONE"


from random import Random

act_names = ("предложение", "предел", "согласие", "отказ", "вопрос", "прочее")
limit_words = re.compile(r"\b(?:максимум|потолок|не больше|не более|не дороже)\b", re.I)
price_question = re.compile(r"\b(?:какая цена|сколько стоит|сколько просите|цена окончательная|торг уместен)\b", re.I)
offer_words = re.compile(r"\b(?:за|предлагаю|заберу|отдам|куплю|продам|заплачу|дам|цена)\b", re.I)
reject_words = re.compile(r"^\s*нет\b|\b(?:дорого|не подходит|не устраивает|не соглас(?:ен|на|ны)|не возьму|не отдам|не готов[аы]?)\b", re.I)
accept_words = re.compile(r"\b(?:соглас(?:ен|на|ны)|договорились|по рукам|беру)\b", re.I)
short_ok = re.compile(r"\s*(?:да|ок|хорошо|ладно|давайте)(?:,\s*(?:беру|заберу|подходит))?[.! ]*", re.I)
logistics = re.compile(r"\b(?:адрес|метро|доставка|доставкой|предоплата|во сколько|куда подъехать|удобно|завтра|сегодня|где забрать)\b", re.I)
greeting = re.compile(r"\s*(?:здравствуйте|здравствуй|привет|добрый день|спасибо)[!. ]*", re.I)


def act_price(text, seller):
    price = price_from_message(text)  # Используем прежнюю регулярку для сохранения исходной строки.
    limit = limit_words.search(text)
    if price is None and not seller and limit:
        match = price_pattern.search(text, limit.end())  # Например, «не больше 2 000».
        if match and not measurement.match(text[match.end():].lstrip()):
            return match.group()
    return price


def label_with_rules(text, price, previous_text, previous_price, seller):
    if not seller and price and limit_words.search(text):
        return ("предел",)
    if price_question.search(text):
        return ("вопрос",)

    previous_offer = previous_price is not None and not price_question.search(previous_text)
    price_match = price_pattern.fullmatch(price) if price else None
    has_unit = price_match and price_match["suffix"]
    bare_price = price and text.strip(" .,!?:()") == price
    offer = price and (offer_words.search(text) or has_unit or (bare_price and (seller or previous_offer or price_question.search(previous_text))))

    if reject_words.search(text) and (previous_offer or offer):
        return ("отказ", "предложение") if offer else ("отказ",)
    if not reject_words.search(text) and "?" not in text and not logistics.search(text):
        agrees = accept_words.search(text) or short_ok.fullmatch(text)
        if agrees and (previous_offer or price):
            return ("согласие",)
    if offer and not (logistics.search(text) and not offer_words.search(text)):
        return ("предложение",)
    if short_ok.fullmatch(text) and not previous_offer and logistics.search(previous_text):
        return ("прочее",)
    if greeting.fullmatch(text) or (logistics.search(text) and price is None and not short_ok.fullmatch(text)):
        return ("прочее",)
    return ()  # Правило оставляет такую реплику без метки.


def collect_act_rows(chats):
    rows = []
    for chat_id, payload in zip(chats["chat_id"], chats["payload"]):
        last = {False: ("", None), True: ("", None)}
        for message_id, message in enumerate(json.loads(payload)):
            text, seller = message["text"], message["side"]
            previous, previous_price = last[not seller]  # Берём предыдущую реплику другой стороны.
            price = act_price(text, seller)
            tags = label_with_rules(text, price, previous, previous_price, seller)
            rows.append({
                "chat_id": str(chat_id), "message_id": message_id, "seller": seller,
                "text": text, "previous": previous, "price": price, "weak": tags,
            })
            last[seller] = (text, price)
    return rows


def read_manual_acts(review_path):
    manual_acts = {}
    if review_path.is_file():
        with review_path.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                tags = tuple(tag.strip() for tag in row["manual_acts"].split("|") if tag.strip())
                if tags:
                    unknown = set(tags) - set(act_names)
                    if unknown:
                        raise ValueError(f"В manual_acts есть неизвестные метки {unknown}")
                    manual_acts[(row["chat_id"], int(row["message_id"]))] = tags
    return manual_acts


def act_features(rows):
    return pd.DataFrame({
        "current": [
            ("продавец " if row["seller"] else "покупатель ") + re.sub(r"\d+", " число ", row["text"])
            for row in rows
        ],
        "previous": [re.sub(r"\d+", " число ", row["previous"]) for row in rows],
    })


def fit_act_model(features, labels, use_context):
    columns = [
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "current"),
        ("chars", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=30_000), "current"),
    ]
    if use_context:
        columns.append(("previous", TfidfVectorizer(ngram_range=(1, 2), min_df=2), "previous"))
    classifier = OneVsRestClassifier(LogisticRegression(max_iter=300))
    model = make_pipeline(ColumnTransformer(columns), classifier)
    with threadpool_limits(limits=4):
        return model.fit(features, labels)


def train_context_model(chats, review_path):
    act_train = collect_act_rows(pd.DataFrame(chats))
    manual_acts = read_manual_acts(Path(review_path))
    rng_acts = Random(42)
    weak_buckets = {}
    checked_rows, checked_tags = [], []
    for row in act_train:
        key = (row["chat_id"], row["message_id"])
        if key in manual_acts:
            checked_rows.append(row)
            checked_tags.append(manual_acts[key])
        elif row["weak"]:
            weak_buckets.setdefault(row["weak"], []).append(row)

    fitting_rows, fitting_tags = checked_rows.copy(), checked_tags.copy()
    for tags, bucket in weak_buckets.items():
        sampled = rng_acts.sample(bucket, min(600, len(bucket)))  # Ограничиваем перевес частых типов.
        fitting_rows.extend(sampled)
        fitting_tags.extend([tags] * len(sampled))

    act_encoder = MultiLabelBinarizer(classes=act_names)
    act_targets = act_encoder.fit_transform(fitting_tags)
    fitting_features = act_features(fitting_rows)
    return fit_act_model(fitting_features, act_targets, use_context=True), act_encoder


def last_typed_buyer_prices(rows, tags_by_row):
    prices = {}
    price_acts = {"предложение", "предел", "согласие"}
    for row, tags in zip(rows, tags_by_row):
        if not row["seller"] and row["price"] and price_acts.intersection(tags):
            prices[row["chat_id"]] = row["price"]
    return prices

buyer_for_price = re.compile(r"\bза$", re.I)  # «Торг уместен за 2500».
buyer_for_all = re.compile(r"\bза\s+вс[её]$", re.I)  # «За всё 100?».
buyer_ready = re.compile(r"^(?:готов[аы]?|можно\s+договориться)\b", re.I)  # «650 готов».
greeting_before_price = re.compile(r"[\s,.!]*(?:здравствуйте|здравствуй|привет|добрый день)[\s,!.]*", re.I)
question_after_price = re.compile(r"^[\s.?]*\?[\s.?]*$")  # Вопросительный знак после числа.


def refine_buyer_offer(row, tags):
    if row["seller"]:  # Оставляем реплики продавца без изменений.
        return row, tags

    text = row["text"]
    for match in reversed(list(price_pattern.finditer(text))):
        before = text[:match.start()].rstrip()
        after = text[match.end():].lstrip()
        price = match.group()  # Берём исходный фрагмент, включая пробелы и обозначение валюты.

        if "вопрос" in tags and row["price"] == price and buyer_for_price.search(before):
            return row, ("предложение",)  # В вопросе указана конкретная ставка покупателя.

        if row["price"] is not None or measurement.match(after):
            continue  # Старую цену сохраняем. Числа с единицей измерения пропускаем.

        greeting_offer = (
            greeting_before_price.fullmatch(before)
            and question_after_price.fullmatch(after)
            and not short_date.fullmatch(match["number"])
        )
        if buyer_ready.match(after) or buyer_for_all.search(before) or greeting_offer:
            return {**row, "price": price}, ("предложение",)

    return row, tags



def predict_rule_prices(chats, model, encoder):
    acts = collect_act_rows(pd.DataFrame(chats))
    guessed = encoder.inverse_transform(model.predict_proba(act_features(acts)) >= 0.65)
    pairs = [refine_buyer_offer(row, row["weak"] or tags) for row, tags in zip(acts, guessed, strict=True)]
    prices = last_typed_buyer_prices([row for row, _ in pairs], [tags for _, tags in pairs])
    return [prices.get(row["chat_id"]) or last_buyer_price(row["payload"]) for row in chats]
