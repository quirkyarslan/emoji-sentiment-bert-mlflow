"""Emoji / emoticon handling and text preprocessing for the three variants of
Khan, Majumdar & Mondal, "Sentiment analysis of emoji fused reviews using
machine learning and BERT", Scientific Reports 15:7538 (2025).

Variant I   : emojis and emoticons are removed (treated as noise).
Variant II  : emojis are replaced by their tag words from the in-built emoji
              dictionary (Kaggle "emoji-dictionary-1", paper ref. 36), e.g.
              😂 -> "face with tears of joy".
Variant III : emojis are replaced by sentiment words from a customised
              dictionary. The authors' EMOJIXT dictionary is copyrighted and
              not published, so EMOJIXT_R below is our own re-creation built
              with the same idea: every emoji / emoticon maps to words that
              describe the *sentiment* it expresses, e.g. 😂 -> "funny laugh happy".

Two cleaning levels are provided:
  clean_for_ml   : full pipeline of the paper (URL/mention removal, emoji
                   handling, digit/punctuation removal, NLTK tokenisation,
                   stop-word removal, lemmatisation and stemming).
  clean_for_bert : light cleaning only (URL/mention removal + emoji handling).
                   BERT has its own WordPiece tokenizer and needs natural text,
                   so stemming and stop-word removal are not applied.
"""
import html
import json
import os
import re

# --------------------------------------------------------------------------- emoji detection
# Characters of the Unicode emoji blocks (pictographs, symbols, dingbats, flags).
EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿⌀-⏿⬀-⯿←-⇿"
    "〰〽㊗㊙‼⁉™Ⓜ⤴⤵▪-◾]"
)
JOINERS_RE = re.compile("[️︎‍\U0001F3FB-\U0001F3FF]")  # variation selectors, ZWJ, skin tones
FLAG_RE = re.compile("[\U0001F1E6-\U0001F1FF]{2}")                   # regional-indicator pairs

# Emoticons that occur in the airline tweets (plus a few common ones).
# Ordered longest first so that ":))))" is matched before ":)".
EMOTICONS = {
    # emoticon: (in-built style tag words, EMOJIXT_R sentiment words)
    ":))))": ("smiling face", "very happy glad"),
    ":)))": ("smiling face", "very happy glad"),
    ":-))": ("smiling face", "very happy glad"),
    ":))": ("smiling face", "very happy glad"),
    ":-)": ("smiling face", "happy glad"),
    ":)": ("smiling face", "happy glad"),
    "=)": ("smiling face", "happy glad"),
    "(:": ("smiling face", "happy glad"),
    ":-D": ("grinning face", "very happy laugh"),
    ":D": ("grinning face", "very happy laugh"),
    "8D": ("grinning face", "very happy laugh"),
    "xD": ("laughing face", "funny laugh happy"),
    "XD": ("laughing face", "funny laugh happy"),
    ";-)": ("winking face", "playful happy"),
    ";)": ("winking face", "playful happy"),
    ";p": ("face with tongue", "playful joke"),
    ";P": ("face with tongue", "playful joke"),
    ":P": ("face with tongue", "playful joke"),
    ":p": ("face with tongue", "playful joke"),
    ":3": ("cat face", "cute happy"),
    "^_^": ("smiling face", "happy pleased"),
    "^^": ("smiling face", "happy pleased"),
    "<3": ("red heart", "love great"),
    "</3": ("broken heart", "sad disappointed heartbroken"),
    ":(((": ("frowning face", "very sad upset"),
    ":((": ("frowning face", "very sad upset"),
    ":-(": ("frowning face", "sad unhappy"),
    ":(": ("frowning face", "sad unhappy"),
    ";(": ("frowning face", "sad unhappy"),
    "=(": ("frowning face", "sad unhappy"),
    ":'(": ("crying face", "sad crying upset"),
    ":-/": ("confused face", "confused annoyed"),
    ":/": ("confused face", "confused annoyed"),
    "=/": ("confused face", "confused annoyed"),
    ":|": ("neutral face", "indifferent unimpressed"),
}
_emo_alt = "|".join(re.escape(e) for e in sorted(EMOTICONS, key=len, reverse=True))
# An emoticon must not be glued to a letter/digit on its left (avoids "do;" or "x:3"),
# and must not be followed by a letter/digit (avoids ":Dallas").
EMOTICON_RE = re.compile(rf"(?<![A-Za-z0-9])({_emo_alt})(?![A-Za-z0-9])")

# --------------------------------------------------------------------------- EMOJIXT_R
# Our re-creation of the customised sentiment dictionary (Variant III).
# Covers every emoji that occurs in the dataset plus other frequent emojis.
EMOJIXT_R = {
    # positive faces
    "😀": "happy joy", "😃": "happy joy excited", "😄": "happy joy laugh", "😁": "happy cheerful",
    "😆": "laugh happy funny", "😅": "relieved nervous laugh", "😂": "funny laugh happy",
    "🤣": "funny laugh hilarious", "☺": "happy pleased", "😊": "happy pleased thankful",
    "🙂": "pleased okay", "😉": "playful happy", "😍": "love adore amazing", "🥰": "love adore",
    "😘": "love kiss thankful", "😗": "kiss affection", "😙": "kiss affection", "😚": "kiss affection",
    "😋": "delicious yummy enjoy", "😜": "playful joke fun", "😝": "playful joke fun",
    "😛": "playful fun", "🤪": "crazy fun", "😎": "cool awesome confident", "🤩": "amazing excited wow",
    "🥳": "celebrate party happy", "😇": "blessed good", "🤗": "hug thankful warm", "😌": "relieved calm",
    "😻": "love adore", "😺": "happy", "😸": "happy laugh", "😹": "funny laugh",
    # negative faces
    "😞": "disappointed sad", "😔": "sad disappointed", "😟": "worried concerned", "😕": "confused disappointed",
    "🙁": "sad unhappy", "☹": "sad unhappy", "😣": "frustrated struggling", "😖": "frustrated upset",
    "😫": "tired exhausted frustrated", "😩": "tired frustrated weary", "😢": "sad crying upset",
    "😭": "very sad crying upset", "😤": "angry frustrated annoyed", "😠": "angry annoyed",
    "😡": "very angry furious", "🤬": "furious angry curse", "👿": "angry evil furious",
    "😈": "mischievous naughty", "😒": "annoyed unamused unhappy", "🙄": "annoyed irritated",
    "😑": "unimpressed annoyed", "😐": "indifferent unimpressed", "😬": "awkward nervous",
    "😓": "stressed tired", "😥": "sad disappointed", "😪": "sleepy tired", "😴": "sleepy bored",
    "😷": "sick ill", "🤢": "sick disgusted", "🤮": "disgusted gross", "😵": "dizzy shocked",
    "😱": "shocked scared horrified", "😨": "scared fearful", "😰": "anxious worried",
    "😳": "shocked embarrassed", "😮": "surprised shocked", "😲": "astonished shocked",
    "😦": "worried shocked", "😧": "anguished worried", "🤔": "thinking doubt", "😏": "smirk sarcastic",
    "🙃": "sarcastic ironic", "🤦": "frustrated facepalm", "🤷": "unsure confused",
    "💩": "bad terrible awful", "👺": "angry evil", "🙅": "no refuse disagree",
    "🙈": "embarrassed shy", "🙉": "ignore not listening", "🙊": "secret oops",
    # gestures
    "👍": "good approve like", "👎": "bad disapprove dislike", "👏": "applause praise great",
    "🙌": "celebrate praise great", "🙏": "thankful pray please", "👌": "perfect okay good",
    "✌": "peace victory good", "👊": "support strength", "💪": "strong strength",
    "👋": "hello greeting", "👉": "pointing", "👀": "watching attention", "💁": "sassy information",
    "🤞": "hopeful luck", "🖕": "insult angry offensive",
    # hearts and symbols
    "❤": "love great", "♥": "love great", "💙": "love great", "💜": "love great", "💚": "love great",
    "💛": "love great", "🧡": "love great", "💕": "love affection", "💗": "love affection",
    "💖": "love sparkling", "💘": "love admire", "💝": "love gift", "💞": "love affection",
    "💓": "love affection", "💔": "heartbroken sad disappointed", "💯": "perfect excellent",
    "✨": "sparkle wonderful", "🌟": "star excellent", "⭐": "star excellent", "🎉": "celebrate party happy",
    "🎊": "celebrate party", "🎀": "cute gift", "🎁": "gift happy", "✅": "yes correct good",
    "✔": "yes correct good", "❌": "no wrong bad", "🚫": "no prohibited bad", "❗": "important warning",
    "‼": "important warning", "⁉": "confused shocked", "❓": "question confused", "🆘": "help emergency",
    "🆖": "no good bad", "💤": "bored sleepy", "🔥": "amazing hot", "💀": "dead shocked",
    "⚠": "warning problem",
    # travel / neutral objects
    "✈": "flight travel", "🛫": "flight departure", "🛬": "flight arrival", "💺": "seat",
    "🚶": "walking", "🚪": "door", "📱": "phone", "📲": "phone", "⌚": "watch time", "⏰": "time late",
    "☕": "coffee", "🍷": "wine drink", "🍸": "cocktail drink", "🍻": "cheers drink", "🍅": "tomato food",
    "🍕": "pizza food", "🌴": "vacation beach", "🌞": "sunny happy", "☀": "sunny", "❄": "snow cold",
    "⛄": "snow winter", "🌏": "world travel", "🌍": "world travel", "🐴": "horse", "🐩": "dog",
    "🐳": "whale", "👸": "princess", "👠": "fashion", "🎵": "music", "🎲": "gamble chance",
    "🔵": "blue", "↔": "arrow", "➡": "arrow", "💼": "luggage business", "🧳": "luggage",
    "🇺🇸": "usa america", "🇬🇧": "uk britain",
}

# --------------------------------------------------------------------------- in-built dictionary
_HERE = os.path.dirname(os.path.abspath(__file__))
_DICT_PATH = os.path.join(_HERE, "..", "data", "emoji_dict", "emoji_dict.json")


def load_inbuilt_dict(path=_DICT_PATH):
    """Kaggle emoji-dictionary-1 maps ':face_with_tears_of_joy:' -> '😂'. Invert it to emoji -> tag words."""
    with open(path, encoding="utf-8") as f:
        name_to_emoji = json.load(f)
    out = {}
    for name, emo in name_to_emoji.items():
        key = JOINERS_RE.sub("", emo.replace(" ", ""))
        words = name.strip(":").replace("_", " ").replace("-", " ")
        words = re.sub(r"[^A-Za-z ]", " ", words)
        if key and key not in out:
            out[key] = " ".join(words.split()).lower()
    return out


INBUILT = None  # loaded lazily


def _inbuilt():
    global INBUILT
    if INBUILT is None:
        INBUILT = load_inbuilt_dict()
    return INBUILT


# --------------------------------------------------------------------------- core functions
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")


def has_emoji(text):
    return bool(EMOJI_RE.search(text) or FLAG_RE.search(text))


def has_emoticon(text):
    return bool(EMOTICON_RE.search(URL_RE.sub(" ", text)))


def handle_emojis(text, mode):
    """mode: 'remove' (Variant I), 'inbuilt' (Variant II) or 'emojixt' (Variant III)."""
    assert mode in ("remove", "inbuilt", "emojixt")
    text = JOINERS_RE.sub("", text)

    # 1. emoticons such as :) ;-) :(
    def emo_sub(m):
        if mode == "remove":
            return " "
        tag, senti = EMOTICONS[m.group(1)]
        return f" {tag if mode == 'inbuilt' else senti} "

    text = EMOTICON_RE.sub(emo_sub, text)

    # 2. flags (two regional-indicator characters)
    def flag_sub(m):
        if mode == "remove":
            return " "
        if mode == "emojixt" and m.group(0) in EMOJIXT_R:
            return f" {EMOJIXT_R[m.group(0)]} "
        return " flag "

    text = FLAG_RE.sub(flag_sub, text)

    # 3. single-character emojis
    def emoji_sub(m):
        ch = m.group(0)
        if mode == "remove":
            return " "
        if mode == "inbuilt":
            return f" {_inbuilt().get(ch, '')} "
        # emojixt: sentiment words; fall back to the in-built tag for emojis we did not map
        return f" {EMOJIXT_R.get(ch) or _inbuilt().get(ch, '')} "

    return EMOJI_RE.sub(emoji_sub, text)


def basic_clean(text):
    """Steps shared by both pipelines that must run *before* emoji handling."""
    text = html.unescape(text)          # &amp; -> &
    text = URL_RE.sub(" ", text)        # remove URLs (so "http:/" is not read as the emoticon ":/")
    text = MENTION_RE.sub(" ", text)    # remove @airline / @user handles
    return text.replace("#", " ")       # keep hashtag words, drop the '#'


def clean_for_bert(text, mode):
    text = handle_emojis(basic_clean(text), mode)
    return " ".join(text.split())


# --- full NLP pipeline for the ML classifiers -------------------------------------------------
_nlp = {}


def _nlp_tools():
    if not _nlp:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import PorterStemmer, WordNetLemmatizer
        for res, pkg in (("tokenizers/punkt_tab", "punkt_tab"), ("corpora/stopwords", "stopwords"),
                         ("corpora/wordnet", "wordnet")):
            try:
                nltk.data.find(res)
            except LookupError:
                nltk.download(pkg, quiet=True)
        sw = set(stopwords.words("english"))
        # Negations carry sentiment ("not good"), so they are kept.
        sw -= {"no", "nor", "not", "don", "don't", "didn", "didn't", "isn", "isn't", "wasn", "wasn't",
               "aren", "aren't", "couldn", "couldn't", "won", "won't", "wouldn", "wouldn't", "haven",
               "haven't", "hasn", "hasn't", "hadn", "hadn't", "shouldn", "shouldn't", "doesn", "doesn't"}
        _nlp.update(tokenize=nltk.word_tokenize, stop=sw, lem=WordNetLemmatizer(), stem=PorterStemmer())
    return _nlp


def clean_for_ml(text, mode):
    t = _nlp_tools()
    text = handle_emojis(basic_clean(text), mode).lower()
    text = text.replace("n't", " not")                 # can't -> ca not, keeps the negation
    text = re.sub(r"[^a-z\s]", " ", text)              # remove digits, punctuation and special symbols
    tokens = t["tokenize"](text)                        # NLTK tokenizer
    tokens = [w for w in tokens if w not in t["stop"] and len(w) > 1]   # stop-word removal
    tokens = [t["stem"].stem(t["lem"].lemmatize(w)) for w in tokens]    # lemmatisation, then stemming
    return " ".join(tokens)


VARIANT_MODE = {"I": "remove", "II": "inbuilt", "III": "emojixt"}
