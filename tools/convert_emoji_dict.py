"""Convert the Kaggle emoji dictionary (Emoji_Dict.p, a pickle) to JSON without executing pickle code.
A restricted unpickler refuses every class, so only plain dicts/strings can be loaded.
Usage: python3 tools/convert_emoji_dict.py data/emoji_dict/Emoji_Dict.p data/emoji_dict/emoji_dict.json"""
import json
import pickle
import sys


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


d = SafeUnpickler(open(sys.argv[1], "rb")).load()
assert isinstance(d, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in d.items())
json.dump(d, open(sys.argv[2], "w"), ensure_ascii=False, indent=0)
print(f"{len(d)} emojis -> {sys.argv[2]}")
