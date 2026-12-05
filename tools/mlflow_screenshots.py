"""Screenshots of the local MLflow UI (mlflow ui --port 5055) for the report, using Playwright + installed Chrome.
Usage: .venv/bin/python tools/mlflow_screenshots.py [ml|bert|registry|parallel|all]"""
import json, re, sys, time, urllib.parse
import mlflow
from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:5055"
OUT = "report/figures"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
C = mlflow.MlflowClient()


def exp_id(name):
    e = C.get_experiment_by_name(name)
    return e.experiment_id if e else None


def close_assistant(pg):
    if True:
        try:
            pg.get_by_role("button", name="Close", exact=True).last.click(timeout=3000); time.sleep(1.5)
        except Exception as ex:
            print("assistant panel not closed:", ex)
    return
    try:
        h = pg.get_by_text("MLflow Assistant", exact=True)
        if h.count():
            box = h.first.bounding_box()
            btns = pg.locator("button")
            for i in range(btns.count()):
                bb = btns.nth(i).bounding_box()
                if bb and abs(bb["y"] - box["y"]) < 25 and bb["x"] > box["x"] + 300:
                    last = btns.nth(i)
            last.click(); time.sleep(1)
    except Exception as ex:
        print("assistant panel not closed:", ex)


def pick_columns(pg, names):
    pg.get_by_role("button", name="Columns").first.click(); time.sleep(1.5)
    search = pg.get_by_placeholder("Search columns")
    for n in names:
        search.fill(n); time.sleep(0.8)
        try:
            pg.get_by_text(n, exact=True).last.click(timeout=4000); time.sleep(0.4)
        except Exception as ex:
            print("column not found:", n, ex)
    search.fill("")
    pg.keyboard.press("Escape"); time.sleep(1)


def runs_page(pg, eid, flt, order):
    q = urllib.parse.quote(flt)
    pg.goto(f"{BASE}/#/experiments/{eid}/runs?searchFilter={q}&orderByKey={urllib.parse.quote(order)}"
            "&orderByAsc=false", wait_until="load")
    time.sleep(7)


with sync_playwright() as p:
    br = p.chromium.launch(channel="chrome", headless=True)
    pg = br.new_page(viewport={"width": 1700, "height": 950}, device_scale_factor=1.5)
    pg.set_default_timeout(8000)
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("ml", "all"):
        runs_page(pg, exp_id("A2-emoji-sentiment-ML"), "tags.level = 'model' and tags.role = 'main'",
                  "metrics.`accuracy`")
        close_assistant(pg)
        pick_columns(pg, ["Dataset", "Source", "classifier", "feature", "variant", "augmentation", "accuracy",
                          "macro_f1", "f1_negative", "f1_neutral", "f1_positive"])
        close_assistant(pg); time.sleep(1); pg.screenshot(path=f"{OUT}/mlflow_runs.png"); print("saved mlflow_runs.png")
    if what in ("bert", "all") and exp_id("A2-emoji-sentiment-BERT"):
        eid = exp_id("A2-emoji-sentiment-BERT")
        runs_page(pg, eid, "", "metrics.`accuracy`")
        close_assistant(pg)
        pick_columns(pg, ["Dataset", "Source", "variant", "augmentation", "selected_epoch", "accuracy", "macro_f1",
                          "best_val_acc", "test_rows_seen_in_train"])
        close_assistant(pg); time.sleep(1); pg.screenshot(path=f"{OUT}/mlflow_bert_runs.png"); print("saved mlflow_bert_runs.png")
        pg.locator('button[role="radio"], [role="radiogroup"] *').nth(1).click() if False else None
        # switch the runs page to the chart view (2nd button of the view switcher, left of the search box)
        sb = pg.get_by_placeholder(re.compile("metrics")).first.bounding_box()
        cands = []
        for el in pg.locator("button, label, [role=radio]").all():
            bb = el.bounding_box()
            if bb and abs((bb["y"] + bb["height"] / 2) - (sb["y"] + sb["height"] / 2)) < 12 and bb["x"] < sb["x"] \
                    and bb["width"] < 80:
                cands.append(bb)
        cands = sorted({(round(b["x"]), round(b["y"]), round(b["width"]), round(b["height"])) for b in cands})
        x, y, w, h = cands[1]                       # list | chart | evaluation -> the 2nd one
        pg.mouse.click(x + w / 2, y + h / 2); time.sleep(8)
        close_assistant(pg); time.sleep(1); pg.screenshot(path=f"{OUT}/mlflow_bert_charts.png"); print("saved mlflow_bert_charts.png")
    if what in ("registry", "all"):
        pg.goto(f"{BASE}/#/models/airline-sentiment-classifier", wait_until="load"); time.sleep(6)
        close_assistant(pg)
        close_assistant(pg); time.sleep(1); pg.screenshot(path=f"{OUT}/mlflow_registry.png"); print("saved mlflow_registry.png")
    if what in ("parallel", "all") and exp_id("A2-emoji-sentiment-BERT"):
        # Compare-runs page of the six BERT runs: parallel coordinates plot
        eid = exp_id("A2-emoji-sentiment-BERT")
        ids = [r.info.run_id for r in C.search_runs([eid], order_by=["attributes.run_name ASC"])]
        pg.goto(f"{BASE}/#/compare-runs?runs={urllib.parse.quote(json.dumps(ids))}"
                f"&experiments={urllib.parse.quote(json.dumps([eid]))}", wait_until="load"); time.sleep(8)
        close_assistant(pg)
        pg.get_by_role("button", name="Clear All").click(); time.sleep(1)
        for idx, names in [(0, ["variant", "augmentation"]),
                           (1, ["test_rows_seen_in_train", "macro_f1", "f1_neutral", "accuracy"])]:
            inp = pg.locator("input.du-bois-light-select-selection-search-input").nth(idx)
            for n in names:
                inp.click(force=True); time.sleep(0.5); inp.fill(n); time.sleep(1); pg.keyboard.press("Enter"); time.sleep(0.8)
            inp.press("Escape"); time.sleep(0.5)
        pg.locator("text=Comparing").first.click(); time.sleep(3)
        pg.screenshot(path=f"{OUT}/mlflow_parallel_coords.png", clip={"x": 205, "y": 20, "width": 1490, "height": 570})
        print("saved mlflow_parallel_coords.png")
    br.close()
