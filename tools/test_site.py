"""Smoke-test the static article and explorer under a GitHub Pages-style path.

    python -m pip install playwright
    python -m playwright install chromium
    python tools/test_site.py

No model files, production server or network access are needed.
"""

from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import expect, sync_playwright


class QuietHandler(SimpleHTTPRequestHandler):
    def copyfile(self, source, target):
        try:
            super().copyfile(source, target)
        except (BrokenPipeError, ConnectionResetError):
            # Navigation can cancel pending video and data transfers.
            pass

    def log_message(self, *args):
        pass


@contextmanager
def local_site():
    with TemporaryDirectory() as root:
        docs = Path(__file__).resolve().parents[1] / "docs"
        (Path(root) / "LearningFootprints").symlink_to(docs, target_is_directory=True)
        handler = partial(QuietHandler, directory=root)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}/LearningFootprints/"
            finally:
                server.shutdown()
                thread.join()


def check_layout(page):
    page.evaluate("document.fonts.ready")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), page.url
    assert not page.locator('svg[role="img"]').evaluate_all(
        "charts => charts.some(chart => /NaN|Infinity/.test(chart.outerHTML))"
    )
    assert not page.locator(".error").count(), page.url


def check_recipes(request, base):
    recipes = request.get(base + "article/recipes.json").json()
    examples = request.get(base + "article/examples.json").json()
    assert len(recipes) == len(examples) == 3
    for rows, example in zip(recipes, examples):
        assert len(rows) == len(example["trace"]) == 60
        for row, (probe, _, _, prediction) in zip(rows, example["trace"]):
            target, mean, terms, rest = row
            assert target == probe and len(terms) == 3
            total = mean + rest + sum(weight * effect for _, weight, effect in terms)
            assert abs(total - prediction) < 1e-7, (probe, total, prediction)


def article(page, base):
    page.goto(base)
    loc = page.locator

    def choose(fig, label):
        button = loc(f"#fig{fig}").get_by_role("button", name=label, exact=True)
        button.click()
        expect(button).to_have_attribute("aria-pressed", "true")

    for i in range(1, 11):
        expect(loc(f"#fig{i} .viz button").first).to_be_attached()
    check_layout(page)
    loc("#choose-token button").nth(1).click()
    expect(loc("#sample mark")).to_have_text("1")
    loc("#choose-token button").last.click()
    expect(loc("#sample mark")).to_have_text("#")
    loc("#score-units button").last.click()
    expect(loc("#extremes")).not_to_contain_text("%")
    loc("#choose-token button").first.click()
    loc("#score-units button").first.click()
    expect(loc("#extremes")).to_contain_text("85.32%")
    loc("#replay").click()

    loc("#contents summary").click()
    loc('#contents a[href="#predict"]').click()
    expect(page).to_have_url(base + "#predict")
    expect(loc("#contents .menu")).to_be_hidden()
    expect(loc("#predict")).to_be_in_viewport()
    expect(loc("#walkthrough .missing")).to_have_count(2)
    for stage in ("Fit", "Predict", "Check"):
        loc("#walkthrough .action").click()
        expect(loc("#walkthrough [aria-pressed=true]")).to_contain_text(stage)
    expect(loc("#walkthrough .missing")).to_have_count(0)
    expect(loc("#walkthrough tbody tr").last).to_contain_text("+17.9")
    loc("#trace .action").click()
    expect(loc("#trace polyline")).to_have_count(2)
    for probe in (58261, 58269):
        loc(f'[data-gap="{probe}"]').click()
        expect(loc("#trace .calculation")).to_contain_text(str(probe))
        expect(loc("#trace .calculation a[href*='tokens/scan']")).to_have_count(3)
    loc("#trace .trace-tokens button[aria-pressed=true]").press("ArrowLeft")
    expect(loc("#trace .calculation")).to_contain_text("58268")
    loc("#split-demo select").select_option(index=1)
    expect(loc("#split-demo .subtle")).to_contain_text("−0.01507")

    expect(loc("#fig1 td button")).to_have_count(32)
    choose(1, "Relative error")
    choose(1, "Representation")
    loc("#fig1 select").select_option(label="Code")
    loc("#fig1 td button").first.press("ArrowRight")
    expect(loc("#fig1 .annotation")).to_contain_text("OLMo 2")
    expect(loc("#fig2 td button")).to_have_count(40)
    loc("#fig2 td button").last.click()
    expect(loc("#fig2 .annotation")).to_contain_text("32,770")
    loc("#extension summary").click()
    expect(loc("#extension table")).to_contain_text("100,000")
    loc("#which-stage").press("Home")
    expect(loc("#fig3 output")).to_have_text("Base")
    loc("#fig3 select").select_option(index=1)
    expect(loc("#fig3 .annotation")).to_contain_text("Relative error")
    loc("#rank").press("End")
    expect(loc("#fig4 output")).to_have_text("256 axes")
    sums = loc("#rotation tbody tr").last.inner_text()
    loc("#angle").press("Home")
    expect(loc("#rotation output")).to_have_text("-90°")
    loc("#rotation button").click()
    expect(loc("#rotation output")).to_have_text("0°")
    assert loc("#rotation tbody tr").last.inner_text() == sums
    expect(loc("#retention strong")).to_have_text("94.00%")
    loc("#retention button").last.click()
    expect(loc("#retention strong")).to_have_text("32.01%")
    choose(5, "All")
    expect(loc("#fig5 .annotation")).to_contain_text("98.18%")
    loc("#fig5 input").fill("75")
    loc("#fig5 input").press("Tab")
    expect(loc("#fig5 .unit-detail a")).to_have_attribute("href", "./explorer.html#axes/075")
    choose(6, "Median magnitude")
    expect(loc("#fig6 .annotation")).to_contain_text("Pretraining text")
    loc("#fig6 select").select_option(index=255)
    choose(6, "Equal length")
    expect(loc("#fig6 .annotation")).to_contain_text("Unit 256")
    loc("#fig7 select").select_option(label="006")
    choose(7, "Natural SGD")
    loc("#fig7 summary").click()
    expect(loc("#fig7 .label-box a")).to_contain_text("Unit 006")
    expect(loc("#fig7 .excerpts a")).to_have_count(8)
    initial = loc("#mix .total").inner_text()
    loc("#mix input").first.uncheck()
    expect(loc("#mix .total")).not_to_have_text(initial)
    loc("#mix .reset").click()
    expect(loc("#mix .total")).to_have_text(initial)

    video = loc("video")
    video.scroll_into_view_if_needed()
    video.evaluate("(video) => video.play()")
    page.wait_for_function("document.querySelector('video').currentTime > 0.1")
    assert video.evaluate(
        "(video) => { video.pause(); return video.duration === 16 && video.videoWidth > 0 }"
    )
    expect(loc("#fig8 td button")).to_have_count(56)
    choose(8, "Finite SGD target")
    expect(loc("#fig8 .annotation")).to_contain_text("73 test positions")
    loc("#fig9 .rates select").select_option(label="100×")
    expect(loc("#fig9 .annotation")).to_contain_text("+79.072")
    loc("#fig9 .action").click()
    page.wait_for_function("Number(document.querySelector('#fig9 input').value) > 0")
    expect(loc("#fig9 .action")).to_have_text("Pause")
    loc("#fig9 .action").click()
    loc("#fig9 input").press("End")
    choose(9, "Unit 006")
    expect(loc("#fig9 .rates")).to_be_hidden()
    choose(10, "Unit 006")
    expect(loc("#fig10 .example-prefix")).to_contain_text("Hashtags")
    choose(10, "Subtract")
    loc("#fig10 .score-bars button").first.click()
    expect(loc("#fig10 .example-prefix")).to_contain_text("Math comments")
    check_layout(page)

    loc("#fig7 .excerpts a").first.click()
    expect(loc(".weights-grid button")).to_have_count(256)
    expect(loc("#panel")).to_have_attribute("aria-busy", "false")
    check_layout(page)
    page.goto(base + "article/data.html")
    expect(loc("h1")).to_have_text("Figure guide")
    loc('a[href="../#fig9"]').click()
    expect(loc("#fig9 .action")).to_be_in_viewport()
    check_layout(page)


def explorer(page, base):
    for fragment in ("#explorer", "#method"):
        page.goto(base + fragment)
        expect(page).to_have_url(base + "explorer.html" + fragment)
        expect(page.locator(fragment)).to_be_visible()
        expect(page.get_by_role("heading", name="Axis 004")).to_be_visible()
    page.goto(base + "#axes/006")
    expect(page).to_have_url(base + "explorer.html#axes/006")
    expect(page.get_by_role("heading", name="Axis 006")).to_be_visible()
    expect(page.locator(".axis-grid button")).to_have_count(256)
    page.get_by_role("button", name="Axis effects", exact=True).click()
    page.get_by_label("Text domain").select_option("code_sft")
    expect(page.locator(".evidence-card")).to_have_count(16)
    page.get_by_text("Full context", exact=True).first.click()
    expect(page.locator("details[open] .full-text").first).to_be_visible()
    check_layout(page)
    for path, label in (("scan/99570", "99,570"), ("train/219", "219")):
        page.goto(base + "#tokens/" + path)
        expect(page).to_have_url(base + "explorer.html#tokens/" + path)
        expect(page.locator(".token-meta")).to_contain_text("ID " + label)
        expect(page.locator(".weights-grid button")).to_have_count(256)
        expect(page.locator(".evidence-card")).to_have_count(16)
        check_layout(page)
    page.get_by_role("button", name="Show all 256 weights").click()
    expect(page.locator(".weight-row")).to_have_count(256)
    page.locator(".weights-grid button").last.click()
    expect(page).to_have_url(base + "explorer.html#axes/256")
    expect(page.get_by_role("heading", name="Axis 256")).to_be_visible()
    page.get_by_role("link", name="Article", exact=True).click()
    expect(page).to_have_url(base)


def main():
    errors = []
    with local_site() as base, sync_playwright() as pw:
        request = pw.request.new_context()
        check_recipes(request, base)
        request.dispose()
        browser = pw.chromium.launch()
        for width in (1440, 390):
            page = browser.new_page(
                viewport={"width": width, "height": 900},
                is_mobile=width < 500,
                has_touch=width < 500,
                reduced_motion="reduce",
            )
            page.set_default_timeout(8000)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
            page.on(
                "response",
                lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None,
            )
            article(page, base)
            explorer(page, base)
            page.close()
            assert not errors, errors
            print(f"Passed at {width}px")
        browser.close()


if __name__ == "__main__":
    main()
