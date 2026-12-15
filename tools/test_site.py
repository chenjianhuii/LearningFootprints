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


def check_opening(page, data):
    loc = page.locator
    expect(loc("#opening-title")).to_have_text("Steering learning with a single interpretable unit")
    expect(loc("#opening-title em")).to_have_text("a single interpretable unit")
    expect(loc("#opening + details")).to_have_count(0)
    expect(loc("#edited-title")).to_have_text("Unit 199")
    expect(loc("#opening .edited mark")).to_have_text("how many")
    expect(loc("#digits")).to_be_hidden()
    loc("#steer-rate").press("Home")
    expect(loc("#steer-rate")).to_have_attribute("aria-valuetext", "1×")
    loc("#steer-sign").press("ArrowLeft")
    expect(loc("#opening .edited .run-head span")).to_have_text("−1×")
    loc("#opening .stops button").last.click()
    expect(loc("#steer-sign")).to_have_value("1")
    assert data["rates"] == [1, 5, 10, 50, 100]
    for unit, tab, expected in [(199, 0, "how many"), (256, 1, "+"), (60, 2, "3"), (20, 2, "5")]:
        loc("#behaviors button").nth(tab).click()
        if tab == 2:
            loc("#digits button").nth(int(unit == 20)).click()
        example = data["examples"][str(unit)]
        assert loc("#steer-prefix").text_content() == example["prefix"]
        assert example["control"] != unit
        for random in (False, True):
            loc("#unit-choice button").nth(int(random)).click()
            label = f"Random {example['control']:03d}" if random else f"Unit {unit:03d}"
            expect(loc("#edited-title")).to_have_text(label)
            for i, rate in enumerate(data["rates"]):
                loc("#steer-rate").fill(str(i))
                runs = example["runs"][str(rate)]
                for j, sign in enumerate(("-", "+")):
                    loc("#steer-sign").fill(str(j))
                    key = ("random" if random else "") + sign
                    pair = [runs["ordinary"], runs[key]]
                    assert loc("#opening .run pre").all_text_contents() == [x["text"] for x in pair]
                    assert loc("#opening .next-prob b").all_text_contents() == [
                        f"{x['p']:.2%}" for x in pair
                    ]
                    assert loc("#opening .run pre").evaluate_all(
                        """([l, r]) => l.getBoundingClientRect().right < r.getBoundingClientRect().left
                        && [l, r].every(e => e.scrollWidth <= e.clientWidth && e.scrollHeight <= e.clientHeight)"""
                    )
            if not random:
                expect(loc("#opening .edited mark")).to_have_text(expected)
        check_layout(page)
    loc("#behaviors button").first.click()
    loc("#unit-choice button").first.click()


def article(page, base):
    page.goto(base)
    loc = page.locator

    def choose(fig, label):
        button = loc(f"#fig{fig}").get_by_role("button", name=label, exact=True)
        button.click()
        expect(button).to_have_attribute("aria-pressed", "true")

    for i in (1, 2, 3, 5, 7, 8, 9, 10):
        expect(loc(f"#fig{i} .viz button").first).to_be_attached()
    check_layout(page)
    check_opening(page, page.request.get(base + "article/opening.json").json())

    expect(loc("#training-modes svg[role=img]")).to_have_count(3)
    expect(loc(".mode-lanes mark")).to_have_text(["5", "5", "5"])
    expect(loc("#footprint .math-line .katex")).to_have_count(5)
    expect(loc("#footprint > details")).to_have_count(0)
    expect(loc("#views svg[role=img]")).to_have_count(2)
    probes = page.request.get(base + "article/footprint.json").json()["probes"]
    expect(loc("#views tbody tr")).to_have_count(6)
    for row, probe in zip(loc("#views tbody tr").all(), probes, strict=True):
        before, after = probe["before"], probe["after"]
        assert row.locator("code").text_content() == probe["prefix"] + probe["token"]
        assert row.locator("td").all_text_contents()[1:] == [
            f"{before:.2%}",
            f"{after:.2%}",
            f"{(after - before) * 100:+.2f} pp".replace("-", "−"),
        ]
    expect(loc("#summary")).to_have_text("Key Findings")
    expect(loc(".findings > li > h4")).to_have_text(
        [f"Learning footprints are {name}" for name in ("predictable", "interpretable", "steerable")]
    )
    expect(loc(".findings > li > figure:last-child")).to_have_count(3)
    assert "Figure " not in loc(".findings").inner_text()
    expect(loc("#finding-predictable td button")).to_have_count(32)
    loc("#finding-predictable select").select_option(label="Code")
    assert loc("#fig1 select").evaluate("e => e.selectedIndex") == 0
    loc("#finding-interpretable select").select_option(label="006")
    loc("#finding-interpretable summary").click()
    expect(loc("#finding-interpretable .label-box a")).to_contain_text("Unit 006")
    expect(loc("#fig7 .label-box")).not_to_have_attribute("open", "")
    loc("#finding-steerable .rates select").select_option(label="100×")
    expect(loc("#finding-steerable .annotation")).to_contain_text("+79.072")
    assert loc("#fig9 .rates select").evaluate("e => e.selectedIndex") == 0
    loc("#finding-steerable input").press("Home")
    expect(loc("#finding-steerable output")).to_have_text("Step 0")
    expect(loc("#fig9 output")).to_have_text("Step 20")
    expect(loc(".unit-link")).to_have_attribute("href", "./explorer.html")
    if page.viewport_size["width"] > 1120:
        loc(".basis").hover()
    else:
        loc(".basis").tap()
    expect(loc("#basis-note")).to_be_visible()
    page.keyboard.press("Escape")
    expect(loc("#basis-note")).to_be_hidden()
    assert loc(".rail nav a").evaluate_all(
        "links => links.every(a => document.getElementById(a.hash.slice(1)))"
    )
    expect(loc(".rail nav ul ul a")).to_have_count(loc(".text h3").count())
    loc("#contents summary").click()
    loc('#contents a[href="#general"]').click()
    expect(loc("#general")).to_be_in_viewport()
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
    expect(loc("#fig3 .annotation")).to_contain_text("Frozen 0.024")
    choose(3, "Readout")
    expect(loc("#fig3 .annotation")).to_contain_text("Frozen 0.786")
    choose(3, "Representation")
    expect(loc("#fig3 .annotation")).to_contain_text("Frozen 0.015")
    choose(3, "Total")
    loc("#which-stage").press("Home")
    expect(loc("#fig3 output")).to_have_text("Base")
    loc("#fig3 select").select_option(index=1)
    expect(loc("#fig3 .annotation")).to_contain_text("Relative error")
    loc("#rank").press("End")
    expect(loc("#fig4 output")).to_have_text("256 axes")
    expect(loc("#fig4 .rank-summary")).to_contain_text("96.73%")
    expect(loc("#fig4 button")).to_have_count(0)
    expect(loc("#directions polyline")).to_have_count(9)
    expect(loc("#directions .counts .legend")).to_contain_text("Varimax 190")
    loc("#match-rank").press("Home")
    expect(loc("#directions .counts .legend")).to_contain_text("ICA 7")
    loc("#match-rank").press("End")
    expect(loc("#directions .counts .legend")).to_contain_text("ICA 96")
    expect(loc("#directions .coverage .legend")).to_contain_text("ICA 94.00%")
    expect(loc("#directions .coverage .legend")).to_contain_text("Varimax 82.17%")
    expect(loc("#directions .sweep .legend")).to_contain_text("ICA 43")
    loc("#match-cutoff").press("Home")
    expect(loc("#directions .sweep .legend")).to_contain_text("Varimax 190")
    loc("#match-cutoff").fill("28")
    expect(loc("#directions .sweep .legend")).to_contain_text("ICA 24")
    expect(loc("#directions .sweep .legend")).to_contain_text("Varimax 5")
    expect(loc("#directions .counts .legend")).to_contain_text("ICA 96")
    expect(loc("#fig5 .annotation")).to_contain_text("94.00%")
    choose(5, "All")
    expect(loc("#fig5 .annotation")).to_contain_text("98.18%")
    loc("#fig5 input").fill("75")
    loc("#fig5 input").press("Tab")
    expect(loc("#fig5 .unit-detail a")).to_have_attribute("href", "./explorer.html#axes/075")
    expect(loc("#fig6 .confidence-bar span")).to_have_count(3)
    expect(loc("#fig7 .mode button")).to_have_count(2)
    loc("#fig7 select").select_option(label="006")
    choose(7, "Equal-norm activations")
    first = loc("#fig7 .excerpts a").first.get_attribute("href")
    choose(7, "Target influence")
    assert loc("#fig7 .excerpts a").first.get_attribute("href") != first
    loc("#fig7 summary").click()
    expect(loc("#fig7 .label-box a")).to_contain_text("Unit 006")
    expect(loc("#fig7 .excerpts a")).to_have_count(8)

    expect(loc(".derivation")).to_have_count(5)
    expect(loc(".derivation[open]")).to_have_count(0)
    for step in loc(".derivation").all():
        step.locator("summary").click()
        expect(step.locator(".katex")).to_have_count(step.locator(".math-line,.math-inline").count())
        page.evaluate("document.fonts.ready")
        assert step.evaluate(
            "s => [...s.querySelectorAll('p,.math-line')].every(e => e.scrollWidth <= e.clientWidth + 1)"
        )
        step.locator("summary").click()
    expect(loc("#film video")).to_have_count(0)
    expect(loc("#film .circuit")).to_be_visible()
    expect(loc("#film .unit-effects")).to_be_visible()
    loc("#film .chapters button").last.click()
    expect(loc("#film .effect-plot polyline")).to_have_count(4)
    expect(loc("#film .effect-plot")).to_be_visible()
    expect(loc("#film .unit-effects")).to_be_hidden()
    expect(loc("#film .lesson-math")).to_contain_text("λ")
    loc("#film .lesson-replay").click()
    page.wait_for_function("Number(document.querySelector('#film input').value) > 0.1")
    expect(loc("#film .lesson-play")).to_have_text("Pause")
    loc("#film .lesson-play").click()
    loc("#film input").fill("13")
    expect(loc("#film output")).to_have_text("0:13 / 0:16")
    loc("#film .chapters button").first.click()
    expect(loc("#film .unit-effects")).to_be_visible()
    expect(loc("#film .lesson-play")).to_have_text("Play")
    check_layout(page)

    expect(loc("#fig8 td button")).to_have_count(56)
    expect(loc("#fig8 select")).to_have_count(2)
    expect(loc("#fig8 .same-target")).to_contain_text("78.93%")
    expect(loc("#fig8 .same-target")).to_contain_text("63.23%")
    for component, target, value, size in (
        ("Total", "Finite SGD target", "98.96%", 74),
        ("Total", "First-order target", "98.92%", 100),
        ("Representation", "First-order target", "99.33%", 100),
        ("Representation", "Finite SGD target", "99.18%", 74),
    ):
        loc("#fig8 .part-pick select").select_option(label=component)
        loc("#fig8 .options select").select_option(label=target)
        expect(loc("#fig8 .annotation b").first).to_contain_text(value)
        expect(loc("#fig8 .annotation")).to_contain_text(f"{size} test positions")
        expect(loc("#fig8 .grid")).to_contain_text("Pretrain")
    loc('#fig8 [data-cell="5,6"]').click()
    expect(loc("#fig8 .annotation b").first).to_contain_text("30.29%")
    check_layout(page)
    expect(loc("#intervene")).to_have_text("Steering the training process")
    expect(loc("#intervene + p + p + .formula + #fig9")).to_have_count(1)
    expect(loc("#intervene + p + p")).to_contain_text("20 SGD steps")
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

    expect(loc("#write + #related-work + #limits")).to_have_count(1)
    expect(loc("#takeaways, #reading-list, .explore-end")).to_have_count(0)
    expect(loc("#related-work h3")).to_have_count(3)
    papers = loc('#related-work a[href^="https://"][title]')
    assert len(set(papers.evaluate_all("links => links.map(a => a.href)"))) == 21
    for fragment in ("related-work", "development", "interactions", "shared-effects"):
        loc("#contents summary").click()
        loc(f'#contents a[href="#{fragment}"]').click()
        expect(loc("#" + fragment)).to_be_in_viewport()
    loc('#shared-effects ~ p a[href="#fig9"]').click()
    expect(loc("#fig9")).to_be_in_viewport()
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
