"""REPORT.html: one self-contained page from the same data as REPORT.md."""

import copy
import os
import re
from html.parser import HTMLParser

import pytest

from conftest import GLM_CFG, read_json, tiny_glm
from ptqkit import checkpoint as st
from ptqkit import cli, config, mcp_server, pipeline, report
from ptqkit import verification as verify
from ptqkit.report.html import charts
from ptqkit.storage import Store

VOID = {"meta", "br", "hr"}
SECTIONS = ("summary", "bytes", "groups", "verify", "checks", "scales", "tensors")


class Outline(HTMLParser):
    """Checks that tags nest, and collects what a page is made of."""

    def __init__(self):
        super().__init__()
        self.open, self.misnested, self.tags, self.ids, self.links, self.text = (
            [],
            [],
            [],
            set(),
            [],
            [],
        )

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.tags.append(tag)
        self.ids.add(attributes.get("id"))
        self.links += [value for key, value in attrs if key in ("href", "src")]
        if tag not in VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):  # <circle .../> opens nothing
        self.tags.append(tag)

    def handle_endtag(self, tag):
        if not self.open or self.open.pop() != tag:
            self.misnested.append(tag)

    def handle_data(self, data):
        if data.strip():
            self.text.append(data.strip())


def outline(page):
    parsed = Outline()
    parsed.feed(page)
    assert parsed.misnested == []
    assert parsed.open == []
    return parsed


@pytest.fixture
def glm_report(tmp_path):
    """The data of a passing report of the `mixed` recipe on the toy GLM."""
    src, out = tiny_glm(tmp_path)
    model = config.load_all()["glm5"]
    source, output = st.Checkpoint(Store(), src), st.Checkpoint(Store(), out)
    recipe = model.recipes["mixed"]
    verification = verify.verify(source, output, model, recipe, GLM_CFG)
    checks = {"quant_algo": "MIXED_PRECISION", "nvfp4_modules": 450, "fails": []}
    info = {"tool": "ptqkit test", "device": "cpu"}
    return report.build(
        source, output, model, recipe, GLM_CFG, verification=verification, checks=checks, info=info
    )


def test_page_is_one_self_contained_document(glm_report):
    page = report.render_html(glm_report)
    assert page.startswith("<!doctype html>")
    parsed = outline(page)
    # nothing to run and nothing to fetch: styles are inline and every link is to a section of the page
    assert "script" not in parsed.tags
    assert "link" not in parsed.tags
    assert "img" not in parsed.tags
    assert all(link.startswith("#") for link in parsed.links)
    assert not re.search(r"https?://|@import|url\(", page)
    assert "--accent:" in page  # the packaged stylesheet
    assert set(SECTIONS) <= parsed.ids
    assert {link[1:] for link in parsed.links} == set(SECTIONS)

    text = " | ".join(parsed.text)
    assert "PASS" in text
    assert "bit-wise verification and structure checks" in text
    assert "GLM-5.2 / GLM-5.3" in text
    assert "recipe mixed" in text
    assert "450 modules NVFP4" in text
    assert "9 modules FP8" in text
    for group in (
        "Routed experts (layers 3-77)",
        "Dense MLP (layers 0-2)",
        "MTP layer 78 (draft head)",
    ):
        assert group in text
    assert "model.layers.N.mlp.experts.E.gate_proj.weight_scale_2" in text
    assert "Quantization algorithm the export declares" in text
    assert "MIXED_PRECISION" in text
    assert "100.0000%" in text
    assert "reproduced" in text
    # groups are labelled with their format change, not with bit counts
    bf16, arrow = '<span class="chip d-bf16">BF16</span>', " &rarr; "
    assert f'{bf16}{arrow}<span class="tag quant">NVFP4</span>' in page
    assert f'{bf16}{arrow}<span class="tag quant">FP8</span>' in page
    assert f"{bf16}{arrow}{bf16}" in page  # an unchanged group: the same dtype on both sides
    assert "stored as U8" in text
    assert "stored as F8_E4M3" in text
    assert not re.search(r"\d+\.\d\d &rarr;", page)
    assert f'<span class="formats">{bf16}{arrow}<span class="tag quant">NVFP4</span>' in page
    assert re.search(r"\d\.\d\d bits per parameter on average, 16\.\d\d before", text)
    # the same numbers as the Markdown report
    markdown = report.markdown(glm_report)
    for number in re.findall(r"\| Parameters +\| +([\d,]+)", markdown):
        assert number in text


def test_groups_the_recipe_touched_come_first_and_open(glm_report):
    page = report.render_html(glm_report)
    blocks = re.findall(r"<details class=\"card\"( open=\"open\")?><summary><h3>([^<]+)</h3>", page)
    assert blocks[:2] == [
        (' open="open"', "Routed experts (layers 3-77)"),
        (' open="open"', "Dense MLP (layers 0-2)"),
    ]
    assert all(not is_open for is_open, _ in blocks[2:])
    assert len(blocks) == len(glm_report["by_role"])
    assert page.count('<svg class="range"') == len(
        glm_report["scales"]
    )  # one drawing per scale row


def test_values_from_a_checkpoint_are_escaped(glm_report):
    hostile = copy.deepcopy(glm_report)
    hostile["source"] = 's3://bucket/<script>alert("x")</script>'
    hostile["model"] = "Model <b>bold</b> & co"
    hostile["kinds"][0]["tensor"] = 'layers.N.<img src=x onerror="alert(1)">'
    hostile["verify"]["fails"] = ["nvfp4: <a href='http://evil.example'>click</a>"]
    hostile["info"]["tool"] = "<i>tool</i>"
    page = report.render_html(hostile)
    parsed = outline(page)
    assert "script" not in parsed.tags
    assert "img" not in parsed.tags
    assert "b" not in parsed.tags[: parsed.tags.index("main")]  # the title is text
    assert all(link.startswith("#") for link in parsed.links)
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in page
    assert "Model &lt;b&gt;bold&lt;/b&gt; &amp; co" in page
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in page
    assert "&lt;a href=&#x27;http://evil.example&#x27;&gt;click&lt;/a&gt;" in page


def test_a_failed_report_says_so_at_the_top(tmp_path):
    _, out = tiny_glm(tmp_path)
    other, _ = tiny_glm(
        tmp_path / "other", seed=4
    )  # the same layout with other weights: not the source
    inspection = pipeline.inspect_output(other, out, "mixed")
    assert not inspection.passed
    page = inspection.html
    parsed = outline(page)
    text = " | ".join(parsed.text)
    assert '<div class="hero failed">' in page
    assert "FAIL" in text
    assert f"{len(inspection.failures)} problems, listed below" in text
    assert page.index('class="problems"') < page.index('id="summary"')  # before anything else
    for failure in inspection.failures:
        assert failure.split(",")[0] in text
    assert "not reproduced" in text
    assert "differs" in text
    assert 'class="meter failed"' in page


def test_a_report_without_verification_is_not_called_a_pass(tmp_path):
    src, out = tiny_glm(tmp_path)
    inspection = pipeline.inspect_output(src, out, "mixed", with_verify=False)
    parsed = outline(inspection.html)
    text = " | ".join(parsed.text)
    assert "NOT VERIFIED" in text
    assert "PASS" not in text
    assert "verify" not in parsed.ids
    assert "#verify" not in parsed.links


def test_report_data_of_an_older_version_still_renders(glm_report):
    older = copy.deepcopy(glm_report)
    del older["verify"]["unchanged"]["different_count"]
    del older["verify"]["unchanged"]["missing_or_reshaped_count"]
    assert "bit-identical" in report.render_html(older)


def test_scales_shown_as_powers_of_two_are_drawn_too(tiny_ergo, tmp_path):
    out = str(tmp_path / "out")
    assert cli.main(["-q", "run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4"]) == 0
    with open(os.path.join(out, "mxfp4", "REPORT.html")) as f:
        page = f.read()
    parsed = outline(page)
    text = " | ".join(parsed.text)
    assert "Amazon Ergo" in text
    assert "4 tensors MXFP4" in text
    assert "one expert, 256 inputs each" in text
    scales = read_json(os.path.join(out, "mxfp4", "report.json"))["scales"]
    assert scales[0]["min"].startswith("2^")
    assert page.count('<svg class="range"') == len(scales) == 2
    assert charts.magnitude("2^-10") == pytest.approx(-3.0103, abs=1e-4)
    assert charts.magnitude("0.001") == pytest.approx(-3)
    assert charts.magnitude("0") is None
    assert charts.magnitude("n/a") is None


def test_report_command_writes_the_files_it_is_asked_for(tiny_ergo, tmp_path, capsys):
    out = str(tmp_path / "out")
    assert cli.main(["-q", "run", "--src", tiny_ergo, "--out", out, "--recipe", "mxfp4"]) == 0
    capsys.readouterr()
    report_args = [
        "-q",
        "report",
        "--src",
        tiny_ergo,
        "--ckpt",
        out + "/mxfp4",
        "--recipe",
        "mxfp4",
    ]
    page, data, text = (str(tmp_path / name) for name in ("r.html", "r.json", "r.md"))

    assert cli.main([*report_args, "--html", page]) == 0
    assert capsys.readouterr().out == f"wrote {page}\n"  # the Markdown is not printed as well
    with open(page) as f:
        assert outline(f.read()).text[0] == "PTQ report: Amazon Ergo, recipe mxfp4"

    assert cli.main([*report_args, "--out", text, "--html", page, "--json", data]) == 0
    assert capsys.readouterr().out == f"wrote {text}\nwrote {page}\nwrote {data}\n"
    assert read_json(data)["totals"]["quantized"] == {"mxfp4": 4}
    with open(text) as f:
        assert f.read().startswith("# PTQ report: Amazon Ergo")

    assert cli.main(report_args) == 0
    assert capsys.readouterr().out.startswith("# PTQ report: Amazon Ergo")

    result = mcp_server.report(
        tiny_ergo, out + "/mxfp4", "mxfp4", html=str(tmp_path / "agent.html")
    )
    assert result["ok"]
    assert result["html"] == str(tmp_path / "agent.html")
    assert os.path.isfile(result["html"])
    assert mcp_server.report(tiny_ergo, out + "/mxfp4", "mxfp4")["html"] is None
