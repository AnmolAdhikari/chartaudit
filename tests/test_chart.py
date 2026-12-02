import matplotlib.pyplot as plt
import numpy as np
import pytest

import chartaudit as ca


def bar(values, ylim=None, horizontal=False):
    fig, ax = plt.subplots()
    labels = [str(i) for i in range(len(values))]
    (ax.barh if horizontal else ax.bar)(labels, values)
    if ylim is not None:
        (ax.set_xlim if horizontal else ax.set_ylim)(*ylim)
    return fig, ax


# ---------------------------------------------------------------- lie factor
def test_honest_bar_chart_has_lie_factor_one():
    fig, ax = bar([98, 102])
    assert ca.lie_factor(ax) == pytest.approx(1.0)
    assert not ca.check(fig).has_issue("lie_factor")


def test_truncated_axis_lie_factor_matches_hand_calculation():
    fig, ax = bar([98, 102], ylim=(95, 104))
    # visual: (7 - 3) / 3 = 1.333 ; data: (102 - 98) / 98 = 0.0408
    expected = ((7 - 3) / 3) / ((102 - 98) / 98)
    assert ca.lie_factor(ax) == pytest.approx(expected)
    report = ca.check(fig)
    assert report.has_issue("lie_factor") and not report.ok


def test_horizontal_bars():
    fig, ax = bar([50, 60, 70], ylim=(45, 75), horizontal=True)
    assert ca.lie_factor(ax) == pytest.approx(((25 - 5) / 5) / ((70 - 50) / 50))
    assert "x-axis starts at 45" in str(ca.check(fig))


def test_invisible_bar_is_infinite():
    fig, ax = bar([10, 50], ylim=(20, 60))
    assert ca.lie_factor(ax) == float("inf")
    assert "invisible" in ca.check(fig).errors[0].message


def test_clipped_top_understates():
    fig, ax = bar([10, 100], ylim=(0, 50))
    assert ca.lie_factor(ax) < 1
    assert "clipped" in str(ca.check(fig))


def test_negative_bars():
    fig, ax = bar([-98, -102], ylim=(-104, -95))
    assert ca.lie_factor(ax) == pytest.approx(((7 - 3) / 3) / ((102 - 98) / 98))


def test_skipped_cases():
    fig, ax = plt.subplots()
    ax.bar(["a", "b"], [1, 2])
    ax.bar(["a", "b"], [1, 1], bottom=[1, 2])  # stacked
    ax.set_yscale("linear")
    assert ca.lie_factor(ax) == pytest.approx(1.0)  # first series only
    fig2, ax2 = bar([10, 100])
    ax2.set_yscale("log")
    assert ca.lie_factor(ax2) is None
    fig3, ax3 = bar([-5, 5])
    assert ca.lie_factor(ax3) is None
    fig4, ax4 = plt.subplots()
    ax4.plot([1, 2, 3])
    assert ca.lie_factor(ax4) is None


# ------------------------------------------------------------ data-ink ratio
def test_data_ink_ratio_bounds_and_restores_visibility():
    fig, ax = plt.subplots()
    ax.plot(np.arange(10), np.arange(10) ** 2)
    ax.grid(True)
    before = [a.get_visible() for a in (ax.xaxis, ax.yaxis, ax.patch, *ax.spines.values())]
    ratio = ca.data_ink_ratio(fig)
    assert 0 < ratio < 1
    after = [a.get_visible() for a in (ax.xaxis, ax.yaxis, ax.patch, *ax.spines.values())]
    assert before == after


def test_removing_chartjunk_raises_ratio():
    x = np.linspace(0, 10, 50)
    fig1, ax1 = plt.subplots()
    ax1.plot(x, np.sin(x))
    ax1.grid(True, color="black")
    ax1.set_facecolor("#dddddd")
    fig2, ax2 = plt.subplots()
    ax2.plot(x, np.sin(x))
    ax2.spines[["top", "right"]].set_visible(False)
    assert ca.data_ink_ratio(fig2) > ca.data_ink_ratio(fig1) + 0.2
    tips = str(ca.check(fig1))
    assert "gridlines" in tips and "background" in tips


def test_empty_figure_ratio_is_nan():
    fig = plt.figure()
    assert np.isnan(ca.data_ink_ratio(fig))


# ------------------------------------------------------------- other checks
def test_dual_axis():
    fig, ax = plt.subplots()
    ax.plot([1, 2, 3])
    ax.twinx().plot([3, 2, 1])
    r = ca.check(fig, data_ink=False)
    assert r.has_issue("dual_axis")
    assert sum(i.code == "dual_axis" for i in r.issues) == 1


def test_side_by_side_subplots_are_not_dual_axis():
    fig, (a, b) = plt.subplots(1, 2, sharex=True)
    a.plot([1, 2])
    b.plot([2, 1])
    assert not ca.check(fig, data_ink=False).has_issue("dual_axis")


def test_three_d_pie_and_colormap():
    fig = plt.figure()
    ax3 = fig.add_subplot(1, 3, 1, projection="3d")
    ax3.plot([0, 1], [0, 1], [0, 1])
    pie = fig.add_subplot(1, 3, 2)
    pie.pie([1] * 7)
    img = fig.add_subplot(1, 3, 3)
    im = img.imshow(np.random.rand(4, 4), cmap="jet")
    fig.colorbar(im, ax=img)
    r = ca.check(fig, data_ink=False)
    for code in ("three_d", "pie_slices", "rainbow_colormap"):
        assert r.has_issue(code), code


def test_missing_labels_and_twin_hidden_axis():
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    ax.set_xlabel("time")
    r = ca.check(fig, data_ink=False)
    assert [i.message for i in r.issues if i.code == "missing_axis_label"] == ["chart: no y axis label."]


def test_scatter_runs_anscombe_checks():
    x, y = ca.load_anscombe()["IV"]
    fig, ax = plt.subplots()
    ax.scatter(x, y)
    r = ca.check(fig, data_ink=False)
    assert r.has_issue("high_leverage")
    assert not ca.check(fig, data_ink=False, scatter_data=False).has_issue("high_leverage")


def test_single_axes_input_and_raise():
    fig, ax = bar([98, 102], ylim=(95, 104))
    r = ca.check(ax)
    assert r.metrics["axes"] == 1
    with pytest.raises(ca.ChartAuditError, match="lie_factor"):
        r.raise_for_issues()
    clean_fig, clean_ax = bar([1, 2])
    clean_ax.set_xlabel("x")
    clean_ax.set_ylabel("y")
    assert ca.check(clean_fig).raise_for_issues(strict=True).ok


def test_to_dict_is_json_serialisable():
    import json

    fig, _ = bar([98, 102], ylim=(95, 104))
    json.dumps(ca.check(fig).to_dict())
