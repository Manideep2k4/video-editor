from editor.agent import RuleBasedPlanner, run_agent


def test_agent_applies_planned_tools_in_order(edl, index):
    result = run_agent(
        "cut the dead air, remove fillers, add captions and make it a reel",
        edl,
        {"v1": index},
        RuleBasedPlanner(),
    )
    assert [s.tool for s in result.steps] == [
        "cut_silence",
        "remove_fillers",
        "add_captions",
        "set_aspect",
    ]
    assert all(s.status == "applied" for s in result.steps)
    assert result.edl.output.aspect == "9:16"
    assert result.edl.captions
    assert result.edl.duration_s < edl.duration_s
    assert result.edl.version == edl.version + 4  # one version per applied patch


def test_agent_asks_when_it_cannot_map_the_intent(edl, index):
    result = run_agent("make it pop", edl, {"v1": index}, RuleBasedPlanner())
    assert result.steps == []
    assert result.clarification
    assert result.edl == edl


def test_tool_with_nothing_to_do_is_a_no_change_step(edl, index):
    index.silences = []
    result = run_agent("cut the silences", edl, {"v1": index}, RuleBasedPlanner())
    assert [s.status for s in result.steps] == ["no_change"]
    assert result.edl.version == edl.version
