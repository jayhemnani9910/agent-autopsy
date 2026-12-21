from agent_autopsy.provenance import extract_facts, introducers, ranked_parents
from agent_autopsy.schema import Step


def steps(*contents):
    return [Step(i, f"A{i}", c) for i, c in enumerate(contents)]


def test_extracts_urls_paths_numbers_quotes_and_names():
    facts = extract_facts(
        "The Eiffel Tower is 330 m tall, see https://en.wikipedia.org/wiki/Eiffel_Tower. "
        'Saved to data/out/result.csv, total 1,234,567 and "Carrier Pigeon".'
    )
    assert facts == {
        "url:https://en.wikipedia.org/wiki/eiffel_tower",
        "path:data/out/result.csv",
        "num:330",
        "num:1234567",
        "quote:carrier pigeon",
        "name:carrier pigeon",
        "name:eiffel tower",
    }


def test_skips_single_digits_and_sentence_starts():
    assert extract_facts("Step 1: Let It run. Then we stop at 0 or 7.") == set()


def test_url_trailing_punctuation_and_bare_filenames():
    assert extract_facts("Read notes.txt from http://x.org/a?b=1.") == {
        "path:notes.txt",
        "url:http://x.org/a?b=1",
    }


def test_numbers_match_with_or_without_thousands_separators_but_not_inside_others():
    s = steps("Population is 12,500.", "It has 12500 people", "Code 125000 and 3.125")
    assert introducers(s, 1) == {0: ["num:12500"]}
    assert introducers(s, 2) == {}  # 125000 and 3.125 are different numbers


def test_introducer_is_the_first_step_with_the_fact():
    s = steps(
        "Search https://example.com/page for the Blue Whale",
        "Found: the Blue Whale weighs 150 tonnes",
        "Repeating: Blue Whale weighs 150 tonnes",
        "Final answer: the Blue Whale weighs 150 tonnes, per https://example.com/page",
    )
    assert introducers(s, 3) == {
        0: ["name:blue whale", "url:https://example.com/page"],
        1: ["num:150"],
    }


def test_facts_from_the_task_are_not_introduced_by_any_step():
    s = steps("Look up the Blue Whale", "The Blue Whale weighs 150 tonnes", "Answer: 150")
    assert introducers(s, 2, task="How heavy is the Blue Whale?") == {1: ["num:150"]}
    assert introducers(s, 1, task="How heavy is the Blue Whale?") == {}


def test_paths_track_files_across_steps():
    s = steps("Wrote output to ./build/report.json", "Opened ./build/report.json, value 42")
    assert introducers(s, 1) == {0: ["path:./build/report.json"]}


def test_ranked_parents_most_facts_then_closest():
    s = steps(
        "Facts: 111 and 222",  # two facts
        "Also 333",  # one fact
        "Again 444",  # one fact, closer
        "Use 111, 222, 333 and 444",
    )
    assert ranked_parents(s, 3) == [0, 2, 1]
    assert ranked_parents(s, 3, limit=1) == [0]
