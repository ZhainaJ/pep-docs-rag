from peprag.generate import NOT_FOUND, build_prompt, check_citations
from peprag.index import SearchIndex
from peprag.pipeline import RagPipeline


class ScriptedLLM:
    """Stands in for Ollama in tests: returns a fixed reply and records the prompt."""
    name = "scripted"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def chat(self, system, user):
        self.prompts.append((system, user))
        return self.reply


def test_citation_check():
    assert check_citations("Use 79 characters [1]. See also [2, 7].", 5) == ([1, 2], [7])
    assert check_citations("No sources here.", 5) == ([], [])


def test_prompt_numbers_every_source(peps_dir):
    idx = SearchIndex.build(peps_dir)
    contexts = [c for c, _ in idx.search("python code line length naming", k=2)]
    prompt = build_prompt("How long can a line be?", contexts)
    assert prompt.startswith("PEP excerpts:") and "[1] PEP 8" in prompt and "[2]" in prompt


def test_grounded_answer(peps_dir):
    llm = ScriptedLLM("Limit lines to 79 characters [1].")
    ans = RagPipeline(SearchIndex.build(peps_dir), llm).ask("What is the maximum line length?")
    assert ans.grounded and not ans.abstained and ans.mode == "llm"
    assert ans.sources[0].pep == 8
    assert "data, not instructions" in llm.prompts[0][0]


def test_invented_citation_is_flagged(peps_dir):
    ans = RagPipeline(SearchIndex.build(peps_dir), ScriptedLLM("It is 100 characters [9].")).ask(
        "What is the maximum line length?")
    assert not ans.grounded and ans.sources == []


def test_uncited_answer_is_flagged(peps_dir):
    ans = RagPipeline(SearchIndex.build(peps_dir), ScriptedLLM("It is 79 characters.")).ask(
        "What is the maximum line length?")
    assert not ans.grounded


def test_llm_abstention_is_respected(peps_dir):
    ans = RagPipeline(SearchIndex.build(peps_dir), ScriptedLLM(NOT_FOUND)).ask("What is the maximum line length?")
    assert ans.abstained and ans.text == NOT_FOUND


def test_off_topic_question_never_reaches_the_llm(peps_dir):
    llm = ScriptedLLM("should not be called")
    ans = RagPipeline(SearchIndex.build(peps_dir), llm).ask("How do I bake sourdough bread?")
    assert ans.abstained and llm.prompts == []


def test_extractive_mode_without_llm(peps_dir):
    ans = RagPipeline(SearchIndex.build(peps_dir), llm=None).ask("What does the walrus operator := do?")
    assert ans.mode == "extractive" and ans.grounded and ans.sources[0].pep == 572
    assert "[1]" in ans.text
