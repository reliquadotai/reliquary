from reliquary.lora_rl.cooldown import PromptBook
from reliquary.lora_rl.registry_rl import MixSchedule


def test_a_group_is_solved_hard_or_signal():
    book = PromptBook()
    assert book.record("math", 1, [1.0, 1.0, 1.0]) == "solved"
    assert book.record("math", 2, [0.0, 0.0, 0.0]) == "hard"
    assert book.record("math", 3, [0.5, 0.5]) == "hard", "the same reward everywhere is no signal"
    assert book.record("math", 4, [0.0, 1.0, 0.0]) == "signal"
    assert book.record("math", 5, [1.0]) is None
    assert not book.ready("math", 1)
    assert all(book.ready("math", i) for i in (2, 3, 4, 5))
    assert book.counts == {"solved": 1, "hard": 2, "signal": 1}


def test_the_book_survives_a_restart(tmp_path):
    path = tmp_path / "prompt-book.json"
    book = PromptBook(path)
    book.record("math", 1, [1.0, 1.0])
    book.cursor["math"] = 7
    book.save()
    again = PromptBook(path)
    assert not again.ready("math", 1) and again.cursor == {"math": 7}


def test_each_pass_walks_the_whole_env_less_its_solved_prompts():
    book = PromptBook()
    schedule = MixSchedule({"a": 10}, {"a": 1.0}, seed=1)
    first = [i for _, i in schedule.batch(0, 10, book=book)]
    assert sorted(first) == list(range(10)), "the first pass draws every prompt once"
    for i in first:
        book.record("a", i, [1.0, 1.0] if i < 4 else [0.0, 0.0] if i < 7 else [0.0, 1.0])
    second = [i for _, i in schedule.batch(1, 6, book=book)]
    assert sorted(second) == list(range(4, 10)), "the next pass: the hard and the signal ones, the solved never"


def test_an_env_with_all_its_prompts_solved_leaves_its_slots_to_the_others():
    book = PromptBook()
    schedule = MixSchedule({"a": 3, "b": 50}, {"a": 0.9, "b": 0.1}, seed=2)
    for i in range(3):
        book.record("a", i, [1.0, 1.0])
    assert {name for name, _ in schedule.batch(1, 16, book=book)} == {"b"}


def test_a_mix_with_all_prompts_solved_still_draws():
    book = PromptBook()
    schedule = MixSchedule({"a": 2}, {"a": 1.0}, seed=0)
    for i in range(2):
        book.record("a", i, [1.0, 1.0])
    assert len(schedule.batch(1, 4, book=book)) == 4


def test_without_a_book_the_schedule_is_unchanged():
    schedule = MixSchedule({"math": 1000, "code": 1000}, {"math": 0.8, "code": 0.2})
    assert schedule.batch(5, 32) == schedule.batch(5, 32, book=None)


def test_a_prompt_waiting_for_its_result_is_drawn_after_the_others():
    book = PromptBook()
    schedule = MixSchedule({"a": 6}, {"a": 1.0}, seed=0)
    first = {i for _, i in schedule.batch(0, 3, book=book)}
    second = {i for _, i in schedule.batch(1, 3, book=book)}
    assert not first & second and first | second == set(range(6)), "in flight: the others first"
    for i in first:
        book.record("a", i, [0.0, 1.0])
    assert {i for _, i in schedule.batch(2, 3, book=book)} == first, "back once its result is in"
    assert len(schedule.batch(3, 3, book=book)) == 3, "nothing else ready: an in-flight prompt is drawn anyway"


def test_an_env_whose_prompts_are_all_in_flight_leaves_its_slots_to_the_others():
    book = PromptBook()
    schedule = MixSchedule({"a": 2, "b": 500}, {"a": 0.9, "b": 0.1}, seed=3)
    first = schedule.batch(0, 8, book=book)
    flying = {i for name, i in first if name == "a"}
    assert flying == {0, 1}
    again = [i for name, i in schedule.batch(1, 8, book=book) if name == "a"]
    assert again == [], "a's two prompts wait for their results: b takes the slots"
    for i in flying:
        book.record("a", i, [0.0, 1.0])
    assert any(name == "a" for name, _ in schedule.batch(2, 8, book=book))
