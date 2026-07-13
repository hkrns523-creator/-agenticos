from memory import ConversationMemory


def test_empty_memory_returns_empty_context():
    mem = ConversationMemory()
    assert mem.get_context() == ""


def test_add_and_retrieve():
    mem = ConversationMemory()
    mem.add("What is AHU-01?", "It's an air handling unit.")
    context = mem.get_context()
    assert "What is AHU-01?" in context
    assert "It's an air handling unit." in context


def test_rolling_window_drops_oldest():
    mem = ConversationMemory(max_history=2)
    mem.add("Q1", "A1")
    mem.add("Q2", "A2")
    mem.add("Q3", "A3")
    context = mem.get_context()
    assert "Q1" not in context  # oldest entry should have been evicted
    assert "Q2" in context
    assert "Q3" in context


def test_clear():
    mem = ConversationMemory()
    mem.add("Q1", "A1")
    mem.clear()
    assert mem.get_context() == ""
