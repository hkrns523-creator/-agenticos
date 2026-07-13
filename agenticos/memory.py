from collections import deque


class ConversationMemory:

    def __init__(self, max_history=5):
        self.history = deque(maxlen=max_history)

    def add(self, question, answer):
        self.history.append({
            "question": question,
            "answer": answer
        })

    def get_context(self):

        if not self.history:
            return ""

        context = []

        for chat in self.history:
            context.append(
                f"User: {chat['question']}\n"
                f"Assistant: {chat['answer']}"
            )

        return "\n\n".join(context)

    def clear(self):
        self.history.clear()