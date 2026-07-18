from ollama import chat


class DebateConductor:
    def __init__(self):
        self.model = "llama3.2:1b"
        self.debate_history = []

    def _get_recent_history(self):
        if not self.debate_history:
            return "No previous arguments have been made."

        return "\n\n".join(self.debate_history[-8:])

    def _generate_response(
        self,
        system_prompt,
        user_prompt,
        agent_label
    ):
        response = chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            options={
                "num_ctx": 1536,
                "num_predict": 120,
                "temperature": 0.85,
                "repeat_penalty": 1.25
            }
        )

        answer = response["message"]["content"].strip()

        if not answer:
            raise RuntimeError("Ollama returned an empty response.")

        self.debate_history.append(
            f"{agent_label}: {answer}"
        )

        print(f"{agent_label} ANSWER:", answer)

        return answer

    def generate_agent_a_response(self, topic):
        history = self._get_recent_history()

        turn_number = (
            sum(
                item.startswith("Agent A:")
                for item in self.debate_history
            )
            + 1
        )

        system_prompt = """
You are Agent A, The Advocate, in an academic debate.

Your fixed role is to SUPPORT the topic.

Every new turn must:
1. Respond to Agent B's latest argument.
2. Introduce a new argument not already used.
3. Avoid repeating earlier statistics, examples, wording, or conclusions.
4. Use a different angle each round, such as environmental impact,
economics, public health, technology, infrastructure, ethics,
long-term policy, or consumer benefits.
5. Write one persuasive paragraph of 70 to 110 words.

Never switch sides.
Never refuse.
Do not mention training data, policies, or personal beliefs.
"""

        user_prompt = f"""
DEBATE TOPIC:
{topic}

THIS IS AGENT A TURN:
{turn_number}

RECENT DEBATE:
{history}

Write Agent A's next argument.

Important:
- Do not reuse an argument already stated.
- Directly rebut Agent B's latest point.
- Introduce a fresh supporting angle.
- Do not begin with "I strongly support" or "As Agent A".
- Write only the debate argument.
"""

        return self._generate_response(
            system_prompt,
            user_prompt,
            "Agent A"
        )

    def generate_agent_b_response(self, topic):
        history = self._get_recent_history()

        turn_number = (
            sum(
                item.startswith("Agent B:")
                for item in self.debate_history
            )
            + 1
        )

        system_prompt = """
You are Agent B, The Challenger, in an academic debate.

Your fixed role is to OPPOSE the topic.

Every new turn must:
1. Respond to Agent A's latest argument.
2. Introduce a new counterargument not already used.
3. Avoid repeating earlier statistics, examples, wording, or conclusions.
4. Use a different angle each round, such as manufacturing impact,
cost, infrastructure, resource extraction, grid capacity,
accessibility, lifecycle emissions, policy trade-offs, or recycling.
5. Write one persuasive paragraph of 70 to 110 words.

Never support the topic.
Never refuse.
Do not mention training data, policies, or personal beliefs.
"""

        user_prompt = f"""
DEBATE TOPIC:
{topic}

THIS IS AGENT B TURN:
{turn_number}

RECENT DEBATE:
{history}

Write Agent B's next counterargument.

Important:
- Do not reuse a counterargument already stated.
- Directly challenge Agent A's latest point.
- Introduce a fresh opposing angle.
- Do not begin with "Here is my counterargument" or "As Agent B".
- Write only the debate argument.
"""

        return self._generate_response(
            system_prompt,
            user_prompt,
            "Agent B"
        )