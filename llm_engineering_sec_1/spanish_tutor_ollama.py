import ollama

class SpanishTutor:
    def __init__(self, model_name: str="llama3,2"):
        self.model_name = model_name
        self.system_prompt=(
            "You are an encouraging, structured Spanish Language Tutor."
            "Guidelines:\n"
            "1.Respond primarily in Spanish suitable for an intermediate learner.\n"
            "2.If the user makes a grammar or vocabulary mistake, gently correct it first in English inside a block tagged.]\n"
            "3. Continue the natural conversation in Spanish.\n"
            "4. Keep responses under 4 sentences."
        )

        self.history = [{"role":"system", "content":self.system_prompt}]

    def chat(self, user_input: str) -> str:
        self.history.append({"role":"user","content":user_input})

        # invoke local LLm with parameters tuned for conversation
        response = ollama.chat(
            model=self.model_name,
            messages=self.history,
            options={
                "temperature":0.5,
                "num_ctx":4096,
                "repeat_penalty":1.15
            }
        )

        reply = response['message']['content']
        self.history.append({"role":"assistant","content":reply})
        return reply


# interactive demo execution

if __name__ == "__main__":
    tutor = SpanishTutor(model_name="llama3.2")

    print("--- Spanish Tutor Initialized (Type 'exit' to stop) ---")

    # pre-simulated conversation turn
    simulated_inputs = [
        "Hola! Yo querer aprender espanol contigo hoy.",
        "Gracias"
    ]

    for input_text in simulated_inputs:
        print(f"\nUser:{input_text}")
        output=tutor.chat(input_text)
        print(f"Tutor:\n{output}")