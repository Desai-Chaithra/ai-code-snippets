from openai import OpenAI 

client = OpenAI()

class AITutor:
    def __init__(self, subject: str):
        self.subject = subject 
        self.history = [
            {"role":"system","content":f"You are an encouraging, expert AI tutor in {subject}. Use the Socratic method: guide students with leading questions instead of giving direct answers right away."}
        ]

    def interact(self, student_query: str) -> str:
        self.history.append({"role": "user", "content": student_query})
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=self.history,
            temperature=0.5
        )
        
        reply = response.choices[0].message.content
        self.history.append({"role": "assistant", "content": reply})
        return reply
 
    
        