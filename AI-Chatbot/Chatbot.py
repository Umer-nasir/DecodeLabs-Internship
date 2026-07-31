class ChatBot:
    def __init__(self):
        self.responses = {
            "hello": "Hi there! How can I help you?",
            "hi": "Hello! What can I do for you today?",
            "hey": "Hey! How's it going?",
            "bye": "Goodbye! Have a great day.",
            "goodbye": "See you later! Take care.",
            "exit": "Ending our chat now. Bye!",
            "name": "I'm a simple chatbot built in Python.",
            "who are you": "I'm a chatbot created as part of an internship project.",
            "how are you": "I'm just a program, but I'm running well! How about you?",
            "thanks": "You're welcome!",
            "thank you": "No problem, happy to help!",
            "help": "I can chat with you about simple things. Try saying hello, bye, or asking my name.",
            "what can you do": "Right now I can respond to a few basic greetings and questions.",
            "weather": "I can't check live weather yet, but that's a great feature to add!",
            "time": "I don't have access to the real time right now, sorry!",
            "joke": "Why did the programmer quit his job? Because he didn't get arrays!",
            "sorry": "No worries at all!",
            "yes": "Great, glad to hear that!",
            "no": "That's okay, let me know if there's anything else.",
            "love": "That's sweet of you to say!",
            "python": "Python is a great language \u2014 that's what I'm built in!",
            "internship": "This chatbot is one of the tasks from my Auspify internship."
        }

    def get_response(self, user_input):
        x = " " + user_input.lower() + " "
        for i in self.responses:
            if " " + i + " " in x:
                return self.responses[i]
        return "I don't understand"
        

bot = ChatBot()
print("Bot: Hello! How can I assist you?")
while True:
    x = input("You: ")
    if x.lower() == "exit":
        print("Bot: Goodbye!")
        break
    response = bot.get_response(x)
    print("Bot: ", response)
    
