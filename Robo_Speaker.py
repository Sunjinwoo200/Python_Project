import pyttsx3

speaker = pyttsx3.init()

print("Starting Robo Speaker...")

while True:
    text = input("Enter What You Want to Say: ")

    if text.lower() == "exit":
        speaker.say("Exiting Robo Speaker...")
        print("Exiting Robo Speaker...")        
        break

    speaker.say(text)
    speaker.runAndWait()

speaker.stop()