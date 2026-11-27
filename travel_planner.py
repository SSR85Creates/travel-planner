import os

from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Task

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
model_name = os.getenv("MODEL")

if not api_key:
    raise ValueError("OPENAI_API_KEY is missing from the .env file.")

if not model_name:
    raise ValueError("MODEL is missing from the .env file.")

city = input("Which city? ").strip()

if not city:
    raise ValueError("Please enter a city.")

llm = LLM(model=model_name)

planner = Agent(
    role="Local Travel Planner",
    goal="Recommend exactly three worthwhile places to visit in the requested city.",
    backstory=(
        "You help travelers plan practical city visits. "
        "You give concise suggestions and explain why each place is worth visiting."
    ),
    llm=llm,
    verbose=True,
)

task = Task(
    description=(
        "For {city}, suggest exactly 3 places to visit. "
        "Give each place a short, useful reason. "
        "Do not include a fourth place."
    ),
    expected_output=(
        "A numbered list containing exactly 3 items. "
        "Each item must include a place name and one brief reason to visit."
    ),
    agent=planner,
)

crew = Crew(agents=[planner], tasks=[task])

result = crew.kickoff(inputs={"city": city})
print(result)