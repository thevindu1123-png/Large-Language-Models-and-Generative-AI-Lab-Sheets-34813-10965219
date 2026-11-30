
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent


SCOPES = ["https://www.googleapis.com/auth/calendar"]
TZ = ZoneInfo("Asia/Colombo")


def get_calendar_service():
    creds = None

    if os.path.exists("token.json"):
        creds = Credentials.from_authorized_user_file(
            "token.json", SCOPES
        )

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                "credentials.json", SCOPES
            )
            creds = flow.run_local_server(port=0)

        with open("token.json", "w") as token:
            token.write(creds.to_json())

    return build("calendar", "v3", credentials=creds)


@tool
def check_today_schedule():
    """Check the user's Google Calendar events for today."""
    service = get_calendar_service()

    now = datetime.now(TZ)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    end = start + timedelta(days=1)

    events_result = service.events().list(
        calendarId="primary",
        timeMin=start.isoformat(),
        timeMax=end.isoformat(),
        singleEvents=True,
        orderBy="startTime"
    ).execute()

    events = events_result.get("items", [])

    if not events:
        return "No events scheduled for today."

    result = []

    for event in events:
        start_time = event["start"].get(
            "dateTime", event["start"].get("date")
        )
        result.append(
            f"{event.get('summary', 'Untitled')} - {start_time}"
        )

    return "\n".join(result)


@tool
def create_calendar_event(title: str, start_time: str, end_time: str,
                         description: str = ""):
    """
    Create a Google Calendar event.
    start_time and end_time must be ISO format.
    Example: 2026-11-30T10:00:00
    """
    service = get_calendar_service()

    start = datetime.fromisoformat(start_time).replace(tzinfo=TZ)
    end = datetime.fromisoformat(end_time).replace(tzinfo=TZ)

    event = {
        "summary": title,
        "description": description,
        "start": {
            "dateTime": start.isoformat(),
            "timeZone": "Asia/Colombo",
        },
        "end": {
            "dateTime": end.isoformat(),
            "timeZone": "Asia/Colombo",
        },
    }

    created_event = service.events().insert(
        calendarId="primary",
        body=event
    ).execute()

    return f"Event created successfully: {created_event.get('htmlLink')}"


tools = [check_today_schedule, create_calendar_event]

llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

agent = create_agent(llm, tools)


print("Google Calendar AI Agent")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        break

    response = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]}
    )

    print("\nAgent:", response["messages"][-1].content, "\n")
