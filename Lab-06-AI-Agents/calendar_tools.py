from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from langchain_core.tools import tool

BASE_DIR = Path(__file__).resolve().parent

CREDENTIALS_PATH = BASE_DIR / "credentials.json"
TOKEN_PATH = BASE_DIR / "token.json"

TIMEZONE = "Asia/Colombo"

SCOPES = [
    "https://www.googleapis.com/auth/calendar.events"
]
def get_calendar_service():

    creds = None

    if TOKEN_PATH.exists():

        creds = Credentials.from_authorized_user_file(
            str(TOKEN_PATH),
            SCOPES
        )

    if not creds or not creds.valid:

        if creds and creds.expired and creds.refresh_token:

            creds.refresh(Request())

        else:

            if not CREDENTIALS_PATH.exists():

                raise FileNotFoundError(
                    "credentials.json not found."
                )

            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_PATH),
                SCOPES
            )

            creds = flow.run_local_server(port=0)

        TOKEN_PATH.write_text(
            creds.to_json(),
            encoding="utf-8"
        )

    service = build(
        "calendar",
        "v3",
        credentials=creds
    )

    return service
@tool
def check_today_schedule() -> str:
    """Retrieve all Google Calendar events scheduled
    for today in the Asia/Colombo timezone.
    """

    service = get_calendar_service()

    now = datetime.now(ZoneInfo(TIMEZONE))

    start = now.replace(
        hour=0,
        minute=0,
        second=0,
        microsecond=0
    )

    end = start + timedelta(days=1)

    events = []
    page_token = None

    while True:

        result = service.events().list(
            calendarId="primary",
            timeMin=start.isoformat(),
            timeMax=end.isoformat(),
            singleEvents=True,
            orderBy="startTime",
            timeZone=TIMEZONE,
            pageToken=page_token
        ).execute()

        events.extend(result.get("items", []))

        page_token = result.get("nextPageToken")

        if not page_token:
            break

    if not events:

        return "No events scheduled for today."

    output = [
        f"Schedule for {now.strftime('%Y-%m-%d')}"
    ]

    for event in events:

        event_start = event["start"].get(
            "dateTime",
            event["start"].get("date")
        )

        event_end = event["end"].get(
            "dateTime",
            event["end"].get("date")
        )

        title = event.get(
            "summary",
            "Untitled Event"
        )

        output.append(
            f"Event: {title}\n"
            f"Start: {event_start}\n"
            f"End: {event_end}"
        )

    return "\n\n".join(output)
@tool
def create_calendar_event(
    title: str,
    start_time: str,
    end_time: str,
    description: str = ""
) -> str:
    """Create a Google Calendar event after user approval.
    Use YYYY-MM-DDTHH:MM:SS for start_time and end_time.
    Times are interpreted in Asia/Colombo.
    """

    timezone = ZoneInfo(TIMEZONE)

    try:

        start = datetime.fromisoformat(start_time)
        end = datetime.fromisoformat(end_time)

        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone)
        else:
            start = start.astimezone(timezone)

        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone)
        else:
            end = end.astimezone(timezone)

    except ValueError:

        return "Invalid date or time format."

    if end <= start:

        return "End time must be after start time."

    print("\nEVENT APPROVAL REQUIRED")
    print("=" * 50)

    print("Title:", title)
    print("Start:", start.isoformat())
    print("End:", end.isoformat())
    print("Description:", description)

    approval = input(
        "\nCreate this event? (yes/no): "
    )

    if approval.strip().lower() != "yes":

        return "Event creation cancelled by user."

    service = get_calendar_service()

    event = {
        "summary": title,
        "description": description,

        "start": {
            "dateTime": start.isoformat(),
            "timeZone": TIMEZONE
        },

        "end": {
            "dateTime": end.isoformat(),
            "timeZone": TIMEZONE
        }
    }

    created_event = service.events().insert(
        calendarId="primary",
        body=event
    ).execute()

    return (
        "Event created successfully!\n"
        f"Title: {created_event.get('summary')}\n"
        f"Link: {created_event.get('htmlLink')}"
    )
if __name__ == "__main__":

    print("Connecting to Google Calendar...")

    service = get_calendar_service()

    print("Google Calendar connected successfully!")

    print("\nToday's Schedule:")

    print(check_today_schedule.invoke({}))