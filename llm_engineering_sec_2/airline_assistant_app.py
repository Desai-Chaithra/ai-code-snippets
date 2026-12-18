import json 
import sqlite3
import os 
import gradio as gr 
from openai import OpenAI


## db setup 
def init_db():
    conn = sqlite3.connect("airline.db")
    cursor = conn.cursor()

    # create tables
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS flights(
        flight_number TEXT PRIMARY KEY,
        origin TEXT,
        destination TEXT
        date TEXT
        status TEXT
        available_seats INTEGER
        )
""")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS bookings(
        booking_id TEXT PRIMARY KEY,
        passenger_name TEXT,
        flight_number TEXT,
        seat_number TEXT,
        FOREIGN KEY (flight_number)REFERENCES flights(flight_number))
""")

    # seed initial demo data
    cursor.execute("DELETE FROM flights")
    cursor.execute("DELETE FROM bookings")

    cursor.executemany("""
        INSERT INTO flights VALUES(?,?,?,?,?,?)""",[
            ("A1-101","DELHI","MUMBAI","2026-04-10","ON_TIME",12),
            ("A1-202","MUMBAI","BENGALURU","2026-04-10","DELAYED",4),
            ("6E-303","DELHI","MUMBAI","2026-04-10","ON_TIME",0)
        ])

    cursor.executemany("""
        INSERT INTO bookings VALUES(?,?,?,?)""",[
            ("BK1001","Rohan Sharma","A1-101","12A"),
            ("BK1002","Priya Patel","A1-202","14C")
        ])

    conn.commit()
    conn.close()

# initialize the db
init_db()


## PYTHON BACKEND FUNCTIONS (DATABASE INTEGRATION)
def search_flights(origin: str, destination: str):
    conn=sqlite3.connect("airline.db")
    cursor=conn.cursor()

    cursor.execute("""
        SELECT flight_number, origin, destination, data, status available_seats
        FROM flights
        WHERE UPPER(origin)=UPPER(?) AND UPPER(destination)=UPPER(?)""",
        (origin, destination))

    rows = cursor.fetchall()
    conn.close()

    if not rows:
        return {"flights":[], "message":"No flights found for this route."}

    results = []
    for row in rows:
        results.append({
            "flight_number":row[0],
            "origin":row[1],
            "destination":row[2],
            "date":row[3],
            "status":row[4],
            "available_seats":row[5]
        })

    return {"fligts":results}


def get_booking_details(booking_id: str):
    conn = sqlite3.connect("airline.dn")
    cursor=conn.cursor()

    cursor.execute("""
        SELECT b.booking_id, b.passenger_name, b.flight_number, b.seat_number, f.status, f.date, f.origin, f.destination
        FROM bookings b
        JOIN flights f ON b.flight_number = f.flight_number
        WHERE b.booking_id=?""",(booking_id))

    row = cursor.fetchone()
    conn.close()

    if not row:
        return {"error":f"No booking found for ID {booking_id}"}

    return{
        "booking_id":row[0],
        "passenger_name":row[1],
        "flight_number":row[2],
        "seat_number":row[3],
        "status":row[4],
        "date":row[5],
        "route":f"{row[6]} to {row[7]}"
    }

AVAILABLE_TOOLS = {
    "search_flights":search_flights,
    "get_booking_details":get_booking_details
}


## OPENAI TOOL SCHEMAS
tools_schema = [
    {
        "type":"function",
        "function":{
            "name":"search_flights",
            "description":"Search available flights between an origin and destination city.",
            "parameters":{
                "type":"object",
                "properties":{
                    "origin":{"type":"string","description":"Departure city (e.g. Delhi)"},
                    "destination":{"type":"string","description":"Arrival city (e.g.Mumbai)"}
                },
                "required":["origin","destination"]
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"get_booking_details",
            "description":"fetch_booking_details and flight status using a booking reference code.",
            "parameters":{
                "type":"object",
                "properties":{
                    "booking_id":{"type":"string","description":"The unique booking ID (e.g. BK1001)"}
                },
                "required":["booking_id"]
            }
        }
    }
]

## CHAT ENGINE (MULTIPLE TOOL CALLS LOOP)
client=OpenAI()

def chat_response(user_message, history):
    # convert gradio history to openai messages list
    messages=[{"role":"system","content":"You are a helpful, professional Airline Assistant. Use the tools provided to look up database info before answering."}]

    for entry in history:
        messages.append({"role":"user","content":entry[0]})
        if entry[1]:
            messages.append({"role":"assistant","content":entry[1]})

    messages.append({"role":"user","content":user_message})

    # tool calling loop: runs as as openai returns tool calls (handles multiple tool calls)

    while True:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools_schema,
            tool_choice="auto"
        )

        response_message=response.choices[0].message
        messages.append(response_message)

        # check if model decide to call tools
        tool_calls = response_message.tool_calls

        if not tool_calls:
            return response_message.content

        # process each tool call requested by the model (can be 1 or multiple in parallel)
        for tool_call in tool_calls:
            function_name = tool_call.function.name 
            function_args = json.loads(tool_calls.function.arguments)

            # run local python/database function
            if function_name in AVAILABLE_TOOLS:
                tool_output = AVAILABLE_TOOLS[function_name](**function_args)
            else:
                tool_output = {"error":f"Tool {function_name} not available."}

            # append the tool result back to the context
            messages.append({
                "role":"tool",
                "tool_call_id":tool_call.id,
                "name":function_name,
                "content":json.dumps(tool_output)
            })



# gradio interface
demo=gr.ChatInterface(
    fn=chat_response,
    title="Airline Customer assistant",
    description="Ask about flight availability or check you booking status. Examples:\n" \
    "- 'Can search flights from Delhi to Mumbai?'\n"
    "-'Check booking status for BK1001 and and BK1002 (triggers multiple tool calls!)'",
    examples=[
        "Are there any flights from Delhi to Mumbai?",
        "Check my booking BK1001",
        "Check booking details for BK1001 and search flights from Mumbai to Bengaluru."
    ]
)

if __name__ == "__main__":
    demo.launch()