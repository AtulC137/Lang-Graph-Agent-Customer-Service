# server.py
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging
import agent

app = FastAPI(title="LangGraph Agent - Langie (Customer Support)")

class AgentRequest(BaseModel):
    customer_name: str
    email: str
    query: str
    priority: str = "normal"
    ticket_id: str | None = None
    external_answer: str | None = None

@app.post("/run_agent")
def run_agent(req: AgentRequest):
    try:
        payload = req.dict()
        full_state = agent.run_agent(payload)                 # now returns full state
        final_result = full_state.get("final_payload", {})    # extract final payload
        return {"status": "ok", "result": final_result}
    except Exception as e:
        logging.exception("Agent run failed")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
