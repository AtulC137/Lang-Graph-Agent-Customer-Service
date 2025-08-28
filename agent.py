# agent.py
import os
import yaml
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import functions  # the abilities we wrote
from dotenv import load_dotenv
load_dotenv()

# Logging setup (console + file)
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
logfile = LOG_DIR / f"pipeline_{datetime.now().date()}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler(logfile)]
)
logger = logging.getLogger("langgraph_agent")

# Simple MCP client simulator
class MCPClient:
    def __init__(self, name: str):
        self.name = name

    def execute(self, ability_name: str, state: Dict[str, Any], ability_cfg: Dict[str, Any] = None):
        logger.info(f"MCPClient[{self.name}] executing ability: {ability_name}")
        fn = getattr(functions, ability_name, None)
        try:
            if fn:
                params = ability_cfg or {}
                return fn(state, params)  # abilities return updated state
            else:
                logger.warning(f"Ability function {ability_name} not found locally; no-op")
                return state
        except Exception as e:
            logger.error(f"Error executing {ability_name} on {self.name}: {e}")
            state.setdefault("_errors", []).append(str(e))
            return state  # ✅ return state (not final_payload!)

# instantiate clients
COMMON = MCPClient("COMMON")
ATLAS = MCPClient("ATLAS")

# Load stages
def load_config(path="stages.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

# Decide which client to use
def route_to_client(server_name: str):
    if server_name and server_name.upper() == "ATLAS":
        return ATLAS
    return COMMON

# Orchestration engine
def run_agent(input_payload: Dict[str, Any], config_path="stages.yaml"):
    cfg = load_config(config_path)
    stages = cfg.get("stages", [])
    state = input_payload.copy()
    state["_start_ts"] = datetime.utcnow().isoformat()

    logger.info("Running Lang Graph Agent (Langie) through stages")
    for stage in stages:
        sid = stage.get("id") or stage.get("name")
        sname = stage.get("name")
        mode = stage.get("mode","deterministic")
        logger.info(f"Stage [{sid}] {sname} mode={mode}")

        abilities = stage.get("abilities", [])
        if mode == "deterministic":
            for ab in abilities:
                name = ab["name"]
                server = ab.get("server","COMMON")
                client = route_to_client(server)
                ability_cfg = {k:v for k,v in ab.items() if k not in ["name","server"]}
                state = client.execute(name, state, ability_cfg)
                logger.info(f"Executed {name} via {client.name}")
        else:
            # DECISION stages
            eval_ab = next((a for a in abilities if a["name"]=="solution_evaluation"), None)
            if eval_ab:
                state = route_to_client(eval_ab.get("server")).execute(eval_ab["name"], state, eval_ab)
                logger.info("Ran solution_evaluation")

            score = state.get("solution_score", 100)
            if score < 90:
                esc_ab = next((a for a in abilities if a["name"]=="escalation_decision"), None)
                if esc_ab:
                    state = route_to_client(esc_ab.get("server")).execute(esc_ab["name"], state, esc_ab)
                    logger.info("Ran escalation_decision")

            upd_ab = next((a for a in abilities if a["name"]=="update_payload"), None)
            if upd_ab:
                state = route_to_client(upd_ab.get("server")).execute(upd_ab["name"], state, upd_ab)
                logger.info("Ran update_payload")

        logger.info(f"State snapshot: keys={list(state.keys())[:8]}")

    # finalization: ensure output_payload runs if not explicitly called
    if not state.get("final_payload"):
        state = COMMON.execute("output_payload", state, {})

    logger.info("Agent run complete")
    return state.get("final_payload", {})  # ✅ only return final_payload
