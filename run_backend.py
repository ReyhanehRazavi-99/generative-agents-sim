from sim.server import run_sim

if __name__ == "__main__":
    out = run_sim("config/agents.yml")
    print(f"Saved chat to: {out}")
