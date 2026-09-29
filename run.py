import uvicorn
import sys
import webbrowser
from backend.config import DEFAULT_PORT
from backend.database import init_db
from backend.authentication_engine import AuthenticationEngine

def main():
    print("=" * 70)
    print("  AI-Enhanced Authentication Framework Using Keystroke Dynamics")
    print("  and Behavioral Biometrics (Dual-Tier XGBoost + Anomaly Detection)")
    print("=" * 70)

    # 1. Initialize Database
    init_db()

    # 2. Seed initial demo baseline profiles if empty
    engine = AuthenticationEngine()
    users = engine.get_registered_users()
    if len(users) == 0:
        print("[INFO] Seeding initial demo profiles (alice_admin, bob_engineer)...")
        from backend.server import seed_demo_users
        seed_demo_users()
        print("[INFO] Seed completed successfully!")

    print(f"[INFO] Server starting at: http://127.0.0.1:{DEFAULT_PORT}")
    print(f"[INFO] Open http://127.0.0.1:{DEFAULT_PORT} in your web browser.")
    print("=" * 70)

    uvicorn.run("backend.server:app", host="127.0.0.1", port=DEFAULT_PORT, reload=False)

if __name__ == "__main__":
    main()
