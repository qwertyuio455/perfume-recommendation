import json
import os

HISTORY_PATH = "data/user_history.json"


# ===============================
# LOAD / SAVE
# ===============================
def load_history():
    if not os.path.exists(HISTORY_PATH):
        return {}
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def save_history(history):
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# ===============================
# ADD INTERACTION (PER SESSION)
# ===============================
def add_interaction(session_id, perfume_idx):
    history = load_history()
    perfume_idx = int(perfume_idx)

    if session_id not in history:
        history[session_id] = []

    if perfume_idx in history[session_id]:
        history[session_id].remove(perfume_idx)

    history[session_id].append(perfume_idx)
    save_history(history)

# ===============================
# GET HISTORY
# ===============================
def get_user_history(session_id):
    history = load_history()
    return history.get(session_id, [])


# ===============================
# GLOBAL RECENT HISTORY (ALL SESSIONS)
# ===============================
def get_global_recent_history(limit=5):
    history = load_history()

    all_indices = []

    # gom toàn bộ lịch sử (theo thứ tự ghi)
    for _, indices in history.items():
        for idx in indices:
            all_indices.append(idx)

    # loại trùng nhưng giữ LẦN XUẤT HIỆN CUỐI
    seen = set()
    unique_reversed = []

    for idx in reversed(all_indices):
        if idx not in seen:
            seen.add(idx)
            unique_reversed.append(idx)

    # đảo lại thứ tự đúng
    unique = list(reversed(unique_reversed))

    return unique[-limit:]
