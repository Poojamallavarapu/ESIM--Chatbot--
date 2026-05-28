# =============================================================================
# collaborative_session.py  —  Real-Time Collaborative Chat
#
# This module handles real-time synchronization of chat sessions.
# Features:
#   • Manage active participants in shared sessions
#   • Broadcast messages to all participants
#   • Track session state and participants
#   • Provide polling endpoints for message updates
# =============================================================================

import os
import json
import uuid
import threading
import time
from datetime import datetime, timedelta
from typing import Dict, Optional, List, Set
from pathlib import Path

# ── Storage paths ─────────────────────────────────────────────────────────────
_ESIM_DIR = os.path.join(os.path.expanduser('~'), '.esim')
_COLLABORATIVE_SESSIONS_DIR = os.path.join(_ESIM_DIR, 'collaborative_sessions')
_SESSION_PARTICIPANTS_FILE = os.path.join(_ESIM_DIR, 'session_participants.json')

# Initialize directories
os.makedirs(_COLLABORATIVE_SESSIONS_DIR, exist_ok=True)
os.makedirs(_ESIM_DIR, exist_ok=True)


class CollaborativeSessionManager:
    """Manages real-time collaborative chat sessions."""
    
    # In-memory storage for active sessions (to avoid file I/O delays)
    _active_sessions: Dict[str, Dict] = {}
    _lock = threading.RLock()
    
    @staticmethod
    def create_collaborative_session(share_token: str, initial_messages: List[Dict]) -> bool:
        """
        Create a new collaborative session from a shared token.
        
        Args:
            share_token: The share token of the session
            initial_messages: List of initial messages
        
        Returns:
            True if successful
        """
        with CollaborativeSessionManager._lock:
            if share_token not in CollaborativeSessionManager._active_sessions:
                CollaborativeSessionManager._active_sessions[share_token] = {
                    "share_token": share_token,
                    "participants": {},  # user_id -> participant_info
                    "messages": initial_messages.copy(),
                    "created_at": datetime.now().isoformat(),
                    "updated_at": datetime.now().isoformat(),
                    "is_active": True,
                }
                # Persist to disk
                CollaborativeSessionManager._save_session_to_disk(share_token)
            return True
    
    @staticmethod
    def add_participant(share_token: str, user_id: str, user_name: str = None) -> bool:
        """
        Add a participant to a collaborative session.
        
        Args:
            share_token: The share token of the session
            user_id: Unique identifier for the user
            user_name: Display name for the user
        
        Returns:
            True if successful
        """
        with CollaborativeSessionManager._lock:
            # Load session if not in memory
            if share_token not in CollaborativeSessionManager._active_sessions:
                session = CollaborativeSessionManager._load_session_from_disk(share_token)
                if not session:
                    return False
                CollaborativeSessionManager._active_sessions[share_token] = session
            
            session = CollaborativeSessionManager._active_sessions[share_token]
            session["participants"][user_id] = {
                "user_id": user_id,
                "user_name": user_name or f"User_{user_id[:8]}",
                "joined_at": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat(),
                "color": _generate_user_color(user_id),
            }
            session["updated_at"] = datetime.now().isoformat()
            
            CollaborativeSessionManager._save_session_to_disk(share_token)
            return True
    
    @staticmethod
    def remove_participant(share_token: str, user_id: str) -> bool:
        """Remove a participant from the session."""
        with CollaborativeSessionManager._lock:
            if share_token not in CollaborativeSessionManager._active_sessions:
                return False
            
            session = CollaborativeSessionManager._active_sessions[share_token]
            if user_id in session["participants"]:
                del session["participants"][user_id]
                session["updated_at"] = datetime.now().isoformat()
                
                # Cleanup empty sessions
                if not session["participants"]:
                    del CollaborativeSessionManager._active_sessions[share_token]
                    CollaborativeSessionManager._delete_session_file(share_token)
                else:
                    CollaborativeSessionManager._save_session_to_disk(share_token)
                return True
        return False
    
    @staticmethod
    def add_message(share_token: str, user_id: str, message: str, message_type: str = "user") -> bool:
        """
        Add a message to the collaborative session.
        
        Args:
            share_token: The share token of the session
            user_id: The user sending the message
            message: The message content
            message_type: "user" or "bot"
        
        Returns:
            True if successful
        """
        with CollaborativeSessionManager._lock:
            if share_token not in CollaborativeSessionManager._active_sessions:
                session = CollaborativeSessionManager._load_session_from_disk(share_token)
                if not session:
                    return False
                CollaborativeSessionManager._active_sessions[share_token] = session
            
            session = CollaborativeSessionManager._active_sessions[share_token]
            
            # Get user info
            participant = session["participants"].get(user_id, {})
            user_name = participant.get("user_name", f"User_{user_id[:8]}")
            
            # Create message object
            msg_obj = {
                "id": str(uuid.uuid4()),
                "user_id": user_id,
                "user_name": user_name,
                "type": message_type,
                "content": message,
                "timestamp": datetime.now().isoformat(),
                "color": participant.get("color", "#888"),
            }
            
            session["messages"].append(msg_obj)
            
            # Update participant activity
            if user_id in session["participants"]:
                session["participants"][user_id]["last_activity"] = datetime.now().isoformat()
            
            session["updated_at"] = datetime.now().isoformat()
            CollaborativeSessionManager._save_session_to_disk(share_token)
            return True
    
    @staticmethod
    def get_messages_since(share_token: str, last_timestamp: str = None) -> List[Dict]:
        """
        Get messages added since a specific timestamp.
        
        Args:
            share_token: The share token of the session
            last_timestamp: ISO format timestamp (get all if None)
        
        Returns:
            List of messages
        """
        with CollaborativeSessionManager._lock:
            if share_token not in CollaborativeSessionManager._active_sessions:
                session = CollaborativeSessionManager._load_session_from_disk(share_token)
                if not session:
                    return []
                CollaborativeSessionManager._active_sessions[share_token] = session
            
            session = CollaborativeSessionManager._active_sessions[share_token]
            messages = session["messages"]
            
            if not last_timestamp:
                return messages
            
            # Filter messages after the given timestamp
            try:
                cutoff_time = datetime.fromisoformat(last_timestamp)
                filtered = [
                    msg for msg in messages
                    if datetime.fromisoformat(msg["timestamp"]) > cutoff_time
                ]
                return filtered
            except:
                return messages
    
    @staticmethod
    def get_all_messages(share_token: str) -> List[Dict]:
        """Get all messages in a session."""
        return CollaborativeSessionManager.get_messages_since(share_token)
    
    @staticmethod
    def get_participants(share_token: str) -> List[Dict]:
        """Get list of active participants in the session."""
        with CollaborativeSessionManager._lock:
            if share_token not in CollaborativeSessionManager._active_sessions:
                session = CollaborativeSessionManager._load_session_from_disk(share_token)
                if not session:
                    return []
                CollaborativeSessionManager._active_sessions[share_token] = session
            
            session = CollaborativeSessionManager._active_sessions[share_token]
            return list(session["participants"].values())
    
    @staticmethod
    def is_session_active(share_token: str) -> bool:
        """Check if a collaborative session is active."""
        with CollaborativeSessionManager._lock:
            if share_token in CollaborativeSessionManager._active_sessions:
                return True
            # Check if session file exists
            return CollaborativeSessionManager._session_file_exists(share_token)
    
    @staticmethod
    def _save_session_to_disk(share_token: str):
        """Save session to disk."""
        try:
            session = CollaborativeSessionManager._active_sessions.get(share_token)
            if not session:
                return
            
            session_path = os.path.join(_COLLABORATIVE_SESSIONS_DIR, f"{share_token}.json")
            with open(session_path, 'w', encoding='utf-8') as f:
                json.dump(session, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[COLLAB] Error saving session to disk: {e}")
    
    @staticmethod
    def _load_session_from_disk(share_token: str) -> Optional[Dict]:
        """Load session from disk."""
        try:
            session_path = os.path.join(_COLLABORATIVE_SESSIONS_DIR, f"{share_token}.json")
            if os.path.exists(session_path):
                with open(session_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            print(f"[COLLAB] Error loading session from disk: {e}")
        return None
    
    @staticmethod
    def _session_file_exists(share_token: str) -> bool:
        """Check if a session file exists."""
        session_path = os.path.join(_COLLABORATIVE_SESSIONS_DIR, f"{share_token}.json")
        return os.path.exists(session_path)
    
    @staticmethod
    def _delete_session_file(share_token: str):
        """Delete a session file."""
        try:
            session_path = os.path.join(_COLLABORATIVE_SESSIONS_DIR, f"{share_token}.json")
            if os.path.exists(session_path):
                os.remove(session_path)
        except Exception as e:
            print(f"[COLLAB] Error deleting session file: {e}")
    
    @staticmethod
    def cleanup_inactive_sessions(inactive_minutes: int = 30):
        """Remove sessions where no user has been active for N minutes."""
        with CollaborativeSessionManager._lock:
            cutoff_time = datetime.now() - timedelta(minutes=inactive_minutes)
            
            inactive_tokens = []
            for token, session in CollaborativeSessionManager._active_sessions.items():
                participants = session.get("participants", {})
                
                # Check if any participant is still active
                is_active = False
                for participant in participants.values():
                    last_activity = datetime.fromisoformat(participant["last_activity"])
                    if last_activity > cutoff_time:
                        is_active = True
                        break
                
                if not is_active:
                    inactive_tokens.append(token)
            
            # Remove inactive sessions
            for token in inactive_tokens:
                CollaborativeSessionManager._delete_session_file(token)
                del CollaborativeSessionManager._active_sessions[token]
                print(f"[COLLAB] Cleaned up inactive session: {token}")


def _generate_user_color(user_id: str) -> str:
    """Generate a consistent color for a user based on their ID."""
    colors = [
        "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
        "#FFEAA7", "#DDA15E", "#BC6C25", "#FF8C42",
        "#A78BFA", "#F87171", "#60A5FA", "#34D399"
    ]
    hash_val = sum(ord(c) for c in user_id) % len(colors)
    return colors[hash_val]
