import os
import subprocess
import argparse
import sys
from pathlib import Path

# Add backend and workspace root to path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR / "backend"))
sys.path.append(str(ROOT_DIR))

from friday_core.config import settings

def is_postgres_container_running() -> bool:
    """Check if the friday-postgres Docker container is running."""
    try:
        res = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", "friday-postgres"],
            capture_output=True,
            text=True
        )
        return res.returncode == 0 and res.stdout.strip().lower() == "true"
    except Exception:
        return False

def _pg_restore_had_a_real_error(stderr_text: str) -> bool:
    """Decide whether pg_restore's stderr represents a fatal failure.

    `pg_restore -c` (clean/drop-first) legitimately exits non-zero and prints
    to stderr on a completely successful FIRST-time restore, because there's
    nothing to drop yet — those lines mention "already exists"/"does not
    exist" and are harmless. The previous check was
    `"error" in stderr_text.lower() and "already exists" not in ...` applied
    to the WHOLE blob: a single genuine fatal error anywhere in the output
    would be masked as long as an unrelated "already exists" notice also
    appeared somewhere else in the same stderr — and conversely a totally
    successful run whose warnings happened to include the substring "error"
    (e.g. inside an object name) could be misreported as a failure.

    Judge each pg_restore error LINE independently instead: a line only counts
    as an error line if it matches pg_restore's OWN "error:" message marker
    (its convention: fatal lines say "error:", non-fatal ones say "warning:" —
    including its own end-of-run summary "warning: errors ignored on restore:
    N", which mentions the word "errors" but is not itself one), and it's only
    harmless if that specific line is about something already/not existing.
    Any other "error:" line means a real failure.
    """
    harmless_markers = ("already exists", "does not exist")
    for line in stderr_text.splitlines():
        low = line.lower()
        if "error:" not in low:
            continue
        if any(marker in low for marker in harmless_markers):
            continue
        return True
    return False


def backup_db(dest_path: str):
    db_cfg = settings.db
    dest_path = str(Path(dest_path).resolve())
    
    if is_postgres_container_running():
        print(f"[backup] Detected running Docker container 'friday-postgres'. Executing pg_dump via Docker...")
        # Write binary dump directly from stdout to file
        with open(dest_path, "wb") as f:
            cmd = [
                "docker", "exec", "-i", "friday-postgres",
                "pg_dump", "-U", db_cfg.user, "-d", db_cfg.db, "-F", "c"
            ]
            res = subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE)
            if res.returncode != 0:
                raise RuntimeError(f"pg_dump in Docker failed: {res.stderr.decode('utf-8', errors='ignore')}")
    else:
        print(f"[backup] Docker container not detected. Executing local pg_dump...")
        env = os.environ.copy()
        env["PGPASSWORD"] = db_cfg.password
        cmd = [
            "pg_dump",
            "-h", db_cfg.host,
            "-p", str(db_cfg.port),
            "-U", db_cfg.user,
            "-d", db_cfg.db,
            "-F", "c",
            "-f", dest_path
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Local pg_dump failed: {res.stderr}")
            
    print(f"[backup] Database backup completed successfully: {dest_path}")

def restore_db(src_path: str):
    db_cfg = settings.db
    src_path = str(Path(src_path).resolve())
    
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"Backup file not found at {src_path}")
        
    if is_postgres_container_running():
        print(f"[restore] Detected running Docker container 'friday-postgres'. Executing pg_restore via Docker...")
        with open(src_path, "rb") as f:
            cmd = [
                "docker", "exec", "-i", "friday-postgres",
                "pg_restore", "-c", "-U", db_cfg.user, "-d", db_cfg.db
            ]
            res = subprocess.run(cmd, stdin=f, capture_output=True)
            # pg_restore returns non-zero code or outputs to stderr for minor warnings.
            # We treat it as success if pg_restore prints success or no critical errors.
            if res.returncode != 0:
                stderr_text = res.stderr.decode("utf-8", errors="ignore")
                if _pg_restore_had_a_real_error(stderr_text):
                    raise RuntimeError(f"pg_restore in Docker failed: {stderr_text}")
                else:
                    print(f"[restore] Completed with warnings:\n{stderr_text}")
    else:
        print(f"[restore] Docker container not detected. Executing local pg_restore...")
        env = os.environ.copy()
        env["PGPASSWORD"] = db_cfg.password
        cmd = [
            "pg_restore",
            "-c",
            "-h", db_cfg.host,
            "-p", str(db_cfg.port),
            "-U", db_cfg.user,
            "-d", db_cfg.db,
            src_path
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            if _pg_restore_had_a_real_error(res.stderr):
                raise RuntimeError(f"Local pg_restore failed: {res.stderr}")
            else:
                print(f"[restore] Completed with warnings:\n{res.stderr}")
                
    print(f"[restore] Database restore completed successfully from: {src_path}")

def main():
    parser = argparse.ArgumentParser(description="FRIDAY Database Backup and Restore Utility")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    backup_parser = subparsers.add_parser("backup", help="Create database backup")
    backup_parser.add_argument("--dest", default="backup.sql", help="Destination path for backup file")
    
    restore_parser = subparsers.add_parser("restore", help="Restore database from backup")
    restore_parser.add_argument("--src", default="backup.sql", help="Source path of backup file")
    
    args = parser.parse_args()
    
    try:
        if args.command == "backup":
            backup_db(args.dest)
        elif args.command == "restore":
            restore_db(args.src)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
