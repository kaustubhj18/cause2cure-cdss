"""
Idempotent Database and Model Artifacts Cleanup Script.
Restores live cdss.db and models/ directory to the pristine post-seed baseline:
- model_versions: only v1 (champion)
- retrain_runs: 0 rows
- patients: strictly 4,200 original_dataset rows
- outcomes: strictly 4,200 original_dataset outcomes
- models/: retains v1, causal, plots; removes test artifacts (v2, v3, v4, etc.)
"""

import os
import shutil
from pathlib import Path
from sqlalchemy import create_engine, text
from database import DATABASE_URL, DB_PATH

def cleanup_live_environment():
    base_dir = Path(__file__).resolve().parent
    models_dir = base_dir / "models"
    
    print(f"Connecting to database at {DATABASE_URL}...")
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        with conn.begin():
            # 1. Clean non-v1 model versions
            deleted_versions = conn.execute(
                text("DELETE FROM model_versions WHERE version_tag != 'v1'")
            ).rowcount
            print(f"Deleted {deleted_versions} non-v1 model_versions.")
            
            # Ensure v1 is active champion
            conn.execute(
                text("UPDATE model_versions SET status = 'champion', rejection_reason = NULL WHERE version_tag = 'v1'")
            )
            
            # 2. Clean retrain runs
            deleted_runs = conn.execute(text("DELETE FROM retrain_runs")).rowcount
            print(f"Deleted {deleted_runs} retrain_runs.")
            
            # 3. Clean non-original patients and their outcomes / predictions
            deleted_patients = conn.execute(
                text("DELETE FROM patients WHERE source != 'original_dataset'")
            ).rowcount
            print(f"Deleted {deleted_patients} non-original patients.")
            
            # 4. Clean orphan outcomes and predictions if any
            deleted_outcomes = conn.execute(
                text("DELETE FROM outcomes WHERE patient_id NOT IN (SELECT id FROM patients)")
            ).rowcount
            print(f"Deleted {deleted_outcomes} orphaned outcomes.")
            
            deleted_predictions = conn.execute(
                text("DELETE FROM predictions WHERE patient_id NOT IN (SELECT id FROM patients)")
            ).rowcount
            print(f"Deleted {deleted_predictions} orphaned predictions.")
            
            # Verify clean counts
            v_count = conn.execute(text("SELECT count(*) FROM model_versions")).scalar()
            r_count = conn.execute(text("SELECT count(*) FROM retrain_runs")).scalar()
            p_count = conn.execute(text("SELECT count(*) FROM patients")).scalar()
            o_count = conn.execute(text("SELECT count(*) FROM outcomes")).scalar()
            print(f"Current DB state: {v_count} model_versions (v1 champion), {r_count} retrain_runs, {p_count} patients, {o_count} outcomes.")
            
    # 5. Clean up disk model directories other than v1, causal, plots
    removed_dirs = []
    if models_dir.exists():
        for item in models_dir.iterdir():
            if item.is_dir() and item.name not in ["v1", "causal", "plots"]:
                shutil.rmtree(item)
                removed_dirs.append(item.name)
    print(f"Removed artifact directories from models/: {removed_dirs}")

if __name__ == "__main__":
    cleanup_live_environment()
